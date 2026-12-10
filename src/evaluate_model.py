"""Unified black-box model evaluator and contract verifier for models/<model_id>/."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402
from src.evaluate_day1 import _make_histogram, _match_tz_side, decide_verdict  # noqa: E402
from src.hw_utils import collect_hardware_info  # noqa: E402
from src.inference import (  # noqa: E402
    PASSBAND_WINDOW_HZ,
    TARGET_F0_HZ,
    extract_transmission_zeros,
    max_sigma_max_np,
    to_db_clipped,
)
from src.model_interface import BaseSurrogateModel  # noqa: E402
from src.model_registry import load_model_from_dir  # noqa: E402


def _sync_if_cuda(device_str: str) -> None:
    if device_str == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass


def verify_contract(model_dir: Path, device: str = "auto") -> None:
    """Quick (<1s) black-box contract check: loading, shape, dtype, finiteness, reciprocity, bounds, MODEL_CARD.md."""
    model_dir = Path(model_dir).resolve()
    card_path = model_dir / "MODEL_CARD.md"
    if not card_path.exists():
        raise FileNotFoundError(
            f"Required MODEL_CARD.md not found in {model_dir}. Copy and fill models/_template/MODEL_CARD.md."
        )
    card_text = card_path.read_text(encoding="utf-8").strip()
    if len(card_text) < 100 or "<model_id>" in card_text:
        raise ValueError(
            f"{card_path} is empty or still contains unfilled template placeholders (<model_id>)."
        )

    t0 = time.perf_counter()
    model = load_model_from_dir(model_dir, device=device)
    load_ms = (time.perf_counter() - t0) * 1000.0

    f_grid = ref.reference_grid()
    x_base = ref.BASE_VALUES_MM
    s_single = model.predict(x_base, f_hz=f_grid)
    assert s_single.shape == (1, ref.N_FREQUENCIES, 2, 2)
    assert s_single.dtype == np.complex128

    rng = np.random.default_rng(123)
    x_batch = x_base[None, :] + rng.uniform(-0.045, 0.045, size=(4, 17))
    s_batch = model.predict(x_batch, f_hz=f_grid)
    assert s_batch.shape == (4, ref.N_FREQUENCIES, 2, 2)

    # Check bounds enforcement
    x_bad = x_base.copy()
    x_bad[0] += 0.2
    try:
        model.predict(x_bad)
    except ValueError:
        pass
    else:
        raise AssertionError("BaseSurrogateModel.predict failed to reject out-of-bounds input")

    print(
        f"[VERIFY OK] {model.model_id} ({model.architecture}, device={model.device}) | "
        f"load={load_ms:.1f} ms | batch4 finite & reciprocal OK"
    )


def _predict_chunk(
    model: BaseSurrogateModel,
    chunk_x: np.ndarray,
    f_hz: np.ndarray,
    *,
    check_bounds: bool,
) -> np.ndarray:
    if chunk_x.shape[1] == len(ref.PARAMETER_NAMES) and len(f_hz) == ref.N_FREQUENCIES:
        return model.predict(chunk_x, f_hz=f_hz, check_bounds=check_bounds)
    arr = np.asarray(model.predict_raw(chunk_x.astype(np.float64, copy=False), f_hz), dtype=np.complex128)
    expected = (len(chunk_x), len(f_hz), 2, 2)
    if arr.shape != expected:
        raise ValueError(f"{model.model_id}: expected shape {expected}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{model.model_id}: NaN or Inf detected in predicted S-parameters")
    return arr


def compute_eval_diagnostics(
    model: BaseSurrogateModel,
    X_val: np.ndarray,
    S_val: np.ndarray,
    f_hz: np.ndarray,
    val_filenames: list[str] | np.ndarray,
    *,
    split_label: str,
    dataset_indices: np.ndarray | None = None,
    bench_runs: int = 20,
    target_f0_hz: float = TARGET_F0_HZ,
    passband_window_hz: tuple[float, float] = PASSBAND_WINDOW_HZ,
    check_bounds: bool = False,
    existing_benchmarks: dict | None = None,
    load_ms: float | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[dict, np.ndarray]:
    """Вычисляет диагностику и предсказания (N, F, 2, 2) для произвольного фолда без привязки к файлам."""
    n_samples = len(X_val)
    if n_samples == 0 or len(S_val) != n_samples or len(val_filenames) != n_samples:
        raise ValueError("Размеры X_val, S_val и val_filenames должны совпадать и быть > 0.")

    f_hz_arr = np.asarray(f_hz, dtype=np.float64)
    X_arr = np.asarray(X_val, dtype=np.float64)
    S_arr = np.asarray(S_val, dtype=np.complex128)
    idx_arr = (
        np.arange(n_samples, dtype=np.int64)
        if dataset_indices is None
        else np.asarray(dataset_indices, dtype=np.int64)
    )

    # Warmup
    _ = _predict_chunk(model, X_arr[: min(2, n_samples)], f_hz_arr, check_bounds=check_bounds)
    _sync_if_cuda(model.device)

    preds_list: list[np.ndarray] = []
    t_inf0 = time.perf_counter()
    done = 0
    for start in range(0, n_samples, 250):
        chunk = X_arr[start : start + 250]
        preds_list.append(_predict_chunk(model, chunk, f_hz_arr, check_bounds=check_bounds))
        done += len(chunk)
        if progress_cb is not None:
            progress_cb(done, n_samples)
    _sync_if_cuda(model.device)
    batch_all_ms = (time.perf_counter() - t_inf0) * 1000.0
    S_pred = np.concatenate(preds_list, axis=0)

    if S_pred.shape != S_arr.shape:
        raise ValueError(f"Форма прогноза {S_pred.shape} не совпадает с эталоном {S_arr.shape}.")
    if not np.isfinite(S_pred).all():
        raise ValueError("В прогнозе S-параметров обнаружены NaN или Inf.")
    reciprocity_diff = float(np.max(np.abs(S_pred[:, :, 0, 1] - S_pred[:, :, 1, 0])))

    benchmarks = dict(existing_benchmarks) if existing_benchmarks else {}
    if bench_runs > 0:
        x_one = X_arr[:1]
        for _ in range(min(5, bench_runs)):
            _ = _predict_chunk(model, x_one, f_hz_arr, check_bounds=check_bounds)
        _sync_if_cuda(model.device)
        t_b1 = time.perf_counter()
        for _ in range(bench_runs):
            _ = _predict_chunk(model, x_one, f_hz_arr, check_bounds=check_bounds)
        _sync_if_cuda(model.device)
        batch1_ms = ((time.perf_counter() - t_b1) / bench_runs) * 1000.0

        hw_now = collect_hardware_info()
        bench_key = f"{hw_now['hostname']}_{model.device}"
        entry_bench: dict[str, object] = {
            "device": model.device,
            "hostname": hw_now["hostname"],
            "gpu_name": hw_now["gpu_name"],
            "cpu_model": hw_now["cpu_model"],
            "batch1_ms": round(batch1_ms, 4),
            "batch1000_ms": round(batch_all_ms, 3),
            "speedup_vs_5min_em_batch1": round((300.0 * 1000.0) / batch1_ms, 1),
        }
        if load_ms is not None:
            entry_bench["load_ms"] = round(load_ms, 2)
        benchmarks[bench_key] = entry_bench

    ref_metrics = ref.response_metrics(S_arr, S_pred)
    sse_all = ref.per_sample_squared_error(S_arr, S_pred)
    t_sel = S_arr[:, :, [0, 1, 1], [0, 0, 1]]
    p_sel = S_pred[:, :, [0, 1, 1], [0, 0, 1]]
    mae_mag_all = np.mean(np.abs(np.abs(p_sel) - np.abs(t_sel)), axis=(1, 2))

    f0_idx = int(np.argmin(np.abs(f_hz_arr - target_f0_hz)))
    pb_mask = (f_hz_arr >= passband_window_hz[0]) & (f_hz_arr <= passband_window_hz[1])
    if not np.any(pb_mask):
        pb_mask = np.ones_like(f_hz_arr, dtype=bool)
    f_ghz = f_hz_arr / 1e9

    sample_rows = []
    valid_tz_shifts = []
    passband_edge_errs = []

    for i in range(n_samples):
        s21_t_db = to_db_clipped(S_arr[i, :, 1, 0])
        s21_p_db = to_db_clipped(S_pred[i, :, 1, 0])

        target_diff = float(abs(s21_p_db[f0_idx] - s21_t_db[f0_idx]))
        pb_max_diff = float(np.max(np.abs(s21_p_db[pb_mask] - s21_t_db[pb_mask])))

        tm = np.where(s21_t_db > -20.0)[0]
        pm = np.where(s21_p_db > -20.0)[0]
        if len(tm) > 0 and len(pm) > 0:
            edge_err = float(
                max(abs(f_ghz[tm[0]] - f_ghz[pm[0]]), abs(f_ghz[tm[-1]] - f_ghz[pm[-1]])) * 1000.0
            )
            passband_edge_errs.append(edge_err)

        tz_t = extract_transmission_zeros(f_hz_arr, s21_t_db)
        tz_p = extract_transmission_zeros(f_hz_arr, s21_p_db)

        cd_l, sh_l, dd_l = _match_tz_side(tz_t["left"], tz_p["left"])
        cd_r, sh_r, dd_r = _match_tz_side(tz_t["right"], tz_p["right"])
        tz_count_diff = cd_l + cd_r
        shifts = [s for s in (sh_l, sh_r) if np.isfinite(s)]
        depths = [d for d in (dd_l, dd_r) if np.isfinite(d)]
        tz_mismatch_mhz = float(max(shifts)) if shifts else None
        tz_depth_diff_db = float(max(depths)) if depths else None
        if tz_mismatch_mhz is not None:
            valid_tz_shifts.append(tz_mismatch_mhz)

        sample_rows.append(
            {
                "sample_id": i,
                "dataset_idx": int(idx_arr[i]),
                "filename": str(val_filenames[i]),
                "sse": round(float(sse_all[i]), 6),
                "mae_mag": round(float(mae_mag_all[i]), 6),
                "target_freq_db_diff": round(target_diff, 4),
                "passband_max_db_diff": round(pb_max_diff, 4),
                "tz_count_diff": int(tz_count_diff),
                "tz_mismatch_mhz": None if tz_mismatch_mhz is None else round(tz_mismatch_mhz, 4),
                "tz_depth_diff_db": None if tz_depth_diff_db is None else round(tz_depth_diff_db, 4),
                "tz_true": tz_t,
                "tz_pred": tz_p,
            }
        )

    best_sorted = sorted(sample_rows, key=lambda r: r["sse"])[:15]
    worst_sorted = sorted(sample_rows, key=lambda r: r["sse"], reverse=True)[:15]
    high_db_sorted = sorted(
        sample_rows,
        key=lambda r: max(r["target_freq_db_diff"], r["passband_max_db_diff"]),
        reverse=True,
    )[:15]
    tz_sorted = sorted(
        sample_rows,
        key=lambda r: (
            1 if r["tz_count_diff"] > 0 else 0,
            r["tz_count_diff"],
            r["tz_mismatch_mhz"] if r["tz_mismatch_mhz"] is not None else 999.0,
        ),
        reverse=True,
    )[:15]

    s11_p, s21_p, s22_p = S_pred[:, :, 0, 0], S_pred[:, :, 1, 0], S_pred[:, :, 1, 1]
    frob2 = np.abs(s11_p) ** 2 + 2.0 * np.abs(s21_p) ** 2 + np.abs(s22_p) ** 2
    det = s11_p * s22_p - s21_p * s21_p
    disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
    per_sample_smax = np.max(np.sqrt(0.5 * (frob2 + np.sqrt(disc))), axis=1)

    tz_exact_rate = float(np.mean([1.0 if r["tz_count_diff"] == 0 else 0.0 for r in sample_rows]))
    tz_median_mhz = float(np.median(valid_tz_shifts)) if valid_tz_shifts else 999.0
    tz_p95_mhz = float(np.percentile(valid_tz_shifts, 95)) if valid_tz_shifts else 999.0
    pb_edge_med = float(np.median(passband_edge_errs)) if passband_edge_errs else 999.0
    pb_edge_p95 = float(np.percentile(passband_edge_errs, 95)) if passband_edge_errs else 999.0
    target_diffs = np.array([r["target_freq_db_diff"] for r in sample_rows], dtype=np.float64)

    val_r2 = None if ref_metrics["r2"] is None else float(ref_metrics["r2"])
    val_mae = float(ref_metrics["magnitude_mae"])
    if val_r2 is None:
        verdict_status, verdict_reason = "DEBUG", "Недостаточно примеров (N=1) для расчёта R²"
    else:
        verdict_status, verdict_reason = decide_verdict(
            val_r2=val_r2,
            val_mae=val_mae,
            svd_r2=1.0,
            passband_edge_median_mhz=pb_edge_med,
            tz_median_mhz=tz_median_mhz,
        )

    physics_checks = {
        "nan_inf_count": 0,
        "max_reciprocity_diff": reciprocity_diff,
        "max_sigma_max_pred": round(float(np.max(per_sample_smax)), 6),
        "max_sigma_max_true": round(max_sigma_max_np(S_arr), 6),
        "n_over_1_005": int(np.sum(per_sample_smax > 1.005)),
        "sse_median": round(float(np.median(sse_all)), 6),
        "sse_p95": round(float(np.percentile(sse_all, 95)), 6),
        "sse_max": round(float(np.max(sse_all)), 6),
        "passband_edge_median_mhz": round(pb_edge_med, 4),
        "passband_edge_p95_mhz": round(pb_edge_p95, 4),
        "tz_matched_samples": int(len(valid_tz_shifts)),
        "tz_exact_count_match_rate": round(tz_exact_rate, 4),
        "tz_median_mismatch_mhz": round(tz_median_mhz, 4),
        "tz_p95_mismatch_mhz": round(tz_p95_mhz, 4),
        "target_db_diff_median": round(float(np.median(target_diffs)), 4),
        "target_db_diff_p95": round(float(np.percentile(target_diffs, 95)), 4),
    }

    hist_bins = min(30, max(1, n_samples))
    diag = {
        "model_id": model.model_id,
        "split": split_label,
        "has_ground_truth": True,
        "n_samples": int(n_samples),
        "val_r2": val_r2,
        "val_magnitude_mae": val_mae,
        "verdict": {
            "status": verdict_status,
            "reason": verdict_reason,
        },
        "physics_checks": physics_checks,
        "inference_benchmarks": benchmarks,
        "histograms": {
            "sse": _make_histogram(sse_all, bins=hist_bins),
            "mae_mag": _make_histogram(mae_mag_all, bins=hist_bins),
        },
        "top_lists": {
            "best": best_sorted,
            "worst": worst_sorted,
            "high_target_db_diff": high_db_sorted,
            "tz_mismatch": tz_sorted,
        },
        "samples": sample_rows,
    }
    return diag, S_pred.astype(np.complex64)


def compute_prediction_only_diagnostics(
    model: BaseSurrogateModel,
    X_val: np.ndarray,
    f_hz: np.ndarray,
    val_filenames: list[str] | np.ndarray,
    *,
    split_label: str,
    bench_runs: int = 10,
    target_f0_hz: float = TARGET_F0_HZ,
    check_bounds: bool = False,
    existing_benchmarks: dict | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[dict, np.ndarray]:
    """Инференс и физическая диагностика на фолде без эталонных S-параметров (например closed_test)."""
    n_samples = len(X_val)
    if n_samples == 0 or len(val_filenames) != n_samples:
        raise ValueError("Размеры X_val и val_filenames должны совпадать и быть > 0.")

    f_hz_arr = np.asarray(f_hz, dtype=np.float64)
    X_arr = np.asarray(X_val, dtype=np.float64)

    _ = _predict_chunk(model, X_arr[: min(2, n_samples)], f_hz_arr, check_bounds=check_bounds)
    _sync_if_cuda(model.device)

    preds_list: list[np.ndarray] = []
    t_inf0 = time.perf_counter()
    done = 0
    for start in range(0, n_samples, 250):
        chunk = X_arr[start : start + 250]
        preds_list.append(_predict_chunk(model, chunk, f_hz_arr, check_bounds=check_bounds))
        done += len(chunk)
        if progress_cb is not None:
            progress_cb(done, n_samples)
    _sync_if_cuda(model.device)
    batch_all_ms = (time.perf_counter() - t_inf0) * 1000.0
    S_pred = np.concatenate(preds_list, axis=0)

    if not np.isfinite(S_pred).all():
        raise ValueError("В прогнозе S-параметров обнаружены NaN или Inf.")
    reciprocity_diff = float(np.max(np.abs(S_pred[:, :, 0, 1] - S_pred[:, :, 1, 0])))

    benchmarks = dict(existing_benchmarks) if existing_benchmarks else {}
    if bench_runs > 0:
        x_one = X_arr[:1]
        for _ in range(min(5, bench_runs)):
            _ = _predict_chunk(model, x_one, f_hz_arr, check_bounds=check_bounds)
        _sync_if_cuda(model.device)
        t_b1 = time.perf_counter()
        for _ in range(bench_runs):
            _ = _predict_chunk(model, x_one, f_hz_arr, check_bounds=check_bounds)
        _sync_if_cuda(model.device)
        batch1_ms = ((time.perf_counter() - t_b1) / bench_runs) * 1000.0

        hw_now = collect_hardware_info()
        bench_key = f"{hw_now['hostname']}_{model.device}"
        benchmarks[bench_key] = {
            "device": model.device,
            "hostname": hw_now["hostname"],
            "gpu_name": hw_now["gpu_name"],
            "cpu_model": hw_now["cpu_model"],
            "batch1_ms": round(batch1_ms, 4),
            "batch1000_ms": round(batch_all_ms, 3),
            "speedup_vs_5min_em_batch1": round((300.0 * 1000.0) / batch1_ms, 1),
        }

    s11_p, s21_p, s22_p = S_pred[:, :, 0, 0], S_pred[:, :, 1, 0], S_pred[:, :, 1, 1]
    frob2 = np.abs(s11_p) ** 2 + 2.0 * np.abs(s21_p) ** 2 + np.abs(s22_p) ** 2
    det = s11_p * s22_p - s21_p * s21_p
    disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
    per_sample_smax = np.max(np.sqrt(0.5 * (frob2 + np.sqrt(disc))), axis=1)

    f0_idx = int(np.argmin(np.abs(f_hz_arr - target_f0_hz)))
    sample_rows = []
    for i in range(n_samples):
        s21_p_db = to_db_clipped(S_pred[i, :, 1, 0])
        tz_p = extract_transmission_zeros(f_hz_arr, s21_p_db)
        smax_i = float(per_sample_smax[i])
        n_left = len(tz_p["left"])
        n_right = len(tz_p["right"])
        sample_rows.append(
            {
                "sample_id": i,
                "dataset_idx": i,
                "filename": str(val_filenames[i]),
                "sse": None,
                "mae_mag": None,
                "target_freq_db_diff": None,
                "passband_max_db_diff": None,
                "tz_count_diff": None,
                "tz_mismatch_mhz": None,
                "tz_depth_diff_db": None,
                "s21_f0_db": round(float(s21_p_db[f0_idx]), 3),
                "max_sigma_max": round(smax_i, 6),
                "is_passive": bool(smax_i <= 1.005),
                "tz_left_count": n_left,
                "tz_right_count": n_right,
                "tz_total_count": n_left + n_right,
                "tz_true": None,
                "tz_pred": tz_p,
            }
        )

    max_smax_all = float(np.max(per_sample_smax))
    n_over = int(np.sum(per_sample_smax > 1.005))
    physics_checks = {
        "nan_inf_count": 0,
        "max_reciprocity_diff": reciprocity_diff,
        "max_sigma_max_pred": round(max_smax_all, 6),
        "n_over_1_005": n_over,
        "passivity_rate": round(float(np.mean(per_sample_smax <= 1.005)), 4),
    }

    diag = {
        "model_id": model.model_id,
        "split": split_label,
        "has_ground_truth": False,
        "n_samples": int(n_samples),
        "val_r2": None,
        "val_magnitude_mae": None,
        "verdict": {
            "status": "PREDICTED",
            "reason": (
                f"Прогноз выполнен для {n_samples} примеров (без эталонных S; "
                f"max σ_max = {max_smax_all:.5f}, >1.005: {n_over})."
            ),
        },
        "physics_checks": physics_checks,
        "inference_benchmarks": benchmarks,
        "histograms": {},
        "top_lists": {},
        "samples": sample_rows,
    }
    return diag, S_pred.astype(np.complex64)


def evaluate_model(
    model_dir: Path,
    *,
    fold_name: str | None = None,
    device: str = "auto",
    bench_runs: int = 50,
) -> dict:
    """Run full evaluation and benchmarking on a black-box model in models/<id>/."""
    model_dir = model_dir.resolve()
    artifacts_dir = PROJECT_ROOT / "artifacts"
    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))

    resolved_fold = fold_name
    if resolved_fold is None:
        meta_path = model_dir / "train_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            resolved_fold = str(meta.get("fold", "fold_0"))
    if not resolved_fold or resolved_fold not in splits["folds"]:
        resolved_fold = "fold_0"

    val_idx = np.asarray(splits["folds"][resolved_fold]["val"], dtype=np.int64)
    with np.load(artifacts_dir / "dataset.npz") as ds:
        f_hz = ds["f_hz"].astype(np.float64)
        X_val = ds["X"][val_idx].astype(np.float64)
        S_val = ds["S"][val_idx]
        val_filenames = [str(x) for x in ds["filenames"][val_idx]]

    t_load0 = time.perf_counter()
    model = load_model_from_dir(model_dir, device=device)
    _sync_if_cuda(model.device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    diag_path = model_dir / "eval_diagnostics.json"
    existing_benchmarks = {}
    if diag_path.exists():
        old_diag = json.loads(diag_path.read_text(encoding="utf-8"))
        existing_benchmarks = old_diag.get("inference_benchmarks", {})

    diag, s_pred = compute_eval_diagnostics(
        model,
        X_val,
        S_val,
        f_hz,
        val_filenames,
        split_label=f"{resolved_fold}_val",
        dataset_indices=val_idx,
        bench_runs=max(10, bench_runs),
        check_bounds=True,
        existing_benchmarks=existing_benchmarks,
        load_ms=load_ms,
    )

    np.savez(model_dir / "val_predictions.npz", S_pred=s_pred, val_idx=val_idx)
    diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")

    b_entries = list(diag["inference_benchmarks"].values())
    b1 = b_entries[-1]["batch1_ms"] if b_entries else 0.0
    print(
        f"[EVAL DONE] {model.model_id} | device={model.device} | "
        f"R2={diag['val_r2']:.6f} | MagMAE={diag['val_magnitude_mae']:.5f} | "
        f"b1={b1:.3f} ms | verdict={diag['verdict']['status']}"
    )
    card_path = model_dir / "MODEL_CARD.md"
    if not card_path.exists() or len(card_path.read_text(encoding="utf-8").strip()) < 100:
        print(
            f"[WARN] {card_path} не заполнен! Создайте/обновите MODEL_CARD.md "
            "по шаблону models/_template/MODEL_CARD.md перед публикацией (publish_model.py его требует)."
        )
    return diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a black-box model in models/<id>/")
    parser.add_argument("model_dir", type=Path, help="Path to models/<model_id>")
    parser.add_argument("--fold", default=None, help="Fold name from artifacts/splits.json (default from train_meta or fold_0)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
    parser.add_argument("--verify-only", action="store_true", help="Only run fast contract check")
    parser.add_argument("--bench-runs", type=int, default=50, help="Single-sample timing repetitions")
    args = parser.parse_args()

    if args.verify_only:
        verify_contract(args.model_dir, device=args.device)
    else:
        evaluate_model(
            args.model_dir,
            fold_name=args.fold,
            device=args.device,
            bench_runs=args.bench_runs,
        )


if __name__ == "__main__":
    main()
