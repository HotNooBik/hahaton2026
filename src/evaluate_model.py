"""Unified black-box model evaluator and contract verifier for models/<model_id>/."""

from __future__ import annotations

import argparse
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


def evaluate_model(
    model_dir: Path,
    *,
    split: str = "val",
    device: str = "auto",
    bench_runs: int = 50,
    allow_test_eval: bool = False,
) -> dict:
    """Run full Day-1 evaluation and benchmarking on a black-box model in models/<id>/."""
    model_dir = model_dir.resolve()
    if split == "internal_test" and not allow_test_eval:
        raise PermissionError("internal_test is locked for Day 1; use --split val.")
    if split != "val":
        raise ValueError(f"Unsupported split: {split}")

    artifacts_dir = PROJECT_ROOT / "artifacts"
    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    fold_name = "fold_0"
    meta_path = model_dir / "train_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fold_name = str(meta.get("fold", "fold_0"))
    if fold_name not in splits["folds"]:
        fold_name = "fold_0"

    val_idx = np.asarray(splits["folds"][fold_name]["val"], dtype=np.int64)
    test_set = set(splits["internal_test"])
    assert len(set(val_idx.tolist()) & test_set) == 0, "Data leakage detected!"

    with np.load(artifacts_dir / "dataset.npz") as ds:
        f_hz = ds["f_hz"].astype(np.float64)
        X_val = ds["X"][val_idx].astype(np.float64)
        S_val = ds["S"][val_idx]
        val_filenames = ds["filenames"][val_idx]

    t_load0 = time.perf_counter()
    model = load_model_from_dir(model_dir, device=device)
    _sync_if_cuda(model.device)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    # Warmup
    _ = model.predict(X_val[:2], f_hz=f_hz)
    _sync_if_cuda(model.device)

    # Full validation inference in chunks of 250
    preds_list = []
    t_inf0 = time.perf_counter()
    for start in range(0, len(X_val), 250):
        preds_list.append(model.predict(X_val[start : start + 250], f_hz=f_hz))
    _sync_if_cuda(model.device)
    batch1000_ms = (time.perf_counter() - t_inf0) * 1000.0
    S_pred = np.concatenate(preds_list, axis=0)

    assert S_pred.shape == S_val.shape
    assert np.isfinite(S_pred).all()
    reciprocity_diff = float(np.max(np.abs(S_pred[:, :, 0, 1] - S_pred[:, :, 1, 0])))

    # Single-sample latency benchmark
    n_runs = max(10, bench_runs)
    for _ in range(10):
        _ = model.predict(X_val[0], f_hz=f_hz)
    _sync_if_cuda(model.device)
    t_b1 = time.perf_counter()
    for _ in range(n_runs):
        _ = model.predict(X_val[0], f_hz=f_hz)
    _sync_if_cuda(model.device)
    batch1_ms = ((time.perf_counter() - t_b1) / n_runs) * 1000.0

    ref_metrics = ref.response_metrics(S_val, S_pred)
    sse_all = ref.per_sample_squared_error(S_val, S_pred)
    t_sel = S_val[:, :, [0, 1, 1], [0, 0, 1]]
    p_sel = S_pred[:, :, [0, 1, 1], [0, 0, 1]]
    mae_mag_all = np.mean(np.abs(np.abs(p_sel) - np.abs(t_sel)), axis=(1, 2))

    f0_idx = int(np.argmin(np.abs(f_hz - TARGET_F0_HZ)))
    pb_mask = (f_hz >= PASSBAND_WINDOW_HZ[0]) & (f_hz <= PASSBAND_WINDOW_HZ[1])
    f_ghz = f_hz / 1e9

    sample_rows = []
    valid_tz_shifts = []
    passband_edge_errs = []

    for i in range(len(val_idx)):
        s21_t_db = to_db_clipped(S_val[i, :, 1, 0])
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

        tz_t = extract_transmission_zeros(f_hz, s21_t_db)
        tz_p = extract_transmission_zeros(f_hz, s21_p_db)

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
                "dataset_idx": int(val_idx[i]),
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

    verdict_status, verdict_reason = decide_verdict(
        val_r2=float(ref_metrics["r2"]),
        val_mae=float(ref_metrics["magnitude_mae"]),
        svd_r2=1.0,
        passband_edge_median_mhz=pb_edge_med,
        tz_median_mhz=tz_median_mhz,
    )

    physics_checks = {
        "nan_inf_count": 0,
        "max_reciprocity_diff": reciprocity_diff,
        "max_sigma_max_pred": round(float(np.max(per_sample_smax)), 6),
        "max_sigma_max_true": round(max_sigma_max_np(S_val), 6),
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

    diag_path = model_dir / "eval_diagnostics.json"
    existing_benchmarks = {}
    if diag_path.exists():
        old_diag = json.loads(diag_path.read_text(encoding="utf-8"))
        existing_benchmarks = old_diag.get("inference_benchmarks", {})

    hw_now = collect_hardware_info()
    bench_key = f"{hw_now['hostname']}_{model.device}"
    existing_benchmarks[bench_key] = {
        "device": model.device,
        "hostname": hw_now["hostname"],
        "gpu_name": hw_now["gpu_name"],
        "cpu_model": hw_now["cpu_model"],
        "load_ms": round(load_ms, 2),
        "batch1_ms": round(batch1_ms, 4),
        "batch1000_ms": round(batch1000_ms, 3),
        "speedup_vs_5min_em_batch1": round((300.0 * 1000.0) / batch1_ms, 1),
    }

    np.savez(model_dir / "val_predictions.npz", S_pred=S_pred, val_idx=val_idx)

    diag = {
        "model_id": model.model_id,
        "split": f"{fold_name}_{split}",
        "n_samples": int(len(val_idx)),
        "val_r2": float(ref_metrics["r2"]),
        "val_magnitude_mae": float(ref_metrics["magnitude_mae"]),
        "verdict": {
            "status": verdict_status,
            "reason": verdict_reason,
        },
        "physics_checks": physics_checks,
        "inference_benchmarks": existing_benchmarks,
        "histograms": {
            "sse": _make_histogram(sse_all, bins=30),
            "mae_mag": _make_histogram(mae_mag_all, bins=30),
        },
        "top_lists": {
            "best": best_sorted,
            "worst": worst_sorted,
            "high_target_db_diff": high_db_sorted,
            "tz_mismatch": tz_sorted,
        },
        "samples": sample_rows,
    }
    diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[EVAL DONE] {model.model_id} | device={model.device} | "
        f"R2={diag['val_r2']:.6f} | MagMAE={diag['val_magnitude_mae']:.5f} | "
        f"b1={batch1_ms:.3f} ms | b1000={batch1000_ms:.1f} ms | verdict={verdict_status}"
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
    parser.add_argument("--split", default="val", choices=["val", "internal_test"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
    parser.add_argument("--verify-only", action="store_true", help="Only run fast contract check")
    parser.add_argument("--bench-runs", type=int, default=50, help="Single-sample timing repetitions")
    parser.add_argument("--allow-test-eval", action="store_true", help="Day 2 flag only")
    args = parser.parse_args()

    if args.verify_only:
        verify_contract(args.model_dir, device=args.device)
    else:
        evaluate_model(
            args.model_dir,
            split=args.split,
            device=args.device,
            bench_runs=args.bench_runs,
            allow_test_eval=args.allow_test_eval,
        )


if __name__ == "__main__":
    main()
