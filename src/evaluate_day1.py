"""Step 5: Diagnostics on fold_0 val, anomaly lists, plots, and Go / No-Go report."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.reference import case01_reference as ref  # noqa: E402
from src.inference import (  # noqa: E402
    PASSBAND_WINDOW_HZ,
    TARGET_F0_HZ,
    extract_transmission_zeros,
    phase_deg_with_breaks,
    to_db_clipped,
)
from src.losses import max_sigma_max_np  # noqa: E402


def _import_matplotlib():
    try:
        import matplotlib
    except ImportError:
        sys_site = "/usr/lib/python3.14/site-packages"
        if sys_site not in sys.path:
            sys.path.append(sys_site)
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _match_tz_side(true_list: list[dict], pred_list: list[dict]) -> tuple[int, float, float]:
    """Match detected transmission zeros on one skirt (left or right)."""
    count_diff = abs(len(true_list) - len(pred_list))
    if not true_list or not pred_list:
        return count_diff, (0.0 if count_diff == 0 else float("nan")), (0.0 if count_diff == 0 else float("nan"))

    max_shift_mhz = 0.0
    max_depth_diff_db = 0.0
    for t_item in true_list:
        nearest = min(pred_list, key=lambda p_item: abs(p_item["freq_ghz"] - t_item["freq_ghz"]))
        shift_mhz = abs(nearest["freq_ghz"] - t_item["freq_ghz"]) * 1000.0
        depth_diff = abs(nearest["depth_db"] - t_item["depth_db"])
        if shift_mhz > max_shift_mhz:
            max_shift_mhz = shift_mhz
        if depth_diff > max_depth_diff_db:
            max_depth_diff_db = depth_diff
    return count_diff, max_shift_mhz, max_depth_diff_db


def _make_histogram(values: np.ndarray, bins: int = 30) -> dict:
    counts, edges = np.histogram(values, bins=bins)
    return {
        "counts": counts.tolist(),
        "edges": [float(e) for e in edges],
    }


def _plot_amp_phase(
    plt,
    out_path: Path,
    title: str,
    f_ghz: np.ndarray,
    s_true: np.ndarray,
    s_pred: np.ndarray,
    tz_true: dict,
    tz_pred: dict,
    subtitle: str,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), dpi=150)

    s21_t_db = to_db_clipped(s_true[:, 1, 0])
    s21_p_db = to_db_clipped(s_pred[:, 1, 0])
    s11_t_db = to_db_clipped(s_true[:, 0, 0])
    s11_p_db = to_db_clipped(s_pred[:, 0, 0])
    s22_t_db = to_db_clipped(s_true[:, 1, 1])
    s22_p_db = to_db_clipped(s_pred[:, 1, 1])

    # 1. Full band amplitude
    ax = axes[0]
    ax.plot(f_ghz, s21_t_db, color="#0284c7", lw=1.6, label="|S21| true")
    ax.plot(f_ghz, s21_p_db, color="#38bdf8", lw=1.4, ls="--", label="|S21| pred")
    ax.plot(f_ghz, s11_t_db, color="#e11d48", lw=1.3, label="|S11| true")
    ax.plot(f_ghz, s11_p_db, color="#fb7185", lw=1.2, ls="--", label="|S11| pred")
    ax.plot(f_ghz, s22_t_db, color="#7c3aed", lw=1.1, alpha=0.85, label="|S22| true")
    ax.plot(f_ghz, s22_p_db, color="#c084fc", lw=1.1, ls="--", alpha=0.85, label="|S22| pred")
    ax.axvline(TARGET_F0_HZ / 1e9, color="#64748b", ls=":", lw=1.0, label="f0 = 12.73 GHz")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(f"{title}\n{subtitle}", fontsize=11)
    ax.set_ylim(-90, 3)
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=8, loc="lower center")

    # 2. Passband + skirts zoom with TZ markers
    ax = axes[1]
    zmask = (f_ghz >= 12.67) & (f_ghz <= 12.79)
    ax.plot(f_ghz[zmask], s21_t_db[zmask], color="#0284c7", lw=1.8, label="|S21| true")
    ax.plot(f_ghz[zmask], s21_p_db[zmask], color="#f97316", lw=1.5, ls="--", label="|S21| pred")
    ax.plot(f_ghz[zmask], s11_t_db[zmask], color="#e11d48", lw=1.2, alpha=0.8, label="|S11| true")
    ax.plot(f_ghz[zmask], s11_p_db[zmask], color="#fb7185", lw=1.1, ls="--", alpha=0.8, label="|S11| pred")
    ax.axvline(TARGET_F0_HZ / 1e9, color="#64748b", ls=":", lw=1.0)
    for side in ("left", "right"):
        for item in tz_true[side]:
            ax.axvline(item["freq_ghz"], color="#0284c7", ls="-.", lw=0.9, alpha=0.7)
        for item in tz_pred[side]:
            ax.axvline(item["freq_ghz"], color="#f97316", ls=":", lw=1.1, alpha=0.8)
    ax.set_ylabel("Zoom |S| (dB)")
    ax.set_ylim(-85, 3)
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=8, loc="lower center")

    # 3. Phase with ±180° breaks
    ax = axes[2]
    p21_t = np.array([np.nan if v is None else v for v in phase_deg_with_breaks(s_true[:, 1, 0])])
    p21_p = np.array([np.nan if v is None else v for v in phase_deg_with_breaks(s_pred[:, 1, 0])])
    p11_t = np.array([np.nan if v is None else v for v in phase_deg_with_breaks(s_true[:, 0, 0])])
    p11_p = np.array([np.nan if v is None else v for v in phase_deg_with_breaks(s_pred[:, 0, 0])])
    ax.plot(f_ghz, p21_t, color="#0284c7", lw=1.4, label="∠S21 true")
    ax.plot(f_ghz, p21_p, color="#f97316", lw=1.2, ls="--", label="∠S21 pred")
    ax.plot(f_ghz, p11_t, color="#e11d48", lw=1.1, alpha=0.8, label="∠S11 true")
    ax.plot(f_ghz, p11_p, color="#fb7185", lw=1.0, ls="--", alpha=0.8, label="∠S11 pred")
    ax.set_ylabel("Phase (deg)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylim(-185, 185)
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_error_hist(plt, out_path: Path, sse: np.ndarray, mae_mag: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    for ax, arr, name, color in (
        (axes[0], sse, "Per-sample SSE (fold_0 val)", "#2563eb"),
        (axes[1], mae_mag, "Per-sample Magnitude MAE (fold_0 val)", "#0d9488"),
    ):
        med = float(np.median(arr))
        p95 = float(np.percentile(arr, 95))
        ax.hist(arr, bins=35, color=color, alpha=0.8, edgecolor="white", linewidth=0.4)
        ax.axvline(med, color="#f59e0b", ls="--", lw=1.6, label=f"Median = {med:.4g}")
        ax.axvline(p95, color="#ef4444", ls="-.", lw=1.6, label=f"p95 = {p95:.4g}")
        ax.set_title(name)
        ax.set_xlabel(name)
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def decide_verdict(
    val_r2: float,
    val_mae: float,
    svd_r2: float,
    passband_edge_median_mhz: float,
    tz_median_mhz: float,
) -> tuple[str, str]:
    """Apply Day-1 Go / No-Go criteria from PROJECT.md."""
    if val_r2 > 0.99 and val_mae < 0.01 and passband_edge_median_mhz < 3.0 and tz_median_mhz < 5.0:
        return (
            "GO",
            f"GO (Зелёный): val R² = {val_r2:.6f} (> 0.99), magnitude MAE = {val_mae:.5f} (< 0.01), "
            f"медианная ошибка границ полосы (-20 дБ) {passband_edge_median_mhz:.2f} МГц, "
            f"медианный сдвиг нулей передачи {tz_median_mhz:.2f} МГц.",
        )
    if val_r2 >= 0.90:
        return (
            "DEBUG",
            f"DEBUG (Жёлтый): val R² = {val_r2:.6f}, magnitude MAE = {val_mae:.5f}, "
            f"медиана границ полосы {passband_edge_median_mhz:.2f} МГц, медианный сдвиг TZ {tz_median_mhz:.2f} МГц.",
        )
    return (
        "NO-GO",
        f"NO-GO (Красный): val R² = {val_r2:.6f} (< 0.90) при SVD R² = {svd_r2:.8f}.",
    )


def write_day1_report(
    report_path: Path,
    metrics_summary: dict,
    diag: dict,
    best_sample: dict,
    worst_sample: dict,
) -> None:
    prep = metrics_summary["prepare"]
    svd = metrics_summary["svd_audit"]
    models = metrics_summary["models"]
    best_info = metrics_summary["best_model"]
    timings = metrics_summary["timings"]
    phys = diag["physics_checks"]
    verdict = diag["verdict"]

    lines = [
        "# Отчёт Дня 1: Прототип суррогатной модели СВЧ-фильтра (Кейс 1)",
        "",
        f"## 1. Итоговый вердикт: **{verdict['status']}**",
        "",
        f"> {verdict['reason']}",
        "",
        "## 2. Среда, подготовка данных и защита от утечек",
        "",
        f"- Оборудование: `{prep['hardware']['gpu_name']}`, CPU cores: `{prep['hardware']['cpu_count']}`",
        f"- Стек: Python `{prep['hardware']['platform']}`, PyTorch `{prep['hardware']['torch_version']}` (CUDA `{prep['hardware']['cuda_version']}`), NumPy `{prep['hardware']['numpy_version']}`",
        f"- Объём датасета: `{prep['n_samples']}` `.s2p`-файлов (`{prep['n_unique_x']}` уникальных геометрий), `{prep['n_frequencies']}` частотных точек (`{prep['f_min_hz']/1e9:.6f}`–`{prep['f_max_hz']/1e9:.6f}` ГГц)",
        f"- Время подготовки (`src/prepare_data.py`): **{prep['prep_time_sec']} с**",
        f"- Инварианты: `max|S12 - S21| = {prep['max_reciprocity_diff_s12_s21']:.3e}`, `max|S11 - S22| = {prep['max_symmetry_diff_s11_s22']:.4f}`",
        "- Разделение (`seed = 42`): `internal_test = 1000` (заморожен на День 1), 5 фолдов по `1000` (`fold_0`: `train = 4000`, `val = 1000`).",
        "",
        "## 3. Аудит комплексного POD/SVD (`fold_0`)",
        "",
        f"Выбранный ранг: **`r_c = {svd['selected_r_c']}`** (ортонормированность базиса: `ortho_err = {svd['ortho_error']:.2e}`).",
        "",
        "| Ранг `r_c` | `R²` (val) | `magnitude MAE` | `MAE|S21|` полоса (`>0.1`) | `MAE|S21|` загражд. (`<0.01`) | Доля энергии |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in svd["ranks"]:
        mark = " **← выбран**" if row["r_c"] == svd["selected_r_c"] else ""
        lines.append(
            f"| {row['r_c']}{mark} | {row['r2']:.8f} | {row['magnitude_mae']:.3e} | "
            f"{row['mae_s21_passband']:.3e} | {row['mae_s21_stopband']:.3e} | {row['explained_energy']:.8f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Сравнение моделей на `fold_0 val` (`1000` вариантов)",
            "",
            "| Модель | Loss | Эпохи (best) | Время обучения (с) | `R²` | `magnitude MAE` | Median SSE | p95 SSE | `max σ_max` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ("baseline_mse", "baseline_composite", "tabm"):
        if key not in models:
            continue
        m = models[key]
        mark = " **← лучшая**" if key == best_info["best_model"] else ""
        lines.append(
            f"| `{m['name']}` ({m['arch']}){mark} | `{m['loss_mode']}` | "
            f"{m['epochs_ran']} ({m['best_epoch']}) | {m['train_time_sec']:.1f} | "
            f"**{m['val_r2']:.6f}** | **{m['val_magnitude_mae']:.5f}** | "
            f"{m['val_sse_median']:.4f} | {m['val_sse_p95']:.4f} | {m['max_sigma_max']:.5f} |"
        )

    lines.extend(
        [
            "",
            f"Ориентир из статьи авторов кейса (3D-расчёты): `magnitude MAE = 2.18e-3 – 4.05e-3`.",
            "",
            "## 5. Тайминги инференса (`src/inference.py`)",
            "",
            "| Устройство | Загрузка модели (мс) | `batch = 1` (мс) | `batch = 1000` (мс) | Ускорение vs 5-мин ЭМ (`batch=1`) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for dev in ("cuda", "cpu"):
        if dev in timings:
            t = timings[dev]
            lines.append(
                f"| `{dev.upper()}` | {t['load_ms']} | {t['batch1_ms']} | {t['batch1000_ms']} | **{t['speedup_vs_5min_em_batch1']:,.0f}×** |"
            )

    lines.extend(
        [
            "",
            "## 6. Проверка физической корректности и нулей передачи (`fold_0 val`)",
            "",
            f"- Ошибки `NaN`/`Inf`: **{phys['nan_inf_count']}**",
            f"- Нарушение взаимности `max|S12 - S21|`: **{phys['max_reciprocity_diff']:.1e}**",
            f"- Пассивность `max σ_max` (pred vs true): **{phys['max_sigma_max_pred']:.5f}** vs **{phys['max_sigma_max_true']:.5f}** (вариантов с `σ_max > 1.005`: `{phys['n_over_1_005']}`)",
            f"- Ошибка границ полосы пропускания (-20 дБ): медиана **{phys['passband_edge_median_mhz']:.3f} МГц**, p95 **{phys['passband_edge_p95_mhz']:.3f} МГц**",
            f"- Сопоставленные нули передачи (найдены на `{phys['tz_matched_samples']}/1000` примерах): медиана сдвига **{phys['tz_median_mismatch_mhz']:.3f} МГц**, p95 **{phys['tz_p95_mismatch_mhz']:.3f} МГц**; точное совпадение числа пиков без фильтра по дБ: `{phys['tz_exact_count_match_rate'] * 100:.1f}%`",
            f"- Разница `|S21(12.73 ГГц)|`: медиана **{phys['target_db_diff_median']:.4f} дБ**, p95 **{phys['target_db_diff_p95']:.4f} дБ**",
            "",
            "### Точки роста на День 2",
            "",
            "- Линейная ошибка в полосе заграждения (`|S21| < -45 дБ`) порождает вторичные локальные минимумы при детекции нулей передачи в логарифмическом масштабе (`tz_exact_count_match_rate = 15.2%`); на День 2 стоит добавить логарифмическую/относительную компоненту лосса на заграждении.",
            "- Усилить штраф пассивности PEL (`46/1000` примеров имеют `σ_max > 1.005`, максимум `1.1467`).",
            "- Перейти к 5-фолдовому ансамблю (`internal_test` остаётся замороженным до финальной проверки).",
            "",
            "## 7. Анализ лучшего и худшего примеров (`fold_0 val`)",
            "",
            f"- **Лучший пример:** `val_id={best_sample['sample_id']}` (`{best_sample['filename']}`), `SSE={best_sample['sse']:.5f}`, `MAE|S|={best_sample['mae_mag']:.5f}`, `Δ|S21(f0)|={best_sample['target_freq_db_diff']:.4f} дБ`, `max ΔTZ={best_sample['tz_mismatch_mhz']:.3f} МГц`.",
            f"- **Худший пример:** `val_id={worst_sample['sample_id']}` (`{worst_sample['filename']}`), `SSE={worst_sample['sse']:.5f}`, `MAE|S|={worst_sample['mae_mag']:.5f}`, `Δ|S21(f0)|={worst_sample['target_freq_db_diff']:.4f} дБ`, `max ΔTZ={worst_sample['tz_mismatch_mhz']}` МГц (`tz_count_diff={worst_sample['tz_count_diff']}`).",
            "",
            "### Графики диагностики",
            "",
            "![Лучший прогноз на fold_0 val](figures/best_amp_phase.png)",
            "",
            "![Худший прогноз на fold_0 val](figures/worst_amp_phase.png)",
            "",
            "![Гистограммы ошибок на fold_0 val](figures/val_error_hist.png)",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    plt = _import_matplotlib()

    artifacts_dir = PROJECT_ROOT / "artifacts"
    fold0_dir = artifacts_dir / "fold0"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((artifacts_dir / "splits.json").read_text(encoding="utf-8"))
    val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)
    test_set = set(splits["internal_test"])
    assert len(set(val_idx.tolist()) & test_set) == 0, "Data leakage with internal_test!"

    metrics_summary = json.loads((fold0_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    best_name = metrics_summary["best_model"]["best_model"]

    with np.load(artifacts_dir / "dataset.npz") as ds:
        f_hz = ds["f_hz"].astype(np.float64)
        X_val = ds["X"][val_idx].astype(np.float64)
        S_val = ds["S"][val_idx]
        val_filenames = ds["filenames"][val_idx]

    with np.load(fold0_dir / best_name / "val_predictions.npz") as vp:
        S_pred = vp["S_pred"]
        vp_idx = vp["val_idx"]
        assert np.array_equal(vp_idx, val_idx)

    assert np.isfinite(S_pred).all(), "NaN/Inf in S_pred!"
    reciprocity_diff = float(np.max(np.abs(S_pred[:, :, 0, 1] - S_pred[:, :, 1, 0])))
    assert reciprocity_diff == 0.0, f"Reciprocity diff {reciprocity_diff} != 0"

    ref_metrics = ref.response_metrics(S_val, S_pred)
    sse_all = ref.per_sample_squared_error(S_val, S_pred)

    # Per-sample |S_pred| - |S_true| MAE over S11, S21, S22
    t_sel = S_val[:, :, [0, 1, 1], [0, 0, 1]]
    p_sel = S_pred[:, :, [0, 1, 1], [0, 0, 1]]
    mae_mag_all = np.mean(np.abs(np.abs(p_sel) - np.abs(t_sel)), axis=(1, 2))

    f0_idx = int(np.argmin(np.abs(f_hz - TARGET_F0_HZ)))
    pb_mask = (f_hz >= PASSBAND_WINDOW_HZ[0]) & (f_hz <= PASSBAND_WINDOW_HZ[1])
    f_ghz = f_hz / 1e9

    sample_rows = []
    tz_cache = {}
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
        tz_cache[i] = (tz_t, tz_p)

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

    # Per-sample sigma_max on pred and true
    s11_p, s21_p, s22_p = S_pred[:, :, 0, 0], S_pred[:, :, 1, 0], S_pred[:, :, 1, 1]
    frob2 = np.abs(s11_p) ** 2 + 2.0 * np.abs(s21_p) ** 2 + np.abs(s22_p) ** 2
    det = s11_p * s22_p - s21_p * s21_p
    disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
    smax_all = np.sqrt(0.5 * (frob2 + np.sqrt(disc)))
    per_sample_smax = np.max(smax_all, axis=1)

    tz_exact_rate = float(np.mean([1.0 if r["tz_count_diff"] == 0 else 0.0 for r in sample_rows]))
    tz_median_mhz = float(np.median(valid_tz_shifts)) if valid_tz_shifts else 999.0
    tz_p95_mhz = float(np.percentile(valid_tz_shifts, 95)) if valid_tz_shifts else 999.0
    pb_edge_med = float(np.median(passband_edge_errs)) if passband_edge_errs else 999.0
    pb_edge_p95 = float(np.percentile(passband_edge_errs, 95)) if passband_edge_errs else 999.0
    target_diffs = np.array([r["target_freq_db_diff"] for r in sample_rows], dtype=np.float64)

    verdict_status, verdict_reason = decide_verdict(
        val_r2=float(ref_metrics["r2"]),
        val_mae=float(ref_metrics["magnitude_mae"]),
        svd_r2=float(metrics_summary["svd_audit"]["ranks"][-1]["r2"]),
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

    diag = {
        "split": "fold_0_val",
        "n_samples": int(len(val_idx)),
        "best_model": best_name,
        "val_r2": float(ref_metrics["r2"]),
        "val_magnitude_mae": float(ref_metrics["magnitude_mae"]),
        "verdict": {
            "status": verdict_status,
            "reason": verdict_reason,
        },
        "physics_checks": physics_checks,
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
    (fold0_dir / "eval_diagnostics.json").write_text(
        json.dumps(diag, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metrics_summary["physics_checks"] = physics_checks
    metrics_summary["verdict"] = diag["verdict"]
    (fold0_dir / "metrics_summary.json").write_text(
        json.dumps(metrics_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    best_id = best_sorted[0]["sample_id"]
    worst_id = worst_sorted[0]["sample_id"]
    _plot_amp_phase(
        plt,
        figures_dir / "best_amp_phase.png",
        f"Best Prediction on fold_0 val (val_id={best_id}, {best_name})",
        f_ghz,
        S_val[best_id],
        S_pred[best_id],
        *tz_cache[best_id],
        f"SSE={best_sorted[0]['sse']:.5f} | MagMAE={best_sorted[0]['mae_mag']:.5f} | Δ|S21(f0)|={best_sorted[0]['target_freq_db_diff']:.4f} dB",
    )
    _plot_amp_phase(
        plt,
        figures_dir / "worst_amp_phase.png",
        f"Worst Prediction on fold_0 val (val_id={worst_id}, {best_name})",
        f_ghz,
        S_val[worst_id],
        S_pred[worst_id],
        *tz_cache[worst_id],
        f"SSE={worst_sorted[0]['sse']:.5f} | MagMAE={worst_sorted[0]['mae_mag']:.5f} | Δ|S21(f0)|={worst_sorted[0]['target_freq_db_diff']:.4f} dB",
    )
    _plot_error_hist(plt, figures_dir / "val_error_hist.png", sse_all, mae_mag_all)

    write_day1_report(
        reports_dir / "day1_report.md",
        metrics_summary,
        diag,
        best_sorted[0],
        worst_sorted[0],
    )

    print(f"Saved {fold0_dir / 'eval_diagnostics.json'} and {reports_dir / 'day1_report.md'}")
    print(f"VERDICT: {verdict_status} — {verdict_reason}")


if __name__ == "__main__":
    main()
