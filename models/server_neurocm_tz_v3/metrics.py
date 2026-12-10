"""Priority-driven validation metrics & checkpoint selection score (with explicit tail phase check)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ml.reference import case01_reference as ref
from src.inference import extract_transmission_zeros, max_sigma_max_np, to_db_clipped

PB_LOW_HZ = 12.712e9
PB_HIGH_HZ = 12.748e9
PB80_LOW_HZ = 12.7156e9
PB80_HIGH_HZ = 12.7444e9
SKIRT_LOW_HZ = (12.680e9, 12.712e9)
SKIRT_HIGH_HZ = (12.748e9, 12.780e9)


def _notch_metrics(f_hz: np.ndarray, s21_true_db: np.ndarray, s21_pred_db: np.ndarray) -> dict[str, float]:
    matches = missed = spurious = exact_cnt = 0
    shifts, depths = [], []
    for t_db, p_db in zip(s21_true_db, s21_pred_db):
        tz_t = extract_transmission_zeros(f_hz, t_db, prominence=3.0)
        tz_p = extract_transmission_zeros(f_hz, p_db, prominence=3.0)
        if len(tz_t["left"]) == len(tz_p["left"]) and len(tz_t["right"]) == len(tz_p["right"]):
            exact_cnt += 1
        for side in ("left", "right"):
            a, b = tz_t[side], tz_p[side]
            if a and b:
                dist = 1000.0 * np.abs(
                    np.asarray([d["freq_ghz"] for d in a])[:, None]
                    - np.asarray([d["freq_ghz"] for d in b])[None, :]
                )
                penalty = len(a) + 1.0
                cost = np.column_stack(
                    (np.where(dist <= 1.0, dist, 2.0 * penalty), np.full((len(a), len(a)), penalty))
                )
                rows, cols = linear_sum_assignment(cost)
                good = cols < len(b)
                rows, cols = rows[good], cols[good]
                shifts.extend(dist[rows, cols].tolist())
                depths.extend(abs(a[i]["depth_db"] - b[j]["depth_db"]) for i, j in zip(rows, cols))
                cnt = len(cols)
            else:
                cnt = 0
            matches += cnt
            missed += len(a) - cnt
            spurious += len(b) - cnt
    denom = 2 * matches + missed + spurious
    f1 = (2.0 * matches / denom) if denom > 0 else 0.0
    n_samples = len(s21_true_db)
    return {
        "tz_f1": float(f1),
        "tz_matched": int(matches),
        "tz_missed": int(missed),
        "tz_spurious": int(spurious),
        "tz_exact_count_rate": float(exact_cnt / max(n_samples, 1)),
        "tz_shift_mae_mhz": float(np.mean(shifts)) if shifts else 999.0,
        "tz_shift_p95_mhz": float(np.percentile(shifts, 95)) if shifts else 999.0,
        "tz_depth_mae_db": float(np.mean(depths)) if depths else 999.0,
        "tz_depth_p95_db": float(np.percentile(depths, 95)) if depths else 999.0,
    }


def _gd_ns(s21: np.ndarray, df_hz: float) -> np.ndarray:
    ph = np.unwrap(np.angle(s21), axis=-1)
    dph_df = np.gradient(ph, df_hz, axis=-1)
    return -dph_df / (2.0 * np.pi) * 1e9


def compute_val_selection_metrics(
    s_true: np.ndarray, s_pred: np.ndarray, f_hz: np.ndarray
) -> dict[str, float]:
    """Compute official + priority #1/#2/#3 metrics and phase-aware val_select_score (lower=better)."""
    off = ref.response_metrics(s_true, s_pred)
    sse = ref.per_sample_squared_error(s_true, s_pred)
    r2 = float(off["r2"])
    mag_mae = float(off["magnitude_mae"])

    s11_t, s21_t, s22_t = s_true[:, :, 0, 0], s_true[:, :, 1, 0], s_true[:, :, 1, 1]
    s11_p, s21_p, s22_p = s_pred[:, :, 0, 0], s_pred[:, :, 1, 0], s_pred[:, :, 1, 1]

    s21_t_db = to_db_clipped(s21_t)
    s21_p_db = to_db_clipped(s21_p)
    s11_t_db = to_db_clipped(s11_t)
    s11_p_db = to_db_clipped(s11_p)

    tz_stats = _notch_metrics(f_hz, s21_t_db, s21_p_db)

    m_skirt = ((f_hz >= SKIRT_LOW_HZ[0]) & (f_hz < SKIRT_LOW_HZ[1])) | (
        (f_hz > SKIRT_HIGH_HZ[0]) & (f_hz <= SKIRT_HIGH_HZ[1])
    )
    m_pb = (f_hz >= PB_LOW_HZ) & (f_hz <= PB_HIGH_HZ)
    m_pb80 = (f_hz >= PB80_LOW_HZ) & (f_hz <= PB80_HIGH_HZ)
    m_sb = (f_hz < SKIRT_LOW_HZ[0]) | (f_hz > SKIRT_HIGH_HZ[1])

    skirt_err = np.abs(s21_p_db[:, m_skirt] - s21_t_db[:, m_skirt])
    pb_s21_err = np.abs(s21_p_db[:, m_pb] - s21_t_db[:, m_pb])
    pb_s11_err = np.abs(s11_p_db[:, m_pb] - s11_t_db[:, m_pb])
    sb_err = np.abs(s21_p_db[:, m_sb] - s21_t_db[:, m_sb])

    il_t_pb = -s21_t_db[:, m_pb]
    il_p_pb = -s21_p_db[:, m_pb]
    pb_max_il_mae = float(np.mean(np.abs(il_p_pb.max(axis=1) - il_t_pb.max(axis=1))))

    df_hz = float(f_hz[1] - f_hz[0])
    gd_t = _gd_ns(s21_t, df_hz)
    gd_p = _gd_ns(s21_p, df_hz)
    gd_err_pb = np.abs(gd_p[:, m_pb] - gd_t[:, m_pb])
    gdr_t80 = gd_t[:, m_pb80].max(axis=1) - gd_t[:, m_pb80].min(axis=1)
    gdr_p80 = gd_p[:, m_pb80].max(axis=1) - gd_p[:, m_pb80].min(axis=1)

    f_ghz = f_hz / 1e9
    edge20, edge3 = [], []
    for t_curve, p_curve in zip(s21_t_db, s21_p_db):
        tm20, pm20 = np.where(t_curve > -20.0)[0], np.where(p_curve > -20.0)[0]
        if len(tm20) > 0 and len(pm20) > 0:
            edge20.append(max(abs(f_ghz[tm20[0]] - f_ghz[pm20[0]]), abs(f_ghz[tm20[-1]] - f_ghz[pm20[-1]])) * 1000.0)
        tm3 = np.where(t_curve >= t_curve.max() - 3.0)[0]
        pm3 = np.where(p_curve >= p_curve.max() - 3.0)[0]
        if len(tm3) > 0 and len(pm3) > 0:
            edge3.append(0.5 * (abs(f_ghz[tm3[0]] - f_ghz[pm3[0]]) + abs(f_ghz[tm3[-1]] - f_ghz[pm3[-1]])) * 1000.0)

    ph_s21 = np.abs(np.angle(s21_p * s21_t.conj(), deg=True))
    ph_s11 = np.abs(np.angle(s11_p * s11_t.conj(), deg=True))
    ph_s22 = np.abs(np.angle(s22_p * s22_t.conj(), deg=True))
    ph_sb = np.where(s21_t_db[:, m_sb] >= -100.0, ph_s21[:, m_sb], np.nan)

    p1 = np.abs(s11_p) ** 2 + np.abs(s21_p) ** 2
    p2 = np.abs(s22_p) ** 2 + np.abs(s21_p) ** 2
    viol_pct = float(100.0 * np.mean((p1 > 1.0 + 1e-9) | (p2 > 1.0 + 1e-9)))

    out = {
        "r2": r2,
        "mag_mae": mag_mae,
        "sse_med": float(np.median(sse)),
        "sse_p95": float(np.percentile(sse, 95)),
        "sse_max": float(np.max(sse)),
        **tz_stats,
        "skirt_s21_db_mae": float(np.mean(skirt_err)),
        "skirt_s21_db_p95": float(np.percentile(skirt_err, 95)),
        "pb_s21_db_mae": float(np.mean(pb_s21_err)),
        "pb_s21_db_p95": float(np.percentile(pb_s21_err, 95)),
        "pb_max_il_mae_db": pb_max_il_mae,
        "pb_s11_db_mae": float(np.mean(pb_s11_err)),
        "pb_gd_mae_ns": float(np.mean(gd_err_pb)),
        "pb_gd_p95_ns": float(np.percentile(gd_err_pb, 95)),
        "pb80_gdr_mae_ns": float(np.mean(np.abs(gdr_p80 - gdr_t80))),
        "pb80_gdr_p95_ns": float(np.percentile(np.abs(gdr_p80 - gdr_t80), 95)),
        "edge_20db_med_mhz": float(np.median(edge20)) if edge20 else 999.0,
        "edge_3db_mae_mhz": float(np.mean(edge3)) if edge3 else 999.0,
        "sb_s21_db_mae": float(np.mean(sb_err)),
        "sb_s21_db_p95": float(np.percentile(sb_err, 95)),
        "sb_phase_p95_deg": float(np.nanpercentile(ph_sb, 95)),
        "full_s21_phase_mae_deg": float(np.mean(ph_s21)),
        "full_s11_phase_mae_deg": float(np.mean(ph_s11)),
        "full_s22_phase_mae_deg": float(np.mean(ph_s22)),
        "max_sigma_max": float(max_sigma_max_np(s_pred)),
        "power_viol_pct": viol_pct,
    }

    tz_term = (
        0.35 * ((1.0 - out["tz_f1"]) / 0.03)
        + 0.25 * (out["tz_shift_p95_mhz"] / 0.45)
        + 0.20 * (out["tz_depth_p95_db"] / 3.5)
        + 0.20 * (out["skirt_s21_db_mae"] / 0.34)
    )
    pb_term = (
        0.28 * (out["pb_s21_db_mae"] / 0.18)
        + 0.22 * (out["pb_max_il_mae_db"] / 0.45)
        + 0.28 * (out["pb_gd_mae_ns"] / 1.25)
        + 0.22 * (out["pb_s11_db_mae"] / 0.15)
    )
    global_term = (
        0.45 * ((1.0 - r2) / 0.0008)
        + 0.45 * (mag_mae / 0.0016)
        + 0.10 * (out["full_s21_phase_mae_deg"] / 0.80)
    )
    sb_term = (
        0.40 * (out["sb_s21_db_mae"] / 0.08)
        + 0.30 * (out["sb_s21_db_p95"] / 0.20)
        + 0.30 * (out["sb_phase_p95_deg"] / 0.50)
    )
    out["val_select_score"] = float(0.42 * tz_term + 0.30 * pb_term + 0.20 * global_term + 0.08 * sb_term)
    return out
