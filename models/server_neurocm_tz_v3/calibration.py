"""Nested-OOF Stage 2 passive S11/S22 reflection merge & Stage 3 S21 tail calibrator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

from ml.reference import case01_reference as ref
from .layers import project_passivity_np
from .metrics import compute_val_selection_metrics

DB_FLOOR = 1e-7
PHASE_FLOOR_DB = -100.0
AMP_CLAMP_DB = 1.5
PHASE_CLAMP_RAD = float(np.deg2rad(5.0))
REFLECTION_WINDOW_HZ = (12.68e9, 12.78e9)
REFLECTION_TRANSITION_HZ = 3.0e6


def _as_np(val) -> np.ndarray:
    return val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)


def db_np(mag: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(mag, DB_FLOOR))


def window_taper(freq: np.ndarray, window: tuple[float, float], transition_hz: float) -> np.ndarray:
    lo, hi = window
    dist = np.minimum(freq - lo, hi - freq)
    inner = np.clip(dist / transition_hz, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * inner)


def largest_sigma(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
    trace = np.abs(a) ** 2 + np.abs(d) ** 2 + 2.0 * np.abs(b) ** 2
    det = np.abs(a * d - b * b) ** 2
    return np.sqrt(0.5 * (trace + np.sqrt(np.maximum(trace**2 - 4.0 * det, 0.0))))


def merge_reflections(
    base: np.ndarray,
    replacement: np.ndarray,
    mask: np.ndarray,
    taper: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Convex reflection update for (S11, S22) with S21 held fixed and sigma_max <= 1 guaranteed."""
    a, d = base[:, 0, mask], base[:, 2, mask]
    b = base[:, 1, mask]
    da = (replacement[:, 0] - a) * taper
    dd = (replacement[:, 1] - d) * taper
    bad = largest_sigma(a + da, b, d + dd) > 1.0
    if bad.any():
        lo = np.zeros(int(bad.sum()), dtype=np.float64)
        hi = np.ones_like(lo)
        aa, bb, dd0, xa, xd = a[bad], b[bad], d[bad], da[bad], dd[bad]
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            accepted = largest_sigma(aa + mid * xa, bb, dd0 + mid * xd) <= 1.0
            lo = np.where(accepted, mid, lo)
            hi = np.where(accepted, hi, mid)
        da[bad] *= lo
        dd[bad] *= lo
    out = base.copy()
    out[:, 0, mask] += da
    out[:, 2, mask] += dd
    return out, int(np.count_nonzero(bad))


def _ridge_fit(design: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    gram = design.T @ design
    penalty = np.eye(len(gram)) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ target).astype(np.float64)


def _quadratic_design(std_x: np.ndarray) -> np.ndarray:
    use = std_x.astype(np.float64)
    i, j = np.triu_indices(use.shape[1])
    return np.column_stack((np.ones(len(use)), use, use[:, i] * use[:, j]))


def _s11_features(x_mm: np.ndarray, cm_curves: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
    center_freqs = 12.73e9 + 1e6 * np.array([-16.0, -8.0, 0.0, 8.0, 16.0])
    probes = np.abs(f_hz[:, None] - center_freqs).argmin(axis=0)
    s11_db = db_np(np.abs(cm_curves[:, 0, probes]))
    s22_db = db_np(np.abs(cm_curves[:, 2, probes]))
    return np.column_stack((x_mm, s11_db, s22_db)).astype(np.float64)


def fit_s11_oof_calibrator(
    x_oof: np.ndarray,
    oof_curves: np.ndarray,
    s_true_oof: np.ndarray,
    inner_folds: list[np.ndarray],
    f_hz: np.ndarray,
    rank: int = 48,
) -> dict:
    """Fit passive OOF S11/S22 residual SVD+Ridge strictly via inner 5-fold CV."""
    n = len(x_oof)
    n_freq = len(f_hz)
    raw = _s11_features(x_oof, oof_curves, f_hz)
    feat_mean = raw.mean(axis=0)
    feat_scale = np.maximum(raw.std(axis=0), 1e-5)
    std_x = np.clip((raw - feat_mean) / feat_scale, -7.0, 7.0)
    design = _quadratic_design(std_x)

    y_true_s11_s22 = np.concatenate([s_true_oof[:, :, 0, 0], s_true_oof[:, :, 1, 1]], axis=1)
    y_oof_s11_s22 = np.concatenate([oof_curves[:, 0, :], oof_curves[:, 2, :]], axis=1)
    res_full = y_true_s11_s22 - y_oof_s11_s22

    # Precompute per-fold SVD+Ridge candidates over alpha and mode (center_only vs full_band)
    alphas = (30.0, 100.0, 300.0, 1000.0)
    all_idx = np.arange(n)

    ref_taper_center = window_taper(f_hz, REFLECTION_WINDOW_HZ, REFLECTION_TRANSITION_HZ)
    center_mask = ref_taper_center > 0.0
    full_mask = np.ones(n_freq, dtype=bool)
    full_taper = np.ones(n_freq, dtype=np.float64)

    oof_preds = {(a, mode): np.zeros((n, 2, n_freq), dtype=np.complex128) for a in alphas for mode in ("center", "full")}
    for va_idx in inner_folds:
        tr_idx = all_idx[~np.isin(all_idx, va_idx)]
        mu = res_full[tr_idx].mean(axis=0)
        rc = res_full[tr_idx] - mu
        _, _, vh_full = np.linalg.svd(rc, full_matrices=False)
        vh = vh_full[:rank]
        coeffs = rc @ vh.conj().T
        targets = np.concatenate([coeffs.real, coeffs.imag], axis=1)
        for alpha in alphas:
            w = _ridge_fit(design[tr_idx], targets, alpha)
            c_va = design[va_idx] @ w
            c_va_c = c_va[:, :rank] + 1j * c_va[:, rank:]
            dv = (mu[None, :] + c_va_c @ vh).reshape(len(va_idx), 2, n_freq)
            repl = np.stack([oof_curves[va_idx, 0, :] + dv[:, 0, :], oof_curves[va_idx, 2, :] + dv[:, 1, :]], axis=1)
            oof_preds[(alpha, "center")][va_idx] = repl
            oof_preds[(alpha, "full")][va_idx] = repl

    base_s = project_passivity_np(ref.assemble_sparams(oof_curves[:, 0], oof_curves[:, 1], oof_curves[:, 2]))
    base_metrics = compute_val_selection_metrics(s_true_oof, base_s, f_hz)
    base_s11_sse = float(
        np.sum(np.abs(s_true_oof[:, :, 0, 0] - base_s[:, :, 0, 0]) ** 2)
        + np.sum(np.abs(s_true_oof[:, :, 1, 1] - base_s[:, :, 1, 1]) ** 2)
    )

    best_cfg = None
    best_score = base_metrics["val_select_score"]
    audit: dict[str, dict] = {
        "base": {
            "r2": base_metrics["r2"],
            "mag_mae": base_metrics["mag_mae"],
            "s11_s22_sse": base_s11_sse,
            "val_select_score": base_metrics["val_select_score"],
        }
    }

    for alpha in alphas:
        for mode in ("center", "full"):
            repl = oof_preds[(alpha, mode)]
            if mode == "center":
                merged, n_bis = merge_reflections(oof_curves, repl[:, :, center_mask], center_mask, ref_taper_center[center_mask])
            else:
                merged, n_bis = merge_reflections(oof_curves, repl, full_mask, full_taper)
            cand_s = project_passivity_np(ref.assemble_sparams(merged[:, 0], merged[:, 1], merged[:, 2]))
            cm = compute_val_selection_metrics(s_true_oof, cand_s, f_hz)
            cand_sse = float(
                np.sum(np.abs(s_true_oof[:, :, 0, 0] - cand_s[:, :, 0, 0]) ** 2)
                + np.sum(np.abs(s_true_oof[:, :, 1, 1] - cand_s[:, :, 1, 1]) ** 2)
            )
            audit[f"a{int(alpha)}_{mode}"] = {
                "r2": cm["r2"],
                "mag_mae": cm["mag_mae"],
                "s11_s22_sse": cand_sse,
                "val_select_score": cm["val_select_score"],
                "n_bisect": n_bis,
            }
            if cand_sse < base_s11_sse and cm["val_select_score"] < best_score - 1e-4:
                best_score = cm["val_select_score"]
                best_cfg = (alpha, mode)

    enabled = best_cfg is not None
    if not enabled:
        return {
            "enabled": False,
            "mode": "none",
            "alpha": 0.0,
            "rank": int(rank),
            "audit": audit,
        }

    sel_alpha, sel_mode = best_cfg
    mu = res_full.mean(axis=0)
    rc = res_full - mu
    _, _, vh_full = np.linalg.svd(rc, full_matrices=False)
    vh = vh_full[:rank]
    ortho_err = float(np.max(np.abs(vh @ vh.conj().T - np.eye(rank, dtype=np.complex128))))
    assert ortho_err < 1e-11
    coeffs = rc @ vh.conj().T
    targets = np.concatenate([coeffs.real, coeffs.imag], axis=1)
    ridge_w = _ridge_fit(design, targets, sel_alpha)

    return {
        "enabled": True,
        "mode": sel_mode,
        "alpha": float(sel_alpha),
        "rank": int(rank),
        "feature_mean": torch.from_numpy(feat_mean.astype(np.float64)),
        "feature_scale": torch.from_numpy(feat_scale.astype(np.float64)),
        "mu_re": torch.from_numpy(mu.real.astype(np.float64)),
        "mu_im": torch.from_numpy(mu.imag.astype(np.float64)),
        "vh_re": torch.from_numpy(vh.real.astype(np.float64)),
        "vh_im": torch.from_numpy(vh.imag.astype(np.float64)),
        "ridge_w": torch.from_numpy(ridge_w.astype(np.float64)),
        "audit": audit,
    }


def apply_s11_oof_calibrator(
    x_mm: np.ndarray, curves: np.ndarray, f_hz: np.ndarray, cal: dict
) -> np.ndarray:
    """Apply Stage 2 passive S11/S22 OOF correction (S21 held strictly fixed)."""
    if not cal or not cal.get("enabled", False):
        return curves
    rank = int(cal["rank"])
    n_freq = len(f_hz)
    raw = _s11_features(x_mm, curves, f_hz)
    std_x = np.clip((raw - _as_np(cal["feature_mean"])) / _as_np(cal["feature_scale"]), -7.0, 7.0)
    design = _quadratic_design(std_x)
    c_pred = design @ _as_np(cal["ridge_w"])
    c_c = c_pred[:, :rank] + 1j * c_pred[:, rank:]
    mu = _as_np(cal["mu_re"]) + 1j * _as_np(cal["mu_im"])
    vh = _as_np(cal["vh_re"]) + 1j * _as_np(cal["vh_im"])
    dv = (mu[None, :] + c_c @ vh).reshape(len(x_mm), 2, n_freq)
    repl = np.stack([curves[:, 0, :] + dv[:, 0, :], curves[:, 2, :] + dv[:, 1, :]], axis=1)
    if cal["mode"] == "center":
        taper = window_taper(f_hz, REFLECTION_WINDOW_HZ, REFLECTION_TRANSITION_HZ)
        mask = taper > 0.0
        merged, _ = merge_reflections(curves, repl[:, :, mask], mask, taper[mask])
    else:
        mask = np.ones(n_freq, dtype=bool)
        taper = np.ones(n_freq, dtype=np.float64)
        merged, _ = merge_reflections(curves, repl, mask, taper)
    return merged


@dataclass(frozen=True)
class TailRegions:
    f0_idx: int
    tail: np.ndarray
    tail_taper: np.ndarray
    zero_windows: np.ndarray
    tail_probes: np.ndarray
    center_probes: np.ndarray

    @classmethod
    def from_frequency(
        cls,
        f_hz: np.ndarray,
        left_window: tuple[float, float] = (12.68e9, 12.715e9),
        right_window: tuple[float, float] = (12.745e9, 12.78e9),
        f0_hz: float = 12.73e9,
    ) -> "TailRegions":
        left = f_hz < left_window[0]
        right = f_hz > right_window[1]
        tail = left | right
        dist = np.maximum(left_window[0] - f_hz[tail], f_hz[tail] - right_window[1])
        tail_taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(dist / 3e6, 1.0))

        center_freqs = f0_hz + 1e6 * np.array([-4.0, -1.5, 0.0, 1.5, 4.0])
        center_probes = np.abs(f_hz[:, None] - center_freqs).argmin(axis=0)

        zero_windows = ((f_hz >= left_window[0]) & (f_hz <= left_window[1])) | (
            (f_hz >= right_window[0]) & (f_hz <= right_window[1])
        )
        probes: list[int] = []
        for idxs in (np.flatnonzero(left), np.flatnonzero(right)):
            probes.extend(idxs[np.linspace(0, len(idxs) - 1, 7).astype(int)].tolist())
        return cls(
            f0_idx=int(center_probes[2]),
            tail=tail,
            tail_taper=tail_taper,
            zero_windows=zero_windows,
            tail_probes=np.asarray(probes, dtype=int),
            center_probes=center_probes,
        )


def tail_features(x_mm: np.ndarray, cm_s21: np.ndarray, regions: TailRegions) -> np.ndarray:
    cm_db = db_np(np.abs(cm_s21))
    return np.column_stack((
        x_mm,
        cm_db[:, regions.center_probes],
        cm_db[:, regions.tail_probes],
    )).astype(np.float32)


def quadratic_design_tail(standardized: np.ndarray) -> np.ndarray:
    use = standardized[:, :22].astype(np.float64)
    i, j = np.triu_indices(use.shape[1])
    return np.column_stack((np.ones(len(use)), use, use[:, i] * use[:, j]))


def _basis_fit(response: np.ndarray, rank: int, device: torch.device | str) -> tuple[np.ndarray, np.ndarray]:
    center = response.mean(axis=0).astype(np.float32)
    y = torch.as_tensor(response - center, device=device, dtype=torch.float32)
    with torch.no_grad():
        _, _, vectors = torch.svd_lowrank(y, q=rank + 6, niter=3)
    return center, vectors[:, :rank].T.contiguous().cpu().numpy()


def _p95_loss(error: torch.Tensor) -> torch.Tensor:
    within_row = error.topk(max(1, int(error.shape[1] * 0.08)), dim=1).values.mean(dim=1)
    per_row = 0.5 * error.mean(dim=1) + 0.5 * within_row
    over_rows = per_row.topk(max(1, int(len(per_row) * 0.15))).values.mean()
    return 0.7 * per_row.mean() + 0.3 * over_rows


def fit_tail_calibrator(
    x_oof: np.ndarray,
    cm_s21_oof: np.ndarray,
    true_s21_oof: np.ndarray,
    regions: TailRegions,
    inner_folds: list[np.ndarray],
    device: torch.device | str,
    seed: int = 42,
) -> dict:
    """Fit OOF amplitude (48 PCA Ridge+MLP) and phase (16 PCA Ridge) with SEPARATE nested-CV gates."""
    torch.manual_seed(seed)
    raw = tail_features(x_oof, cm_s21_oof, regions)
    feat_mean = raw.mean(axis=0)
    feat_scale = np.maximum(raw.std(axis=0), 1e-5)
    std_x = np.clip((raw - feat_mean) / feat_scale, -7.0, 7.0)
    design = quadratic_design_tail(std_x)

    tail = regions.tail
    taper = regions.tail_taper
    cm_tail = cm_s21_oof[:, tail]
    true_tail = true_s21_oof[:, tail]
    true_tail_db = db_np(np.abs(true_tail))
    cm_tail_db = db_np(np.abs(cm_tail))
    amp_err_db = true_tail_db - cm_tail_db

    phase_err = np.angle(true_tail * cm_tail.conj())
    phase_err = np.where(true_tail_db >= PHASE_FLOOR_DB, phase_err, 0.0)

    oof_amp_ridge = np.zeros_like(amp_err_db)
    oof_amp_mlp = np.zeros_like(amp_err_db)
    oof_phase = {a: np.zeros_like(phase_err) for a in (30.0, 60.0, 120.0)}

    def _fit_one(tr_idx: np.ndarray, phase_alpha: float = 60.0):
        a_mean, a_basis = _basis_fit(amp_err_db[tr_idx], 48, device)
        a_coeff = _ridge_fit(design[tr_idx], (amp_err_db[tr_idx] - a_mean) @ a_basis.T, 30.0).astype(np.float32)
        base_fit = torch.as_tensor(a_mean + design[tr_idx] @ a_coeff @ a_basis, device=device, dtype=torch.float32)
        targ_amp = torch.as_tensor(amp_err_db[tr_idx], device=device, dtype=torch.float32)
        a_basis_t = torch.as_tensor(a_basis, device=device, dtype=torch.float32)
        taper_t = torch.as_tensor(taper, device=device, dtype=torch.float32)
        inp_t = torch.as_tensor(std_x[tr_idx], device=device, dtype=torch.float32)

        mlp = nn.Sequential(nn.Linear(std_x.shape[1], 96), nn.SiLU(), nn.Linear(96, len(a_basis))).to(device)
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
        mlp.train()
        for _ in range(45):
            for rows in torch.randperm(len(tr_idx), device=device).split(192):
                opt.zero_grad(set_to_none=True)
                extra = mlp(inp_t[rows])
                pred_res = (base_fit[rows] + extra @ a_basis_t).clamp(-AMP_CLAMP_DB, AMP_CLAMP_DB) * taper_t
                loss = _p95_loss((pred_res - targ_amp[rows]).abs())
                loss.backward()
                opt.step()
        mlp.eval()

        p_mean, p_basis = _basis_fit(phase_err[tr_idx], 16, device)
        p_coeff = _ridge_fit(design[tr_idx], (phase_err[tr_idx] - p_mean) @ p_basis.T, phase_alpha).astype(np.float32)
        return a_mean, a_basis, a_coeff, mlp, p_mean, p_basis, p_coeff

    all_idx = np.arange(len(x_oof))
    for va_idx in inner_folds:
        tr_idx = all_idx[~np.isin(all_idx, va_idx)]
        a_mean, a_basis, a_coeff, mlp, p_mean, p_basis, _ = _fit_one(tr_idx, phase_alpha=60.0)
        with torch.no_grad():
            va_inp = torch.as_tensor(std_x[va_idx], device=device, dtype=torch.float32)
            extra_va = mlp(va_inp).cpu().numpy()
        r_va = design[va_idx] @ a_coeff
        oof_amp_ridge[va_idx] = a_mean + r_va @ a_basis
        oof_amp_mlp[va_idx] = a_mean + (r_va + extra_va) @ a_basis
        for pa in oof_phase:
            pc = _ridge_fit(design[tr_idx], (phase_err[tr_idx] - p_mean) @ p_basis.T, pa).astype(np.float32)
            oof_phase[pa][va_idx] = p_mean + (design[va_idx] @ pc) @ p_basis

    def _p95_tail_db(corr_db: np.ndarray) -> float:
        pred_db = cm_tail_db + np.clip(corr_db, -AMP_CLAMP_DB, AMP_CLAMP_DB) * taper
        return float(np.percentile(np.percentile(np.abs(pred_db - true_tail_db), 95, axis=1), 95))

    def _p95_phase_deg(corr_rad: np.ndarray) -> float:
        pred_s = cm_tail * np.exp(1j * np.clip(corr_rad, -PHASE_CLAMP_RAD, PHASE_CLAMP_RAD) * taper)
        ang = np.abs(np.angle(pred_s * true_tail.conj(), deg=True))
        ang[true_tail_db < PHASE_FLOOR_DB] = np.nan
        return float(np.nanpercentile(ang, 95))

    amp_scores = {
        "cm": _p95_tail_db(np.zeros_like(amp_err_db)),
        "db_ridge": _p95_tail_db(oof_amp_ridge),
        "db_ridge_mlp": _p95_tail_db(oof_amp_mlp),
    }
    phase_scores = {"cm": _p95_phase_deg(np.zeros_like(phase_err))}
    for pa, arr in oof_phase.items():
        phase_scores[f"ridge_a{int(pa)}"] = _p95_phase_deg(arr)

    sel_amp = min(amp_scores, key=lambda k: amp_scores[k])
    if amp_scores[sel_amp] > amp_scores["cm"] - 0.01:
        sel_amp = "cm"

    best_phase_key = min(phase_scores, key=lambda k: phase_scores[k])
    if best_phase_key == "cm" or phase_scores[best_phase_key] > phase_scores["cm"] - 0.02:
        sel_phase = "cm"
        best_phase_alpha = 60.0
    else:
        sel_phase = "ridge"
        best_phase_alpha = float(best_phase_key.split("_a")[1])

    a_mean, a_basis, a_coeff, mlp, p_mean, p_basis, p_coeff = _fit_one(all_idx, phase_alpha=best_phase_alpha)
    return {
        "selected": {"amplitude": sel_amp, "phase": sel_phase, "phase_alpha": best_phase_alpha},
        "oof_inner_scores": {"amp_p95_db": amp_scores, "phase_p95_deg": phase_scores},
        "feature_mean": torch.from_numpy(feat_mean.astype(np.float32)),
        "feature_scale": torch.from_numpy(feat_scale.astype(np.float32)),
        "amp_mean": torch.from_numpy(a_mean.astype(np.float32)),
        "amp_basis": torch.from_numpy(a_basis.astype(np.float32)),
        "amp_coeff": torch.from_numpy(a_coeff.astype(np.float32)),
        "amp_mlp_state": {k: v.detach().cpu() for k, v in mlp.state_dict().items()},
        "phase_mean": torch.from_numpy(p_mean.astype(np.float32)),
        "phase_basis": torch.from_numpy(p_basis.astype(np.float32)),
        "phase_coeff": torch.from_numpy(p_coeff.astype(np.float32)),
        "n_features_in": int(std_x.shape[1]),
        "n_tail": int(tail.sum()),
    }


def build_amp_mlp_from_state(state: dict, n_in: int, device: torch.device | str) -> nn.Module:
    hidden, inputs = state["0.weight"].shape
    outputs = state["2.weight"].shape[0]
    assert inputs == n_in
    mlp = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))
    mlp.load_state_dict(state)
    return mlp.to(device).eval()


def apply_tail_calibrator(
    x_mm: np.ndarray,
    cm_s21: np.ndarray,
    regions: TailRegions,
    cal: dict,
    amp_mlp: nn.Module | None,
    device: torch.device | str,
) -> np.ndarray:
    """Apply Stage 3 OOF tail calibration strictly outside [12.68, 12.78] GHz on S21."""
    sel = cal["selected"]
    if sel["amplitude"] == "cm" and sel["phase"] == "cm":
        return cm_s21.astype(np.complex128, copy=True)

    out = cm_s21.astype(np.complex128, copy=True)
    raw = tail_features(x_mm, out, regions)
    std_x = np.clip((raw - _as_np(cal["feature_mean"])) / _as_np(cal["feature_scale"]), -7.0, 7.0)
    design = quadratic_design_tail(std_x)

    tail = regions.tail
    taper = regions.tail_taper
    base_s21 = out[:, tail]

    if sel["amplitude"] == "cm":
        new_mag = np.abs(base_s21)
    else:
        amp_basis = _as_np(cal["amp_basis"])
        amp_corr = _as_np(cal["amp_mean"]) + (design @ _as_np(cal["amp_coeff"])) @ amp_basis
        if sel["amplitude"] == "db_ridge_mlp" and amp_mlp is not None:
            with torch.no_grad():
                xt = torch.as_tensor(std_x, device=device, dtype=torch.float32)
                extra = amp_mlp(xt).cpu().numpy()
            amp_corr = amp_corr + extra @ amp_basis
        new_mag = np.abs(base_s21) * (10.0 ** (np.clip(amp_corr, -AMP_CLAMP_DB, AMP_CLAMP_DB) * taper / 20.0))

    if sel["phase"] == "cm":
        new_ang = np.angle(base_s21)
    else:
        ph_corr = _as_np(cal["phase_mean"]) + (design @ _as_np(cal["phase_coeff"])) @ _as_np(cal["phase_basis"])
        new_ang = np.angle(base_s21) + np.clip(ph_corr, -PHASE_CLAMP_RAD, PHASE_CLAMP_RAD) * taper

    out[:, tail] = new_mag * np.exp(1j * new_ang)
    return out
