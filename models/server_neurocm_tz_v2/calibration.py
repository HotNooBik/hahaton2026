"""Standalone OOF S21 stopband tail calibrator (never modifies [12.68, 12.78] GHz)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

DB_FLOOR = 1e-7
PHASE_FLOOR_DB = -100.0
AMP_CLAMP_DB = 1.5
PHASE_CLAMP_RAD = float(np.deg2rad(5.0))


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


def db_np(mag: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(mag, DB_FLOOR))


def tail_features(x_mm: np.ndarray, cm_s21: np.ndarray, regions: TailRegions) -> np.ndarray:
    """Build 36 physics-informed features: 17 raw dims + 5 center dB probes + 14 tail dB probes."""
    cm_db = db_np(np.abs(cm_s21))
    return np.column_stack((
        x_mm,
        cm_db[:, regions.center_probes],
        cm_db[:, regions.tail_probes],
    )).astype(np.float32)


def quadratic_design(standardized: np.ndarray) -> np.ndarray:
    """Quadratic polynomial basis over first 22 features (17 geometry + 5 center dB probes)."""
    use = standardized[:, :22].astype(np.float64)
    i, j = np.triu_indices(use.shape[1])
    return np.column_stack((np.ones(len(use)), use, use[:, i] * use[:, j]))


def _ridge_fit(design: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    gram = design.T @ design
    penalty = np.eye(len(gram)) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ target).astype(np.float32)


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
    device: torch.device | str,
    seed: int = 42,
) -> dict:
    """Fit OOF amplitude (PCA Ridge+MLP) and phase (PCA Ridge) heads with inner 3-fold selection."""
    torch.manual_seed(seed)
    raw = tail_features(x_oof, cm_s21_oof, regions)
    feat_mean = raw.mean(axis=0)
    feat_scale = np.maximum(raw.std(axis=0), 1e-5)
    std_x = np.clip((raw - feat_mean) / feat_scale, -7.0, 7.0)
    design = quadratic_design(std_x)

    tail = regions.tail
    taper = regions.tail_taper
    cm_tail = cm_s21_oof[:, tail]
    true_tail = true_s21_oof[:, tail]
    true_tail_db = db_np(np.abs(true_tail))
    cm_tail_db = db_np(np.abs(cm_tail))
    amp_err_db = true_tail_db - cm_tail_db

    phase_err = np.angle(true_tail * cm_tail.conj())
    phase_err = np.where(true_tail_db >= PHASE_FLOOR_DB, phase_err, 0.0)

    # Inner 3-fold CV to choose between cm / db_ridge / db_ridge_mlp cleanly
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_oof))
    folds = np.array_split(perm, 3)

    oof_amp_ridge = np.zeros_like(amp_err_db)
    oof_amp_mlp = np.zeros_like(amp_err_db)
    oof_phase_ridge = np.zeros_like(phase_err)

    def _fit_one(tr_idx: np.ndarray):
        a_mean, a_basis = _basis_fit(amp_err_db[tr_idx], 48, device)
        a_coeff = _ridge_fit(design[tr_idx], (amp_err_db[tr_idx] - a_mean) @ a_basis.T, 30.0)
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

        p_mean, p_basis = _basis_fit(phase_err[tr_idx], 10, device)
        p_coeff = _ridge_fit(design[tr_idx], (phase_err[tr_idx] - p_mean) @ p_basis.T, 60.0)
        return a_mean, a_basis, a_coeff, mlp, p_mean, p_basis, p_coeff

    all_idx = np.arange(len(x_oof))
    for va_idx in folds:
        tr_idx = all_idx[~np.isin(all_idx, va_idx)]
        a_mean, a_basis, a_coeff, mlp, p_mean, p_basis, p_coeff = _fit_one(tr_idx)
        with torch.no_grad():
            va_inp = torch.as_tensor(std_x[va_idx], device=device, dtype=torch.float32)
            extra_va = mlp(va_inp).cpu().numpy()
        r_va = design[va_idx] @ a_coeff
        oof_amp_ridge[va_idx] = a_mean + r_va @ a_basis
        oof_amp_mlp[va_idx] = a_mean + (r_va + extra_va) @ a_basis
        oof_phase_ridge[va_idx] = p_mean + (design[va_idx] @ p_coeff) @ p_basis

    def _p95_tail_db(corr_db: np.ndarray) -> float:
        pred_db = cm_tail_db + np.clip(corr_db, -AMP_CLAMP_DB, AMP_CLAMP_DB) * taper
        return float(np.percentile(np.percentile(np.abs(pred_db - true_tail_db), 95, axis=1), 95))

    def _p95_phase_deg(corr_rad: np.ndarray) -> float:
        pred_s = cm_tail * np.exp(1j * np.clip(corr_rad, -PHASE_CLAMP_RAD, PHASE_CLAMP_RAD) * taper)
        ang = np.abs(np.angle(pred_s * true_tail.conj(), deg=True))
        ang[true_tail_db < PHASE_FLOOR_DB] = np.nan
        return float(np.percentile(np.nanpercentile(ang, 95, axis=1), 95))

    amp_scores = {
        "cm": _p95_tail_db(np.zeros_like(amp_err_db)),
        "db_ridge": _p95_tail_db(oof_amp_ridge),
        "db_ridge_mlp": _p95_tail_db(oof_amp_mlp),
    }
    phase_scores = {
        "cm": _p95_phase_deg(np.zeros_like(phase_err)),
        "ridge": _p95_phase_deg(oof_phase_ridge),
    }
    sel_amp = min(amp_scores, key=lambda k: amp_scores[k])
    sel_phase = min(phase_scores, key=lambda k: phase_scores[k])

    # Final refit on all 4000 OOF samples
    a_mean, a_basis, a_coeff, mlp, p_mean, p_basis, p_coeff = _fit_one(all_idx)
    return {
        "selected": {"amplitude": sel_amp, "phase": sel_phase},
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


def _as_np(val) -> np.ndarray:
    return val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)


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
    """Apply OOF tail calibration strictly outside [12.68, 12.78] GHz on S21."""
    sel = cal["selected"]
    if sel["amplitude"] == "cm" and sel["phase"] == "cm":
        return cm_s21

    out = cm_s21.astype(np.complex128, copy=True)
    raw = tail_features(x_mm, out, regions)
    std_x = np.clip((raw - _as_np(cal["feature_mean"])) / _as_np(cal["feature_scale"]), -7.0, 7.0)
    design = quadratic_design(std_x)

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
