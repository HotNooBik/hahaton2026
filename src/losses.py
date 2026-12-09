"""Loss functions, SVD basis decoding, and passivity checks in pure FP32."""

from __future__ import annotations

import numpy as np
import torch


def decode_coeffs_to_s3(
    c_pred: torch.Tensor,
    mu_re: torch.Tensor,
    mu_im: torch.Tensor,
    v_re: torch.Tensor,
    v_im: torch.Tensor,
    n_freq: int = 2001,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode real SVD coefficient vector [Re(C), Im(C)] of shape (..., 2*r_c) to (s_re, s_im).

    Returns tensors of shape (..., 3, n_freq) ordered as [S11, S21, S22].
    """
    r_c = v_re.shape[0]
    c_re = c_pred[..., :r_c]
    c_im = c_pred[..., r_c:]

    # Y = mu + (c_re + j*c_im) @ (v_re + j*v_im)
    y_re = torch.matmul(c_re, v_re) - torch.matmul(c_im, v_im) + mu_re
    y_im = torch.matmul(c_re, v_im) + torch.matmul(c_im, v_re) + mu_im

    lead_shape = c_pred.shape[:-1]
    s_re = y_re.reshape(*lead_shape, 3, n_freq)
    s_im = y_im.reshape(*lead_shape, 3, n_freq)
    return s_re, s_im


def safe_abs(re: torch.Tensor, im: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute sqrt(re^2 + im^2 + eps) with safe non-NaN gradients near zero."""
    return torch.sqrt(re * re + im * im + eps)


def sigma_max_2x2(
    s11_re: torch.Tensor,
    s11_im: torch.Tensor,
    s21_re: torch.Tensor,
    s21_im: torch.Tensor,
    s22_re: torch.Tensor,
    s22_im: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Closed-form largest singular value of reciprocal 2x2 S-matrix (S12 = S21)."""
    s11_2 = s11_re * s11_re + s11_im * s11_im
    s21_2 = s21_re * s21_re + s21_im * s21_im
    s22_2 = s22_re * s22_re + s22_im * s22_im

    frob2 = s11_2 + 2.0 * s21_2 + s22_2

    # det(S) = S11 * S22 - S21^2
    prod_re = s11_re * s22_re - s11_im * s22_im
    prod_im = s11_re * s22_im + s11_im * s22_re
    sq21_re = s21_re * s21_re - s21_im * s21_im
    sq21_im = 2.0 * s21_re * s21_im

    det_re = prod_re - sq21_re
    det_im = prod_im - sq21_im
    det_abs2 = det_re * det_re + det_im * det_im

    disc = torch.clamp(frob2 * frob2 - 4.0 * det_abs2, min=0.0)
    sqrt_disc = torch.sqrt(disc + eps)
    return torch.sqrt(0.5 * (frob2 + sqrt_disc) + eps)


def compute_loss(
    pred_re: torch.Tensor,
    pred_im: torch.Tensor,
    target_re: torch.Tensor,
    target_im: torch.Tensor,
    mode: str = "composite",
    w_mag: float = 0.1,
    w_diff: float = 0.05,
    w_pel: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute MSE(Re, Im) or composite loss with Safe_L1(|S|), diff_f MSE, and passivity PEL."""
    diff_re = pred_re - target_re
    diff_im = pred_im - target_im
    mse_ri = (diff_re * diff_re + diff_im * diff_im).mean()

    if mode == "mse":
        return mse_ri, {
            "total": float(mse_ri.detach()),
            "mse_ri": float(mse_ri.detach()),
            "mag_l1": 0.0,
            "diff_mse": 0.0,
            "pel": 0.0,
        }

    if mode != "composite":
        raise ValueError(f"Unknown loss mode: {mode}")

    pred_mag = safe_abs(pred_re, pred_im)
    target_mag = safe_abs(target_re, target_im)
    mag_l1 = torch.abs(pred_mag - target_mag).mean()

    df_pred_re = pred_re[..., 1:] - pred_re[..., :-1]
    df_pred_im = pred_im[..., 1:] - pred_im[..., :-1]
    df_targ_re = target_re[..., 1:] - target_re[..., :-1]
    df_targ_im = target_im[..., 1:] - target_im[..., :-1]
    diff_mse = ((df_pred_re - df_targ_re) ** 2 + (df_pred_im - df_targ_im) ** 2).mean()

    smax = sigma_max_2x2(
        pred_re[..., 0, :],
        pred_im[..., 0, :],
        pred_re[..., 1, :],
        pred_im[..., 1, :],
        pred_re[..., 2, :],
        pred_im[..., 2, :],
    )
    pel = (torch.relu(smax - 1.0) ** 2).mean()

    total = mse_ri + w_mag * mag_l1 + w_diff * diff_mse + w_pel * pel
    return total, {
        "total": float(total.detach()),
        "mse_ri": float(mse_ri.detach()),
        "mag_l1": float(mag_l1.detach()),
        "diff_mse": float(diff_mse.detach()),
        "pel": float(pel.detach()),
    }


def max_sigma_max_np(s: np.ndarray) -> float:
    """Compute maximum singular value across all samples and frequencies in NumPy."""
    s11 = s[..., 0, 0]
    s21 = s[..., 1, 0]
    s22 = s[..., 1, 1]
    frob2 = np.abs(s11) ** 2 + 2.0 * np.abs(s21) ** 2 + np.abs(s22) ** 2
    det = s11 * s22 - s21 * s21
    disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
    smax = np.sqrt(0.5 * (frob2 + np.sqrt(disc)))
    return float(np.max(smax))
