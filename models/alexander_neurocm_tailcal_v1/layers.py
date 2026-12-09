"""Autonomous layers for Fast Neuro-CM (Schur + eigh) + Residual POD-TabM(k=32)."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn

F0_HZ = 12.73e9
BW_HZ = 41.0e6
FBW = BW_HZ / F0_HZ

PHASE_A = 0.0165
PHASE_B = 0.545
ETA_A = -0.00015
ETA_B = 0.0026

NOMINAL_NEAR = (
    1.05461, 0.668934, 0.594437, 0.507167, 0.422829, 0.671303,
    0.423016, 0.507249, 0.594529, 0.669319, 1.054203,
)
NOMINAL_CROSS = (
    (1, 10, 0.011188),
    (2, 9, -0.01492),
    (3, 8, -0.05221),
    (4, 7, 0.044755),
)
NOMINAL_PORT_COUPLING = 1.251899
NOMINAL_Q = 6000.0

POS_27 = (
    [(i, i) for i in range(12)]
    + [(i, i + 1) for i in range(11)]
    + [(i, j) for i, j, _ in NOMINAL_CROSS]
)


def make_nominal_m12() -> np.ndarray:
    """Build nominal 12x12 resonator coupling matrix M0_12."""
    m = np.zeros((12, 12), dtype=np.float32)
    for idx, val in enumerate(NOMINAL_NEAR):
        m[idx, idx + 1] = val
        m[idx + 1, idx] = val
    for i, j, val in NOMINAL_CROSS:
        m[i, j] = val
        m[j, i] = val
    return m


def compute_omega_np(f_hz: np.ndarray) -> np.ndarray:
    """Normalized bandpass frequency variable omega(f)."""
    return ((f_hz / F0_HZ) - (F0_HZ / f_hz)) / FBW


class FastNeuroCM(nn.Module):
    """Physics branch: predicts 27 coupling shifts + port loading and solves 12x12 via Schur+eigh."""

    def __init__(self, n_features: int = 17, hidden_dim: int = 384) -> None:
        super().__init__()
        self.register_buffer("r_idx", torch.tensor([p[0] for p in POS_27], dtype=torch.long))
        self.register_buffer("c_idx", torch.tensor([p[1] for p in POS_27], dtype=torch.long))
        self.register_buffer("m0_12", torch.from_numpy(make_nominal_m12()))
        self.disp_c = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        self.net = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 42),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        alpha0 = 1.0 / (NOMINAL_Q * FBW)
        self._alpha_bias = float(math.log(math.expm1(alpha0)))

    def forward(self, x: torch.Tensor, omega: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (s_re, s_im) of shape (B, 3, F) ordered as [S11, S21, S22]."""
        raw = self.net(x)
        bsz = x.shape[0]

        m12 = self.m0_12.unsqueeze(0).expand(bsz, 12, 12).clone()
        dm = raw[:, :27]
        m12[:, self.r_idx, self.c_idx] = m12[:, self.r_idx, self.c_idx] + dm
        m12[:, self.c_idx, self.r_idx] = m12[:, self.r_idx, self.c_idx]

        ms1 = NOMINAL_PORT_COUPLING + 0.3 * raw[:, 27]
        ml12 = NOMINAL_PORT_COUPLING + 0.3 * raw[:, 28]
        alpha = torch.nn.functional.softplus(raw[:, 29] * 0.5 + self._alpha_bias) + 1e-4

        w = omega
        w2 = w * w
        w3 = w2 * w
        w_eff = (1.0 + 0.1 * self.disp_c[0]) * w + 0.01 * self.disp_c[1] * w2 + 0.001 * self.disp_c[2] * w3

        eigvals, vecs = torch.linalg.eigh(m12)  # (B, 12), (B, 12, 12)
        v1 = ms1[:, None] * vecs[:, 0, :]
        v2 = ml12[:, None] * vecs[:, 11, :]

        dw = w_eff[None, :, None] - eigvals[:, None, :]  # (B, F, 12)
        a = alpha[:, None, None]
        denom = a * a + dw * dw
        d_re = a / denom
        d_im = -dw / denom

        w11 = (v1 * v1)[:, None, :]
        w22 = (v2 * v2)[:, None, :]
        w12 = (v1 * v2)[:, None, :]
        y11_re = (w11 * d_re).sum(-1)
        y11_im = (w11 * d_im).sum(-1)
        y22_re = (w22 * d_re).sum(-1)
        y22_im = (w22 * d_im).sum(-1)
        y12_re = (w12 * d_re).sum(-1)
        y12_im = (w12 * d_im).sum(-1)

        ar, ai = 1.0 + y11_re, y11_im
        cr, ci = 1.0 + y22_re, y22_im
        det_re = (ar * cr - ai * ci) - (y12_re * y12_re - y12_im * y12_im)
        det_im = (ar * ci + ai * cr) - 2.0 * y12_re * y12_im
        det_sq = det_re * det_re + det_im * det_im + 1e-18

        b11_re = (cr * det_re + ci * det_im) / det_sq
        b11_im = (ci * det_re - cr * det_im) / det_sq
        b22_re = (ar * det_re + ai * det_im) / det_sq
        b22_im = (ai * det_re - ar * det_im) / det_sq
        b12_re = (-y12_re * det_re - y12_im * det_im) / det_sq
        b12_im = (-y12_im * det_re + y12_re * det_im) / det_sq

        s11_re, s11_im = 1.0 - 2.0 * b11_re, -2.0 * b11_im
        s22_re, s22_im = 1.0 - 2.0 * b22_re, -2.0 * b22_im
        s21_re, s21_im = 2.0 * b12_re, 2.0 * b12_im

        p = raw[:, 30:]
        wb = w[None, :]
        wb2 = wb * wb
        phi1 = (PHASE_A + 0.02 * p[:, 0])[:, None] * wb + (PHASE_B + 0.2 * p[:, 1])[:, None] + (0.002 * p[:, 2])[:, None] * wb2
        phi2 = (PHASE_A + 0.02 * p[:, 3])[:, None] * wb + (PHASE_B + 0.2 * p[:, 4])[:, None] + (0.002 * p[:, 5])[:, None] * wb2
        eta1 = (ETA_A + 0.002 * p[:, 6])[:, None] * wb + (ETA_B + 0.02 * p[:, 7])[:, None] + (0.0002 * p[:, 8])[:, None] * wb2
        eta2 = (ETA_A + 0.002 * p[:, 9])[:, None] * wb + (ETA_B + 0.02 * p[:, 10])[:, None] + (0.0002 * p[:, 11])[:, None] * wb2

        def _cmul_exp(xr: torch.Tensor, xi: torch.Tensor, att: torch.Tensor, ang: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            kr = att * torch.cos(ang)
            ki = att * torch.sin(ang)
            return xr * kr - xi * ki, xr * ki + xi * kr

        r11, i11 = _cmul_exp(s11_re, s11_im, torch.exp(-2.0 * eta1), -2.0 * phi1)
        r21, i21 = _cmul_exp(s21_re, s21_im, torch.exp(-(eta1 + eta2)), -(phi1 + phi2))
        r22, i22 = _cmul_exp(s22_re, s22_im, torch.exp(-2.0 * eta2), -2.0 * phi2)
        return torch.stack([r11, r21, r22], dim=1), torch.stack([i11, i21, i22], dim=1)


class PeriodicEmbeddings(nn.Module):
    """Per-feature periodic linear-activation embeddings concatenated with raw scalar inputs."""

    def __init__(self, n_features: int = 17, d_emb: int = 16, sigma: float = 0.05) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_emb = d_emb
        self.n_bins = d_emb // 2
        self.freqs = nn.Parameter(torch.randn(n_features, self.n_bins) * sigma)
        self.linear_w = nn.Parameter(torch.empty(n_features, d_emb, d_emb))
        self.linear_b = nn.Parameter(torch.zeros(n_features, d_emb))
        nn.init.normal_(self.linear_w, mean=0.0, std=1.0 / math.sqrt(d_emb))
        self.act = nn.SiLU()

    @property
    def out_dim(self) -> int:
        return self.n_features * (self.d_emb + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sincos = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        emb = torch.einsum("bfi,fio->bfo", sincos, self.linear_w) + self.linear_b.unsqueeze(0)
        emb = self.act(emb)
        feat = torch.cat([x.unsqueeze(-1), emb], dim=-1)
        return feat.reshape(x.shape[0], self.out_dim)


class ResBlock(nn.Module):
    """Pre-norm residual MLP block without dropout."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class ResidualPODTabM(nn.Module):
    """TabM-mini (k=32 heads) predicting 2*r_res SVD modes of the 3D EM residual."""

    def __init__(
        self,
        n_features: int = 17,
        d_emb: int = 16,
        hidden_dim: int = 512,
        n_blocks: int = 4,
        k: int = 32,
        out_dim: int = 240,
        sigma: float = 0.05,
        c_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.k = k
        self.emb = PeriodicEmbeddings(n_features=n_features, d_emb=d_emb, sigma=sigma)
        emb_dim = self.emb.out_dim

        self.r_in = nn.Parameter(torch.empty(k, emb_dim))
        nn.init.normal_(self.r_in, mean=1.0, std=0.25)

        self.in_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()

        self.head_w = nn.Parameter(torch.empty(k, hidden_dim, out_dim))
        self.head_b = nn.Parameter(torch.zeros(k, out_dim))
        nn.init.normal_(self.head_w, mean=0.0, std=1.0 / math.sqrt(hidden_dim))

        scale = (
            torch.ones(out_dim, dtype=torch.float32)
            if c_scale is None
            else c_scale.detach().clone().to(dtype=torch.float32)
        )
        self.register_buffer("c_scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        h = e.unsqueeze(1) * self.r_in.unsqueeze(0)
        h = self.in_proj(h)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        raw = torch.einsum("bkh,kho->bko", h, self.head_w) + self.head_b.unsqueeze(0)
        return raw * self.c_scale


def decode_coeffs_to_s3(
    c_pred: torch.Tensor,
    mu_re: torch.Tensor,
    mu_im: torch.Tensor,
    v_re: torch.Tensor,
    v_im: torch.Tensor,
    n_freq: int = 2001,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode real SVD coefficient vector [Re(C), Im(C)] of shape (..., 2*r_c) to (s_re, s_im)."""
    r_c = v_re.shape[0]
    c_re = c_pred[..., :r_c]
    c_im = c_pred[..., r_c:]
    y_re = torch.matmul(c_re, v_re) - torch.matmul(c_im, v_im) + mu_re
    y_im = torch.matmul(c_re, v_im) + torch.matmul(c_im, v_re) + mu_im
    lead_shape = c_pred.shape[:-1]
    return y_re.reshape(*lead_shape, 3, n_freq), y_im.reshape(*lead_shape, 3, n_freq)


def safe_abs(re: torch.Tensor, im: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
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
    s11_2 = s11_re * s11_re + s11_im * s11_im
    s21_2 = s21_re * s21_re + s21_im * s21_im
    s22_2 = s22_re * s22_re + s22_im * s22_im
    frob2 = s11_2 + 2.0 * s21_2 + s22_2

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


def compute_hybrid_loss(
    pred_re: torch.Tensor,
    pred_im: torch.Tensor,
    targ_re: torch.Tensor,
    targ_im: torch.Tensor,
    *,
    w_mag: float = 0.05,
    w_diff: float = 0.02,
    w_pel: float = 0.2,
) -> torch.Tensor:
    """Composite physics-regularized loss: MSE(Re,Im) + Safe_L1(|S|) + Sobolev MSE(df) + PEL."""
    diff_re = pred_re - targ_re
    diff_im = pred_im - targ_im
    mse_ri = (diff_re * diff_re + diff_im * diff_im).mean()

    pred_mag = safe_abs(pred_re, pred_im)
    targ_mag = safe_abs(targ_re, targ_im)
    mag_l1 = torch.abs(pred_mag - targ_mag).mean()

    df_pred_re = pred_re[..., 1:] - pred_re[..., :-1]
    df_pred_im = pred_im[..., 1:] - pred_im[..., :-1]
    df_targ_re = targ_re[..., 1:] - targ_re[..., :-1]
    df_targ_im = targ_im[..., 1:] - targ_im[..., :-1]
    diff_mse = ((df_pred_re - df_targ_re) ** 2 + (df_pred_im - df_targ_im) ** 2).mean()

    total = mse_ri + w_mag * mag_l1 + w_diff * diff_mse
    if w_pel > 0.0:
        smax = sigma_max_2x2(
            pred_re[..., 0, :],
            pred_im[..., 0, :],
            pred_re[..., 1, :],
            pred_im[..., 1, :],
            pred_re[..., 2, :],
            pred_im[..., 2, :],
        )
        pel = (torch.relu(smax - 1.0) ** 2).mean()
        total = total + w_pel * pel
    return total


def project_passivity_np(s: np.ndarray) -> np.ndarray:
    """Enforce sigma_max(S) <= 1.0 by scaling non-passive (B, F) 2x2 matrices (preserves S12==S21)."""
    s11 = s[..., 0, 0]
    s21 = s[..., 1, 0]
    s22 = s[..., 1, 1]
    frob2 = np.abs(s11) ** 2 + 2.0 * np.abs(s21) ** 2 + np.abs(s22) ** 2
    det = s11 * s22 - s21 * s21
    disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
    smax = np.sqrt(0.5 * (frob2 + np.sqrt(disc)))
    mask = smax > 1.0
    if np.any(mask):
        out = s.copy()
        out[mask] = out[mask] / smax[mask, None, None]
        return out
    return s


class ModelEMA:
    """Exponential moving average of trainable parameters with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.decay = decay
        self.step = 0
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].mul_(d).add_(param.detach(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name])

    @contextmanager
    def applied_to(self, model: nn.Module) -> Iterator[None]:
        backup = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if name in self.shadow
        }
        self.copy_to(model)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
