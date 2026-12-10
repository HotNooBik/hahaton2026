"""Purified & regularized Dispersive Uneven-Q Neuro-CM v3 and gradient-balanced TZ loss."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.inference import extract_transmission_zeros, to_db_clipped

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
POS_HOP2 = [(i, i + 2) for i in range(10)]
assert len(POS_27) == 27
assert len(POS_HOP2) == 10
assert len(set(POS_27) & set(POS_HOP2)) == 0


def make_nominal_m12() -> np.ndarray:
    """Build nominal 12x12 resonator coupling matrix M0_12."""
    m = np.zeros((12, 12), dtype=np.float64)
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


class ResBlock(nn.Module):
    """Pre-norm residual MLP block with light dropout."""

    def __init__(self, dim: int, dropout: float = 0.04) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm(x)))
        h = self.drop(h)
        return x + self.fc2(h)


class DispersiveNeuroCMv3(nn.Module):
    """Purified 88-output dispersive M(w)=M0+w*M1 + hop-2 + sym6_Q + regularized ResNet."""

    N_OUT = 88

    def __init__(
        self,
        n_features: int = 17,
        hidden_dim: int = 288,
        n_blocks: int = 4,
        dropout: float = 0.04,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout

        self.register_buffer("r27", torch.tensor([p[0] for p in POS_27], dtype=torch.long))
        self.register_buffer("c27", torch.tensor([p[1] for p in POS_27], dtype=torch.long))
        self.register_buffer("r10", torch.tensor([p[0] for p in POS_HOP2], dtype=torch.long))
        self.register_buffer("c10", torch.tensor([p[1] for p in POS_HOP2], dtype=torch.long))
        self.register_buffer("m0_12", torch.from_numpy(make_nominal_m12()))
        self.disp_c = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        self.in_proj = nn.Linear(n_features, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, self.N_OUT)
        self.linear_skip = nn.Linear(n_features, self.N_OUT)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)

        alpha0 = 1.0 / (NOMINAL_Q * FBW)
        self._alpha_bias = float(math.log(math.expm1(alpha0)))

    def param_groups(self, wd_mlp: float = 3e-3, wd_linear: float = 1e-4) -> list[dict]:
        """Decouple stronger weight decay for MLP matrices from linear_skip and biases."""
        mlp_decay, other = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("linear_skip.") or param.ndim < 2:
                other.append(param)
            else:
                mlp_decay.append(param)
        return [
            {"params": mlp_decay, "weight_decay": wd_mlp},
            {"params": other, "weight_decay": wd_linear},
        ]

    def forward(
        self,
        x: torch.Tensor,
        omega: torch.Tensor,
        *,
        return_complex128: bool = False,
        return_reg: bool = False,
    ):
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        raw = self.linear_skip(x) + self.out_proj(h)
        raw64 = raw.to(torch.float64)
        bsz = x.shape[0]
        device = x.device

        dm0_canon = raw64[:, 0:27]
        dm0_hop2 = 0.05 * torch.tanh(raw64[:, 27:37])
        m1_act = 0.03 * torch.tanh(raw64[:, 37:64])
        raw_alpha0 = raw64[:, 64]
        da6 = 0.55 * torch.tanh(raw64[:, 65:71])
        raw_p = raw64[:, 71:73]
        raw_disp = raw64[:, 73:76]
        p_load = raw64[:, 76:88]

        m0 = self.m0_12.unsqueeze(0).expand(bsz, 12, 12).clone()
        m0[:, self.r27, self.c27] = m0[:, self.r27, self.c27] + dm0_canon
        m0[:, self.c27, self.r27] = m0[:, self.r27, self.c27]
        m0[:, self.r10, self.c10] = m0[:, self.r10, self.c10] + dm0_hop2
        m0[:, self.c10, self.r10] = m0[:, self.r10, self.c10]

        m1 = torch.zeros((bsz, 12, 12), dtype=torch.float64, device=device)
        m1[:, self.r27, self.c27] = m1_act
        m1[:, self.c27, self.r27] = m1_act

        alpha_base = F.softplus(0.5 * raw_alpha0 + self._alpha_bias) + 1e-4
        da12 = torch.cat([da6, da6.flip(1)], dim=1)
        alpha_12 = alpha_base[:, None] * torch.exp(da12)

        vs = torch.zeros((bsz, 12), dtype=torch.float64, device=device)
        vl = torch.zeros((bsz, 12), dtype=torch.float64, device=device)
        vs[:, 0] = NOMINAL_PORT_COUPLING + 0.3 * raw_p[:, 0]
        vl[:, 11] = NOMINAL_PORT_COUPLING + 0.3 * raw_p[:, 1]

        w = omega.to(torch.float64)
        w2 = w * w
        w3 = w2 * w
        dc = self.disp_c[None, :].to(torch.float64) + 0.05 * torch.tanh(raw_disp)
        w_eff = (
            (1.0 + 0.1 * dc[:, 0:1]) * w[None, :]
            + 0.01 * dc[:, 1:2] * w2[None, :]
            + 0.001 * dc[:, 2:3] * w3[None, :]
        )

        # Generalized complex-orthogonal diagonalization of Z(w) = diag(alpha) + j*(w*(I-M1) - M0)
        eye12 = torch.eye(12, device=device, dtype=torch.float64)
        L = torch.linalg.cholesky(eye12 - m1)
        Lc = L.to(torch.complex128)
        c_mat = torch.complex(m0, alpha_12.diag_embed())
        tmp = torch.linalg.solve_triangular(Lc, c_mat, upper=False)
        C = torch.linalg.solve_triangular(Lc, tmp.transpose(-1, -2), upper=False).transpose(-1, -2)
        C = 0.5 * (C + C.transpose(-1, -2))

        eigvals, V = torch.linalg.eig(C.cpu() if C.is_cuda else C)
        if C.is_cuda:
            eigvals = eigvals.to(device)
            V = V.to(device)
        norm2 = (V * V).sum(dim=-2, keepdim=True)
        U = V / torch.sqrt(norm2)

        Linv_vs = torch.linalg.solve_triangular(L, vs.unsqueeze(-1), upper=False).squeeze(-1)
        Linv_vl = torch.linalg.solve_triangular(L, vl.unsqueeze(-1), upper=False).squeeze(-1)
        w1 = torch.einsum("bki,bk->bi", U, Linv_vs.to(torch.complex128))
        w2_vec = torch.einsum("bki,bk->bi", U, Linv_vl.to(torch.complex128))

        inv_d = -1j / (w_eff[:, :, None] - eigvals[:, None, :])
        y11 = ((w1 * w1)[:, None, :] * inv_d).sum(-1)
        y22 = ((w2_vec * w2_vec)[:, None, :] * inv_d).sum(-1)
        y12 = ((w1 * w2_vec)[:, None, :] * inv_d).sum(-1)

        ar = 1.0 + y11
        cr = 1.0 + y22
        det = ar * cr - y12 * y12
        b11 = cr / det
        b22 = ar / det
        b12 = -y12 / det

        s11 = 1.0 - 2.0 * b11
        s22 = 1.0 - 2.0 * b22
        s21 = 2.0 * b12

        wb = w[None, :]
        wb2 = wb * wb
        phi1 = (PHASE_A + 0.02 * p_load[:, 0])[:, None] * wb + (PHASE_B + 0.2 * p_load[:, 1])[:, None] + (0.002 * p_load[:, 2])[:, None] * wb2
        phi2 = (PHASE_A + 0.02 * p_load[:, 3])[:, None] * wb + (PHASE_B + 0.2 * p_load[:, 4])[:, None] + (0.002 * p_load[:, 5])[:, None] * wb2
        eta1 = (ETA_A + 0.002 * p_load[:, 6])[:, None] * wb + (ETA_B + 0.02 * p_load[:, 7])[:, None] + (0.0002 * p_load[:, 8])[:, None] * wb2
        eta2 = (ETA_A + 0.002 * p_load[:, 9])[:, None] * wb + (ETA_B + 0.02 * p_load[:, 10])[:, None] + (0.0002 * p_load[:, 11])[:, None] * wb2

        s11 = s11 * torch.exp(torch.complex(-2.0 * eta1, -2.0 * phi1))
        s21 = s21 * torch.exp(torch.complex(-(eta1 + eta2), -(phi1 + phi2)))
        s22 = s22 * torch.exp(torch.complex(-2.0 * eta2, -2.0 * phi2))
        s_c = torch.stack([s11, s21, s22], dim=1)

        out = s_c if return_complex128 else (s_c.real.to(torch.float32), s_c.imag.to(torch.float32))
        if not return_reg:
            return out
        reg = {"dm0_hop2": dm0_hop2, "m1_act": m1_act, "da6": da6}
        return out, reg


def safe_abs(re: torch.Tensor, im: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(re * re + im * im + eps)


def build_tz_focus_mask_np(
    f_hz: np.ndarray,
    s21_complex: np.ndarray,
    prominence: float = 1.5,
    half_width_hz: float = 1.0e6,
) -> np.ndarray:
    """Precompute per-sample +/-1 MHz binary focus mask around true transmission zeros."""
    s21_db = to_db_clipped(s21_complex)
    mask = np.zeros_like(s21_db, dtype=np.float32)
    for i, row_db in enumerate(s21_db):
        tz = extract_transmission_zeros(f_hz, row_db, prominence=prominence)
        for side in ("left", "right"):
            for rec in tz[side]:
                f_tz = f_hz[rec["index"]]
                mask[i, np.abs(f_hz - f_tz) <= half_width_hz] = 1.0
    return mask


class PriorityFreqMasks:
    """Precomputed GPU/CPU frequency-zone tensors and channel weights."""

    def __init__(self, f_hz: np.ndarray, device: torch.device | str) -> None:
        m_tz_np = ((f_hz >= 12.675e9) & (f_hz <= 12.715e9)) | ((f_hz >= 12.745e9) & (f_hz <= 12.785e9))
        m_pb_np = (f_hz >= 12.712e9) & (f_hz <= 12.748e9)
        m_sb_np = ~(m_tz_np | m_pb_np)

        m_tz = torch.from_numpy(m_tz_np.astype(np.float32)).to(device)
        m_pb = torch.from_numpy(m_pb_np.astype(np.float32)).to(device)
        m_sb = torch.from_numpy(m_sb_np.astype(np.float32)).to(device)

        w_ri = 1.0 + 0.8 * m_pb + 0.5 * m_tz
        self.w_ri = w_ri / w_ri.mean()
        self.ch_w = torch.tensor([1.25, 1.0, 1.25], dtype=torch.float32, device=device).view(1, 3, 1)
        self.m_tz = m_tz
        self.m_pb = m_pb
        self.m_sb = m_sb
        self.pb_idx = torch.from_numpy(np.flatnonzero(m_pb_np).astype(np.int64)).to(device)


def compute_priority_loss_v3(
    pred_re: torch.Tensor,
    pred_im: torch.Tensor,
    targ_re: torch.Tensor,
    targ_im: torch.Tensor,
    masks: PriorityFreqMasks,
    tz_focus_mask: torch.Tensor | None = None,
    reg: dict[str, torch.Tensor] | None = None,
    *,
    db_ramp: float = 1.0,
    gd_ramp: float = 1.0,
    w_mag: float = 0.05,
    w_diff: float = 0.02,
    w_s21_db: float = 2.0e-5,
    w_s11_pb_db: float = 1.5e-4,
    w_gd: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Gradient-norm balanced priority loss: channel/zone MSE + MagL1 + TZ-focused dB + PB GD + Reg."""
    diff_re = pred_re - targ_re
    diff_im = pred_im - targ_im
    sq_ri = diff_re * diff_re + diff_im * diff_im
    l_ri = (sq_ri * masks.w_ri[None, None, :] * masks.ch_w).mean()

    pred_mag = safe_abs(pred_re, pred_im)
    targ_mag = safe_abs(targ_re, targ_im)
    l_mag = torch.abs(pred_mag - targ_mag).mean()

    df_pred_re = pred_re[..., 1:] - pred_re[..., :-1]
    df_pred_im = pred_im[..., 1:] - pred_im[..., :-1]
    df_targ_re = targ_re[..., 1:] - targ_re[..., :-1]
    df_targ_im = targ_im[..., 1:] - targ_im[..., :-1]
    l_diff = ((df_pred_re - df_targ_re) ** 2 + (df_pred_im - df_targ_im) ** 2).mean()

    total = l_ri + w_mag * l_mag + w_diff * l_diff
    parts = {"ri": float(l_ri.detach()), "mag": float(l_mag.detach())}

    if db_ramp > 0.0:
        eps_s21 = 3e-4
        p21_db = 20.0 * torch.log10(safe_abs(pred_re[:, 1, :], pred_im[:, 1, :], eps=eps_s21 * eps_s21))
        t21_db = 20.0 * torch.log10(safe_abs(targ_re[:, 1, :], targ_im[:, 1, :], eps=eps_s21 * eps_s21))
        huber_21 = F.smooth_l1_loss(p21_db, t21_db, beta=2.0, reduction="none")
        notch_boost = torch.where(t21_db < -35.0, 1.5, 1.0)
        w_zone = 3.0 * masks.m_tz[None, :] * notch_boost + 2.0 * masks.m_pb[None, :] + 0.6 * masks.m_sb[None, :]
        if tz_focus_mask is not None:
            w_zone = w_zone * (1.0 + 1.5 * tz_focus_mask)
        l_s21_db = (huber_21 * w_zone).mean() / 2.0
        total = total + (w_s21_db * db_ramp) * l_s21_db
        parts["s21_db"] = float(l_s21_db.detach())

        if len(masks.pb_idx) > 0:
            eps_s11 = 1e-3
            p_ref_re = pred_re[:, [0, 2]][:, :, masks.pb_idx]
            p_ref_im = pred_im[:, [0, 2]][:, :, masks.pb_idx]
            t_ref_re = targ_re[:, [0, 2]][:, :, masks.pb_idx]
            t_ref_im = targ_im[:, [0, 2]][:, :, masks.pb_idx]
            p_ref_db = 20.0 * torch.log10(safe_abs(p_ref_re, p_ref_im, eps=eps_s11 * eps_s11))
            t_ref_db = 20.0 * torch.log10(safe_abs(t_ref_re, t_ref_im, eps=eps_s11 * eps_s11))
            l_ref_db = F.smooth_l1_loss(p_ref_db, t_ref_db, beta=2.0)
            total = total + (w_s11_pb_db * db_ramp) * l_ref_db
            parts["s11_pb_db"] = float(l_ref_db.detach())

    if gd_ramp > 0.0 and len(masks.pb_idx) > 2:
        pr = pred_re[:, 1, masks.pb_idx]
        pi = pred_im[:, 1, masks.pb_idx]
        tr = targ_re[:, 1, masks.pb_idx]
        ti = targ_im[:, 1, masks.pb_idx]

        p_zr = pr[:, 1:] * pr[:, :-1] + pi[:, 1:] * pi[:, :-1]
        p_zi = pi[:, 1:] * pr[:, :-1] - pr[:, 1:] * pi[:, :-1]
        p_zn = safe_abs(p_zr, p_zi, eps=1e-6)
        up_r, up_i = p_zr / p_zn, p_zi / p_zn

        t_zr = tr[:, 1:] * tr[:, :-1] + ti[:, 1:] * ti[:, :-1]
        t_zi = ti[:, 1:] * tr[:, :-1] - tr[:, 1:] * ti[:, :-1]
        t_zn = safe_abs(t_zr, t_zi, eps=1e-12)
        ut_r, ut_i = t_zr / t_zn, t_zi / t_zn

        wt = (t_zn / (t_zn.mean() + 1e-12)).clamp(max=3.0)
        l_gd = (wt * ((up_r - ut_r) ** 2 + (up_i - ut_i) ** 2)).mean()
        total = total + (w_gd * gd_ramp) * l_gd
        parts["gd"] = float(l_gd.detach())

    if reg is not None:
        l_reg = (
            3e-4 * reg["dm0_hop2"].abs().mean()
            + 3e-4 * reg["m1_act"].square().mean()
            + 3e-4 * reg["da6"].square().mean()
        )
        total = total + l_reg
        parts["reg"] = float(l_reg.detach())

    return total, parts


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

    def __init__(self, model: nn.Module, decay: float = 0.996) -> None:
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
