"""Dispersive uneven-Q Neuro-CM, Compact S11/S22 Residual POD, and priority-driven losses."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
_POS_27_SET = set(POS_27)
POS_PARASITIC = [
    (i, j)
    for i in range(12)
    for j in range(i + 1, 12)
    if (i, j) not in _POS_27_SET
]
assert len(POS_27) == 27
assert len(POS_PARASITIC) == 51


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
    """Pre-norm residual MLP block with optional dropout."""

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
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


class DispersiveNeuroCM(nn.Module):
    """Dispersive M(w)=M0+w*M1, symmetric uneven Q_k, bypass ports, and complex128 eigensolver."""

    N_OUT = 137

    def __init__(self, n_features: int = 17, hidden_dim: int = 384, n_blocks: int = 4) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks

        self.register_buffer("r27", torch.tensor([p[0] for p in POS_27], dtype=torch.long))
        self.register_buffer("c27", torch.tensor([p[1] for p in POS_27], dtype=torch.long))
        self.register_buffer("r51", torch.tensor([p[0] for p in POS_PARASITIC], dtype=torch.long))
        self.register_buffer("c51", torch.tensor([p[1] for p in POS_PARASITIC], dtype=torch.long))
        self.register_buffer("m0_12", torch.from_numpy(make_nominal_m12()))
        self.disp_c = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        self.in_proj = nn.Linear(n_features, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=0.0) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, self.N_OUT)
        self.linear_skip = nn.Linear(n_features, self.N_OUT)

        # Start exactly at nominal coupling matrix at step 0
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)

        alpha0 = 1.0 / (NOMINAL_Q * FBW)
        self._alpha_bias = float(math.log(math.expm1(alpha0)))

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
        dm0_para_act = 0.05 * torch.tanh(raw64[:, 27:78])
        m1_act = 0.03 * torch.tanh(raw64[:, 78:105])
        raw_alpha0 = raw64[:, 105]
        da6 = 0.55 * torch.tanh(raw64[:, 106:112])
        raw_p = raw64[:, 112:118]
        raw_disp = raw64[:, 118:121]
        p_load = raw64[:, 121:137]

        m0 = self.m0_12.unsqueeze(0).expand(bsz, 12, 12).clone()
        m0[:, self.r27, self.c27] = m0[:, self.r27, self.c27] + dm0_canon
        m0[:, self.c27, self.r27] = m0[:, self.r27, self.c27]
        m0[:, self.r51, self.c51] = m0[:, self.r51, self.c51] + dm0_para_act
        m0[:, self.c51, self.r51] = m0[:, self.r51, self.c51]

        m1 = torch.zeros((bsz, 12, 12), dtype=torch.float64, device=device)
        m1[:, self.r27, self.c27] = m1_act
        m1[:, self.c27, self.r27] = m1_act

        alpha_base = F.softplus(0.5 * raw_alpha0 + self._alpha_bias) + 1e-4
        da12 = torch.cat([da6, da6.flip(1)], dim=1)
        alpha_12 = alpha_base[:, None] * torch.exp(da12)

        vs0 = torch.zeros((bsz, 12), dtype=torch.float64, device=device)
        vl0 = torch.zeros((bsz, 12), dtype=torch.float64, device=device)
        vs1 = torch.zeros((bsz, 12), dtype=torch.float64, device=device)
        vl1 = torch.zeros((bsz, 12), dtype=torch.float64, device=device)

        vs0[:, 0] = NOMINAL_PORT_COUPLING + 0.3 * raw_p[:, 0]
        vl0[:, 11] = NOMINAL_PORT_COUPLING + 0.3 * raw_p[:, 1]
        vs1_act = 0.05 * torch.tanh(raw_p[:, 2])
        vl1_act = 0.05 * torch.tanh(raw_p[:, 3])
        vs2_act = 0.05 * torch.tanh(raw_p[:, 4])
        vl11_act = 0.05 * torch.tanh(raw_p[:, 5])
        vs1[:, 0] = vs1_act
        vl1[:, 11] = vl1_act
        vs0[:, 1] = vs2_act
        vl0[:, 10] = vl11_act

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

        # Keep 12x12 complex128 eig on CPU (avoids Blackwell FP64 cuSOLVER slowdown while keeping exact FP64)
        eigvals, V = torch.linalg.eig(C.cpu() if C.is_cuda else C)
        if C.is_cuda:
            eigvals = eigvals.to(device)
            V = V.to(device)
        norm2 = (V * V).sum(dim=-2, keepdim=True)
        U = V / torch.sqrt(norm2)

        Linv_vs0 = torch.linalg.solve_triangular(L, vs0.unsqueeze(-1), upper=False).squeeze(-1)
        Linv_vs1 = torch.linalg.solve_triangular(L, vs1.unsqueeze(-1), upper=False).squeeze(-1)
        Linv_vl0 = torch.linalg.solve_triangular(L, vl0.unsqueeze(-1), upper=False).squeeze(-1)
        Linv_vl1 = torch.linalg.solve_triangular(L, vl1.unsqueeze(-1), upper=False).squeeze(-1)

        w1_0 = torch.einsum("bki,bk->bi", U, Linv_vs0.to(torch.complex128))
        w1_1 = torch.einsum("bki,bk->bi", U, Linv_vs1.to(torch.complex128))
        w2_0 = torch.einsum("bki,bk->bi", U, Linv_vl0.to(torch.complex128))
        w2_1 = torch.einsum("bki,bk->bi", U, Linv_vl1.to(torch.complex128))

        w1 = w1_0[:, None, :] + w_eff[:, :, None] * w1_1[:, None, :]
        w2_vec = w2_0[:, None, :] + w_eff[:, :, None] * w2_1[:, None, :]

        inv_d = -1j / (w_eff[:, :, None] - eigvals[:, None, :])
        y11 = (w1 * w1 * inv_d).sum(-1)
        y22 = (w2_vec * w2_vec * inv_d).sum(-1)
        y12 = (w1 * w2_vec * inv_d).sum(-1)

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
        wb3 = wb2 * wb
        phi1 = (
            (PHASE_A + 0.02 * p_load[:, 0])[:, None] * wb
            + (PHASE_B + 0.2 * p_load[:, 1])[:, None]
            + (0.002 * p_load[:, 2])[:, None] * wb2
            + (0.0005 * torch.tanh(p_load[:, 3]))[:, None] * wb3
        )
        phi2 = (
            (PHASE_A + 0.02 * p_load[:, 4])[:, None] * wb
            + (PHASE_B + 0.2 * p_load[:, 5])[:, None]
            + (0.002 * p_load[:, 6])[:, None] * wb2
            + (0.0005 * torch.tanh(p_load[:, 7]))[:, None] * wb3
        )
        eta1 = (
            (ETA_A + 0.002 * p_load[:, 8])[:, None] * wb
            + (ETA_B + 0.02 * p_load[:, 9])[:, None]
            + (0.0002 * p_load[:, 10])[:, None] * wb2
            + (0.00005 * torch.tanh(p_load[:, 11]))[:, None] * wb3
        )
        eta2 = (
            (ETA_A + 0.002 * p_load[:, 12])[:, None] * wb
            + (ETA_B + 0.02 * p_load[:, 13])[:, None]
            + (0.0002 * p_load[:, 14])[:, None] * wb2
            + (0.00005 * torch.tanh(p_load[:, 15]))[:, None] * wb3
        )

        s11 = s11 * torch.exp(torch.complex(-2.0 * eta1, -2.0 * phi1))
        s21 = s21 * torch.exp(torch.complex(-(eta1 + eta2), -(phi1 + phi2)))
        s22 = s22 * torch.exp(torch.complex(-2.0 * eta2, -2.0 * phi2))
        s_c = torch.stack([s11, s21, s22], dim=1)

        out = s_c if return_complex128 else (s_c.real.to(torch.float32), s_c.imag.to(torch.float32))
        if not return_reg:
            return out
        bypass_act = torch.stack([vs1_act, vl1_act, vs2_act, vl11_act], dim=-1)
        reg = {
            "dm0_para_act": dm0_para_act,
            "m1_act": m1_act,
            "da6": da6,
            "bypass_act": bypass_act,
        }
        return out, reg


class PeriodicEmbeddings(nn.Module):
    """Per-feature periodic embeddings concatenated with raw standardized inputs."""

    def __init__(self, n_features: int = 17, d_emb: int = 12, sigma: float = 0.03) -> None:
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


class CompactResidualPOD(nn.Module):
    """Compact regularized TabM-mini predicting 2*r_s11 SVD modes for S11 and S22 only."""

    def __init__(
        self,
        n_features: int = 17,
        d_emb: int = 12,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        k: int = 8,
        out_dim: int = 128,
        sigma: float = 0.03,
        dropout: float = 0.10,
        c_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.k = k
        self.emb = PeriodicEmbeddings(n_features=n_features, d_emb=d_emb, sigma=sigma)
        emb_dim = self.emb.out_dim

        self.r_in = nn.Parameter(torch.empty(k, emb_dim))
        nn.init.normal_(self.r_in, mean=1.0, std=0.20)

        self.in_proj = nn.Linear(emb_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()

        self.head_w = nn.Parameter(torch.empty(k, hidden_dim, out_dim))
        self.head_b = nn.Parameter(torch.zeros(k, out_dim))
        nn.init.normal_(self.head_w, mean=0.0, std=0.5 / math.sqrt(hidden_dim))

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


def decode_s11_s22_coeffs(
    c_pred: torch.Tensor,
    mu_re: torch.Tensor,
    mu_im: torch.Tensor,
    v_re: torch.Tensor,
    v_im: torch.Tensor,
    n_freq: int = 2001,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode real SVD coefficients [Re(C), Im(C)] -> residual (s_re, s_im) of shape (..., 2, n_freq)."""
    r_c = v_re.shape[0]
    c_re = c_pred[..., :r_c]
    c_im = c_pred[..., r_c:]
    y_re = torch.matmul(c_re, v_re) - torch.matmul(c_im, v_im) + mu_re
    y_im = torch.matmul(c_re, v_im) + torch.matmul(c_im, v_re) + mu_im
    lead_shape = c_pred.shape[:-1]
    return y_re.reshape(*lead_shape, 2, n_freq), y_im.reshape(*lead_shape, 2, n_freq)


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


class PriorityFreqMasks:
    """Precomputed GPU/CPU tensors for TZ, passband, and stopband loss weighting."""

    def __init__(self, f_hz: np.ndarray, device: torch.device | str) -> None:
        m_tz_np = ((f_hz >= 12.675e9) & (f_hz <= 12.715e9)) | ((f_hz >= 12.745e9) & (f_hz <= 12.785e9))
        m_pb_np = (f_hz >= 12.712e9) & (f_hz <= 12.748e9)
        m_sb_np = ~(m_tz_np | m_pb_np)

        m_tz = torch.from_numpy(m_tz_np.astype(np.float32)).to(device)
        m_pb = torch.from_numpy(m_pb_np.astype(np.float32)).to(device)
        m_sb = torch.from_numpy(m_sb_np.astype(np.float32)).to(device)

        w_ri = 1.0 + 0.8 * m_pb + 0.5 * m_tz
        self.w_ri = w_ri / w_ri.mean()
        self.m_tz = m_tz
        self.m_pb = m_pb
        self.m_sb = m_sb
        self.pb_idx = torch.from_numpy(np.flatnonzero(m_pb_np).astype(np.int64)).to(device)

    def subset(self, sl: slice) -> "PriorityFreqMasksSubset":
        m_tz = self.m_tz[sl]
        m_pb = self.m_pb[sl]
        m_sb = self.m_sb[sl]
        w_ri = 1.0 + 0.8 * m_pb + 0.5 * m_tz
        w_ri = w_ri / w_ri.mean()
        pb_idx = torch.nonzero(m_pb > 0.5, as_tuple=False).squeeze(-1)
        return PriorityFreqMasksSubset(w_ri=w_ri, m_tz=m_tz, m_pb=m_pb, m_sb=m_sb, pb_idx=pb_idx)


class PriorityFreqMasksSubset:
    def __init__(self, w_ri, m_tz, m_pb, m_sb, pb_idx) -> None:
        self.w_ri = w_ri
        self.m_tz = m_tz
        self.m_pb = m_pb
        self.m_sb = m_sb
        self.pb_idx = pb_idx


def compute_priority_loss(
    pred_re: torch.Tensor,
    pred_im: torch.Tensor,
    targ_re: torch.Tensor,
    targ_im: torch.Tensor,
    masks: PriorityFreqMasks | PriorityFreqMasksSubset,
    reg: dict[str, torch.Tensor] | None = None,
    *,
    db_ramp: float = 1.0,
    gd_ramp: float = 1.0,
    w_mag: float = 0.05,
    w_diff: float = 0.02,
    w_s21_db: float = 2.5e-5,
    w_s11_pb_db: float = 1.5e-4,
    w_gd: float = 0.10,
    w_pel: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Priority-driven loss balanced by gradient norm: MSE + MagL1 + TZ dB + power-weighted GD + Reg."""
    diff_re = pred_re - targ_re
    diff_im = pred_im - targ_im
    sq_ri = diff_re * diff_re + diff_im * diff_im
    l_ri = (sq_ri * masks.w_ri[None, None, :]).mean()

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

    if w_pel > 0.0:
        smax = sigma_max_2x2(
            pred_re[:, 0, :], pred_im[:, 0, :],
            pred_re[:, 1, :], pred_im[:, 1, :],
            pred_re[:, 2, :], pred_im[:, 2, :],
        )
        l_pel = (torch.relu(smax - 1.0) ** 2).mean()
        total = total + w_pel * l_pel

    if reg is not None:
        l_reg = (
            5e-4 * reg["dm0_para_act"].abs().mean()
            + 3e-4 * reg["m1_act"].square().mean()
            + 3e-4 * reg["da6"].square().mean()
            + 5e-4 * reg["bypass_act"].abs().mean()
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
