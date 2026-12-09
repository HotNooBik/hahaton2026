"""Autonomous model entry point for PLR-ResNet-MLP + SVD."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device


class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int = 17, d_emb: int = 16, sigma: float = 0.05) -> None:
        super().__init__()
        self.n_features = n_features
        self.d_emb = d_emb
        self.n_bins = d_emb // 2
        self.freqs = nn.Parameter(torch.randn(n_features, self.n_bins) * sigma)
        self.linear_w = nn.Parameter(torch.empty(n_features, d_emb, d_emb))
        self.linear_b = nn.Parameter(torch.zeros(n_features, d_emb))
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
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class PLRResNetMLP(nn.Module):
    def __init__(
        self,
        n_features: int = 17,
        d_emb: int = 16,
        hidden_dim: int = 512,
        n_blocks: int = 4,
        out_dim: int = 320,
        sigma: float = 0.05,
    ) -> None:
        super().__init__()
        self.emb = PeriodicEmbeddings(n_features=n_features, d_emb=d_emb, sigma=sigma)
        self.in_proj = nn.Linear(self.emb.out_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.register_buffer("c_scale", torch.ones(out_dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = self.in_proj(h)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        return self.out_proj(h) * self.c_scale


class Model(BaseSurrogateModel):
    author = "server_team"
    model_type = "neural"
    architecture = "PLRResNetMLP + SVD(160)"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        self.device = resolve_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        with np.load(self.model_dir / "scaler.npz") as sc:
            self.mean = sc["mean"].astype(np.float64)
            self.std = sc["std"].astype(np.float64)

        with np.load(self.model_dir / "svd.npz") as svd:
            self.mu = svd["mu"].astype(np.complex128)
            self.Vh = svd["Vh"].astype(np.complex128)
            self.r_c = int(svd["r_c"])

        ckpt = torch.load(self.model_dir / "weights.pt", map_location="cpu", weights_only=True)
        self.net = PLRResNetMLP(
            n_features=int(ckpt.get("n_features", 17)),
            d_emb=int(ckpt.get("d_emb", 16)),
            hidden_dim=int(ckpt.get("hidden_dim", 512)),
            n_blocks=int(ckpt.get("n_blocks", 4)),
            out_dim=2 * int(ckpt["r_c"]),
            sigma=float(ckpt.get("sigma", 0.05)),
        )
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.to(self.device)
        self.net.eval()

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        x_scaled = ((x_mm - self.mean) / self.std).astype(np.float32)
        with torch.no_grad():
            xt = torch.from_numpy(x_scaled).to(self.device)
            c_pred = self.net(xt).cpu().numpy().astype(np.float64)

        c_complex = c_pred[:, : self.r_c] + 1j * c_pred[:, self.r_c :]
        y = self.mu[None, :] + c_complex @ self.Vh
        n_freq = len(f_hz)
        return ref.assemble_sparams(y[:, :n_freq], y[:, n_freq : 2 * n_freq], y[:, 2 * n_freq :])
