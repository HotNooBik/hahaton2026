"""Neural surrogate architectures: PeriodicEmbeddings (PLR), PLRResNetMLP, TabMMini, and EMA."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import torch
import torch.nn as nn


class PeriodicEmbeddings(nn.Module):
    """Per-feature periodic linear-activation embeddings concatenated with raw input scalars."""

    def __init__(self, n_features: int = 17, d_emb: int = 16, sigma: float = 0.05) -> None:
        super().__init__()
        if d_emb % 2 != 0:
            raise ValueError("d_emb must be even")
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
        # x: (B, F)
        phase = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        sincos = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)  # (B, F, d_emb)
        emb = torch.einsum("bfi,fio->bfo", sincos, self.linear_w) + self.linear_b.unsqueeze(0)
        emb = self.act(emb)
        feat = torch.cat([x.unsqueeze(-1), emb], dim=-1)  # (B, F, d_emb + 1)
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
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.fc2(h)
        return x + h


class PLRResNetMLP(nn.Module):
    """Strong Day-1 baseline: PLR embeddings + 4 residual MLP blocks predicting 2*r_c SVD modes."""

    def __init__(
        self,
        n_features: int = 17,
        d_emb: int = 16,
        hidden_dim: int = 512,
        n_blocks: int = 4,
        out_dim: int = 400,
        sigma: float = 0.05,
        c_scale: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.emb = PeriodicEmbeddings(n_features=n_features, d_emb=d_emb, sigma=sigma)
        self.in_proj = nn.Linear(self.emb.out_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        scale = (
            torch.ones(out_dim, dtype=torch.float32)
            if c_scale is None
            else c_scale.detach().clone().to(dtype=torch.float32)
        )
        self.register_buffer("c_scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        h = self.in_proj(h)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        return self.out_proj(h) * self.c_scale


class TabMMini(nn.Module):
    """TabM-mini parameter-efficient k-head ensemble with rank-1 input adapter and shared trunk."""

    def __init__(
        self,
        n_features: int = 17,
        d_emb: int = 16,
        hidden_dim: int = 512,
        n_blocks: int = 4,
        k: int = 32,
        out_dim: int = 400,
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
        # Returns (B, k, out_dim)
        e = self.emb(x)  # (B, emb_dim)
        h = e.unsqueeze(1) * self.r_in.unsqueeze(0)  # (B, k, emb_dim)
        h = self.in_proj(h)  # (B, k, hidden_dim)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        raw = torch.einsum("bkh,kho->bko", h, self.head_w) + self.head_b.unsqueeze(0)
        return raw * self.c_scale


class ModelEMA:
    """Exponential moving average of model parameters with warmup decay."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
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
