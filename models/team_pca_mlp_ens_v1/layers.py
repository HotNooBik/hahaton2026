"""Residual MLP used by the PCA-MLP ensemble (shared by train.py and model.py)."""

from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.f = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout) if dropout else nn.Identity(),
            nn.Linear(d * 2, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.f(x)


class ResMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: int = 768,
        blocks: int = 4,
        fourier: int = 0,
        scale: float = 1.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.fourier = fourier
        if fourier:
            self.B = nn.Parameter(torch.randn(in_dim, fourier) * scale, requires_grad=False)
            first = 2 * fourier
        else:
            first = in_dim
        self.embed = nn.Linear(first, hidden)
        self.blocks = nn.ModuleList([Block(hidden, dropout) for _ in range(blocks)])
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fourier:
            p = x @ self.B
            x = torch.cat([torch.sin(p), torch.cos(p)], dim=-1)
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))
