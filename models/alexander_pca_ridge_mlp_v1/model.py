"""Frequency-aligned PCA, quadratic Ridge, and a residual MLP ensemble."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device


MODEL_ID = "alexander_pca_ridge_mlp_v1"
CHECKPOINT_VERSION = 1
RESPONSE_SHAPE = (ref.N_FREQUENCIES, 3, 2)
WARP_MARGIN_HZ = 50e6


def quadratic_features(x: torch.Tensor) -> torch.Tensor:
    i, j = torch.triu_indices(x.shape[1], x.shape[1], device=x.device)
    return torch.cat((torch.ones_like(x[:, :1]), x, x[:, i] * x[:, j]), dim=1)


def frequency_taper(f_hz: np.ndarray) -> np.ndarray:
    distance = np.minimum(f_hz - f_hz[0], f_hz[-1] - f_hz)
    t = np.clip(distance / WARP_MARGIN_HZ, 0, 1)
    return t * t * (3 - 2 * t)


def warp_responses(
    response: np.ndarray,
    f_hz: np.ndarray,
    shifts: np.ndarray,
    taper: np.ndarray,
    *,
    restore: bool = False,
    target_grid: np.ndarray | None = None,
) -> np.ndarray:
    rows = response.reshape(len(response), len(f_hz), -1)
    result = np.empty_like(rows)
    for i, shift in enumerate(np.clip(shifts, -WARP_MARGIN_HZ / 2, WARP_MARGIN_HZ / 2)):
        warped = f_hz + shift * taper
        source, target = (warped, f_hz if target_grid is None else target_grid) if restore else (f_hz, warped)
        for component in range(rows.shape[2]):
            result[i, :, component] = np.interp(target, source, rows[i, :, component])
    return result.reshape(response.shape)


def passive_smatrix(ri: np.ndarray) -> np.ndarray:
    ri = np.asarray(ri, dtype=np.float64)
    values = ri[..., 0] + 1j * ri[..., 1]
    s = ref.assemble_sparams(values[..., 0], values[..., 1], values[..., 2])
    first, second = s[..., :, 0], s[..., :, 1]
    a = np.square(np.abs(first)).sum(axis=-1)
    b = np.square(np.abs(second)).sum(axis=-1)
    cross = (first.conj() * second).sum(axis=-1)
    gain_sq = (a + b + np.hypot(a - b, 2 * np.abs(cross))) / 2
    return s / np.sqrt(np.maximum(gain_sq, 1))[..., None, None]


def residual_network(rank: int, width: int) -> nn.Sequential:
    network = nn.Sequential(
        nn.Linear(len(ref.PARAMETER_NAMES), width), nn.SiLU(),
        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, rank),
    )
    nn.init.zeros_(network[-1].weight)
    nn.init.zeros_(network[-1].bias)
    return network


class PCARidgeEnsemble(nn.Module):
    def __init__(self, tensors: dict, width: int, members: int) -> None:
        super().__init__()
        for name in (
            "geometry_center", "geometry_scale", "frequencies_hz", "response_center",
            "basis", "ridge_weight", "residual_scale", "shift_weight", "taper",
        ):
            self.register_buffer(name, tensors[name])
        self.residuals = nn.ModuleList(residual_network(len(self.basis), width) for _ in range(members))

    def forward(self, geometry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = (geometry - self.geometry_center) / self.geometry_scale
        shifts = normalized @ self.shift_weight[1:] + self.shift_weight[0]
        x = normalized.float()
        scores = quadratic_features(x) @ self.ridge_weight
        residual = torch.stack([network(x) for network in self.residuals]).mean(dim=0)
        scores = scores + residual * self.residual_scale
        ri = (self.response_center + scores @ self.basis).reshape(-1, *RESPONSE_SHAPE)
        return ri, shifts


class Model(BaseSurrogateModel):
    model_id = MODEL_ID
    display_name = "Aligned PCA + Ridge + 3 MLP"
    author = "Alexander"
    model_type = "neural"
    architecture = "Frequency-aligned PCA(144) + quadratic Ridge + 3 residual MLP"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        self.device = resolve_device(device)
        if self.device == "numpy":
            raise ValueError("This PyTorch model supports cpu and cuda devices")
        payload = torch.load(self.model_dir / "weights.pt", map_location="cpu", weights_only=True)
        if payload["version"] != CHECKPOINT_VERSION or tuple(payload["parameters"]) != ref.PARAMETER_NAMES:
            raise ValueError("Incompatible checkpoint version or geometry parameter order")
        if payload["fold"] != "fold_0":
            raise ValueError("Expected weights trained on the team fold_0")
        state = payload["state"]
        self.net = PCARidgeEnsemble(state, payload["width"], payload["members"])
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()
        self.f_hz = ref.validate_frequency_grid(state["frequencies_hz"].numpy())
        self.f_ghz = self.f_hz / 1e9
        self.taper = state["taper"].numpy()
        self.is_loaded = True

    @torch.no_grad()
    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        geometry = torch.as_tensor(x_mm, device=self.device, dtype=torch.float64)
        aligned, shifts = self.net(geometry)
        ri = warp_responses(aligned.cpu().numpy(), self.f_hz, shifts.cpu().numpy(), self.taper,
                            restore=True, target_grid=f_hz)
        return passive_smatrix(ri)
