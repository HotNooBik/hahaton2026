"""Serve the verified FastNeuroCM prototype with corrections confined to the tails."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device

from .calibration import Regions, features, quadratic
from .layers import FastNeuroCM, ResidualPODTabM, compute_omega_np, project_passivity_np


class Model(BaseSurrogateModel):
    author = "alexander"
    model_type = "hybrid"
    architecture = "Fast Neuro-CM + tail amplitude Ridge/MLP + tail phase Ridge"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        resolved = resolve_device(device)
        self.device = "cpu" if resolved == "numpy" else resolved
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        with np.load(self.model_dir / "scaler.npz") as scaler:
            self.mean = scaler["mean"].astype(np.float64)
            self.std = scaler["std"].astype(np.float64)
        with np.load(self.model_dir / "res_svd.npz") as basis:
            self.residual_mean = basis["mu"].astype(np.complex128)
            self.residual_basis = basis["Vh"].astype(np.complex128)
            self.rank = int(basis["r_c"])

        base = torch.load(self.model_dir / "weights.pt", map_location="cpu", weights_only=True)
        cm_cfg, pod_cfg = base["cm_config"], base["res_config"]
        self.cm = FastNeuroCM(n_features=cm_cfg["n_features"], hidden_dim=cm_cfg["hidden_dim"])
        self.cm.load_state_dict(base["cm_state_dict"])
        self.cm.to(self.device).eval()
        self.pod = ResidualPODTabM(
            n_features=pod_cfg["n_features"],
            d_emb=pod_cfg["d_emb"],
            hidden_dim=pod_cfg["hidden_dim"],
            n_blocks=pod_cfg["n_blocks"],
            k=pod_cfg["k"],
            out_dim=2 * self.rank,
            sigma=pod_cfg["sigma"],
        )
        self.pod.load_state_dict(base["res_state_dict"])
        self.pod.to(self.device).eval()

        saved = torch.load(self.model_dir / "meta_weights.pt", map_location="cpu", weights_only=True)
        params = saved["parameters"]
        if saved["selected"]["amplitude"] != "db_ridge_mlp" or saved["selected"]["phase"] != "ridge":
            raise ValueError("Expected the validated amplitude and phase calibration heads")
        self.calibration = {
            name: params[name].numpy()
            for name in ("feature_mean", "feature_scale", "amp_mean", "amp_basis", "amp_coeff",
                         "phase_mean", "phase_basis", "phase_coeff")
        }
        mlp_state = params["amp_mlp"]
        hidden, inputs = mlp_state["0.weight"].shape
        outputs = mlp_state["2.weight"].shape[0]
        self.amplitude_mlp = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))
        self.amplitude_mlp.load_state_dict(mlp_state)
        self.amplitude_mlp.to(self.device).eval()
        self._grid_cache = None

    def _grid(self, f_hz: np.ndarray) -> tuple[torch.Tensor, Regions]:
        cached = self._grid_cache
        if cached is not None and np.array_equal(cached[0], f_hz):
            return cached[1], cached[2]
        omega = torch.as_tensor(compute_omega_np(f_hz), dtype=torch.float32, device=self.device)
        regions = Regions.from_frequency(f_hz, (12.68e9, 12.715e9), (12.745e9, 12.78e9), 12.73e9)
        if regions.tail.sum() != len(self.calibration["amp_mean"]):
            raise ValueError("The frequency grid does not match the tail calibration basis")
        self._grid_cache = (f_hz.copy(), omega, regions)
        return omega, regions

    def _base_curves(self, x_mm: np.ndarray, omega: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        normalized = (x_mm - self.mean) / self.std
        x = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            re, im = self.cm(x, omega)
            cm = re.cpu().numpy().astype(np.float64) + 1j * im.cpu().numpy().astype(np.float64)
            coefficients = self.pod(x).mean(dim=1).cpu().numpy().astype(np.float64)
        c = coefficients[:, :self.rank] + 1j * coefficients[:, self.rank:]
        residual = self.residual_mean + c @ self.residual_basis
        hybrid = cm + residual.reshape(cm.shape)
        return self._project_curves(cm), self._project_curves(hybrid)

    @staticmethod
    def _project_curves(curves: np.ndarray) -> np.ndarray:
        s = project_passivity_np(ref.assemble_sparams(curves[:, 0], curves[:, 1], curves[:, 2]))
        return np.stack((s[..., 0, 0], s[..., 1, 0], s[..., 1, 1]), axis=1)

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        omega, regions = self._grid(f_hz)
        cm, hybrid = self._base_curves(x_mm, omega)
        p = self.calibration
        raw = features(x_mm, cm, hybrid, regions)
        standardized = np.clip((raw - p["feature_mean"]) / p["feature_scale"], -7, 7)
        design = quadratic(standardized)
        with torch.no_grad():
            x = torch.as_tensor(standardized, dtype=torch.float32, device=self.device)
            nonlinear = self.amplitude_mlp(x).cpu().numpy()
        amplitude_db = p["amp_mean"] + (design @ p["amp_coeff"] + nonlinear) @ p["amp_basis"]
        phase = design @ p["phase_coeff"] @ p["phase_basis"] + p["phase_mean"]

        tail, taper = regions.tail, regions.tail_taper
        base_s21 = cm[:, 1, tail]
        amplitude = np.abs(base_s21) * 10.0 ** (np.clip(amplitude_db, -1.5, 1.5) * taper / 20.0)
        angle = np.angle(base_s21) + np.clip(phase, np.deg2rad(-5), np.deg2rad(5)) * taper
        cm[:, :, tail] += (hybrid[:, :, tail] - cm[:, :, tail]) * taper
        cm[:, 1, tail] = amplitude * np.exp(1j * angle)
        return project_passivity_np(ref.assemble_sparams(cm[:, 0], cm[:, 1], cm[:, 2]))
