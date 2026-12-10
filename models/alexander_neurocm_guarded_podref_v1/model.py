"""Serve FastNeuroCM with guarded transmission-zero couplings, POD reflections, and tail calibration."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device

from .calibration import (
    CrossCouplingOffset,
    LEFT_TZ_WINDOW_HZ,
    NOTCH_TRANSITION_HZ,
    REFLECTION_TRANSITION_HZ,
    REFLECTION_WINDOW_HZ,
    RIGHT_TZ_WINDOW_HZ,
    Regions,
    features,
    merge_reflections,
    quadratic,
    window_taper,
)
from .layers import (
    FastNeuroCM,
    NOMINAL_CROSS,
    ResidualPODTabM,
    compute_omega_np,
    project_passivity_np,
)


class Model(BaseSurrogateModel):
    author = "alexander"
    model_type = "hybrid"
    architecture = "Fast Neuro-CM + guarded cross-coupling TZ head + POD reflections + tail calibration"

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

        # Guarded cross-coupling head evaluated only inside transmission-zero windows
        self.cm_notch = deepcopy(self.cm).to("cpu")
        notch_offset = CrossCouplingOffset(self.cm_notch.net, NOMINAL_CROSS)
        notch_state = torch.load(self.model_dir / "notch_couplings.pt", map_location="cpu", weights_only=True)
        notch_offset.adjustment.load_state_dict(notch_state)
        self.cm_notch.net = notch_offset
        self.cm_notch.to(self.device).eval()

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
            for name in (
                "feature_mean",
                "feature_scale",
                "amp_mean",
                "amp_basis",
                "amp_coeff",
                "phase_mean",
                "phase_basis",
                "phase_coeff",
            )
        }
        mlp_state = params["amp_mlp"]
        hidden, inputs = mlp_state["0.weight"].shape
        outputs = mlp_state["2.weight"].shape[0]
        self.amplitude_mlp = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))
        self.amplitude_mlp.load_state_dict(mlp_state)
        self.amplitude_mlp.to(self.device).eval()
        self._grid_cache = None

    def _grid(self, f_hz: np.ndarray):
        cached = self._grid_cache
        if cached is not None and np.array_equal(cached[0], f_hz):
            return cached[1:]
        omega = torch.as_tensor(compute_omega_np(f_hz), dtype=torch.float32, device=self.device)
        regions = Regions.from_frequency(f_hz, LEFT_TZ_WINDOW_HZ, RIGHT_TZ_WINDOW_HZ, 12.73e9)
        if regions.tail.sum() != len(self.calibration["amp_mean"]):
            raise ValueError("The frequency grid does not match the tail calibration basis")
        tz_gate = window_taper(f_hz, (LEFT_TZ_WINDOW_HZ, RIGHT_TZ_WINDOW_HZ), NOTCH_TRANSITION_HZ)
        tz_mask = tz_gate > 0.0
        omega_tz = omega[tz_mask]
        ref_taper_full = window_taper(f_hz, (REFLECTION_WINDOW_HZ,), REFLECTION_TRANSITION_HZ)
        ref_mask = ref_taper_full > 0.0
        ref_taper = ref_taper_full[ref_mask]
        self._grid_cache = (f_hz.copy(), omega, regions, tz_gate, tz_mask, omega_tz, ref_mask, ref_taper)
        return self._grid_cache[1:]

    def _base_curves(self, x_mm: np.ndarray, omega: torch.Tensor) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        normalized = (x_mm - self.mean) / self.std
        x = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            re, im = self.cm(x, omega)
            cm = re.cpu().numpy().astype(np.float64) + 1j * im.cpu().numpy().astype(np.float64)
            coefficients = self.pod(x).mean(dim=1).cpu().numpy().astype(np.float64)
        c = coefficients[:, :self.rank] + 1j * coefficients[:, self.rank:]
        residual = self.residual_mean + c @ self.residual_basis
        hybrid = cm + residual.reshape(cm.shape)
        return self._project_curves(cm), self._project_curves(hybrid), x

    @staticmethod
    def _project_curves(curves: np.ndarray) -> np.ndarray:
        s = project_passivity_np(ref.assemble_sparams(curves[:, 0], curves[:, 1], curves[:, 2]))
        return np.stack((s[..., 0, 0], s[..., 1, 0], s[..., 1, 1]), axis=1)

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        omega, regions, tz_gate, tz_mask, omega_tz, ref_mask, ref_taper = self._grid(f_hz)
        cm, hybrid, x_std = self._base_curves(x_mm, omega)

        # Stage 1: Tail amplitude (Ridge + MLP) and phase (Ridge) calibration outside 12.68..12.78 GHz
        p = self.calibration
        raw = features(x_mm, cm, hybrid, regions)
        standardized = np.clip((raw - p["feature_mean"]) / p["feature_scale"], -7.0, 7.0)
        design = quadratic(standardized)
        with torch.no_grad():
            x_cal = torch.as_tensor(standardized, dtype=torch.float32, device=self.device)
            nonlinear = self.amplitude_mlp(x_cal).cpu().numpy()
        amplitude_db = p["amp_mean"] + (design @ p["amp_coeff"] + nonlinear) @ p["amp_basis"]
        phase = design @ p["phase_coeff"] @ p["phase_basis"] + p["phase_mean"]

        tail, taper = regions.tail, regions.tail_taper
        base_s21 = cm[:, 1, tail]
        amplitude = np.abs(base_s21) * 10.0 ** (np.clip(amplitude_db, -1.5, 1.5) * taper / 20.0)
        angle = np.angle(base_s21) + np.clip(phase, np.deg2rad(-5.0), np.deg2rad(5.0)) * taper
        base = cm.copy()
        base[:, :, tail] += (hybrid[:, :, tail] - base[:, :, tail]) * taper
        base[:, 1, tail] = amplitude * np.exp(1j * angle)
        base = self._project_curves(base)

        # Stage 2: Guarded 72-parameter cross-coupling adjustment confined strictly to TZ windows
        with torch.no_grad():
            re_tz, im_tz = self.cm_notch(x_std, omega_tz)
            corrected_tz = re_tz.cpu().numpy().astype(np.float64) + 1j * im_tz.cpu().numpy().astype(np.float64)
        corrected_tz = self._project_curves(corrected_tz)
        base[..., tz_mask] += (corrected_tz - base[..., tz_mask]) * tz_gate[tz_mask]

        # Stage 3: Passive POD reflection merge (S11, S22) in 12.68..12.78 GHz with S21 held fixed
        pod_ref = hybrid[:, (0, 2)][:, :, ref_mask]
        out, _ = merge_reflections(base, pod_ref, ref_mask, ref_taper)
        return project_passivity_np(ref.assemble_sparams(out[:, 0], out[:, 1], out[:, 2]))
