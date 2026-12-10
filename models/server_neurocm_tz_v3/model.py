"""Black-box inference entrypoint for server_neurocm_tz_v3."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device

from .calibration import (
    TailRegions,
    apply_s11_oof_calibrator,
    apply_tail_calibrator,
    build_amp_mlp_from_state,
)
from .layers import DispersiveNeuroCMv3, compute_omega_np, project_passivity_np


class Model(BaseSurrogateModel):
    author = "server_team"
    model_type = "hybrid"
    architecture = "5x DispersiveNeuroCMv3 (M0+wM1, hop2, sym6_Q) + OOF S11 Merge + OOF S21 TailCal"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        resolved = resolve_device(device)
        self.device = "cpu" if resolved == "numpy" else resolved

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        ckpt = torch.load(self.model_dir / "weights.pt", map_location="cpu", weights_only=True)
        cm_cfg = ckpt["cm_config"]
        self.scaler_means = ckpt["scaler_means"].cpu().numpy().astype(np.float64)
        self.scaler_stds = ckpt["scaler_stds"].cpu().numpy().astype(np.float64)

        self.cm_models: list[DispersiveNeuroCMv3] = []
        for state in ckpt["cm_state_dicts"]:
            cm = DispersiveNeuroCMv3(
                n_features=int(cm_cfg.get("n_features", 17)),
                hidden_dim=int(cm_cfg.get("hidden_dim", 288)),
                n_blocks=int(cm_cfg.get("n_blocks", 4)),
                dropout=float(cm_cfg.get("dropout", 0.04)),
            )
            cm.load_state_dict(state)
            cm.to(self.device).eval()
            self.cm_models.append(cm)

        self.s11_cal = torch.load(self.model_dir / "s11_cal.pt", map_location="cpu", weights_only=True)
        self.tail_cal = torch.load(self.model_dir / "tail_cal.pt", map_location="cpu", weights_only=True)

        sel_tail = self.tail_cal["selected"]
        self.tail_amp_mlp = None
        if sel_tail["amplitude"] == "db_ridge_mlp":
            self.tail_amp_mlp = build_amp_mlp_from_state(
                self.tail_cal["amp_mlp_state"],
                int(self.tail_cal["n_features_in"]),
                self.device,
            )

        self._grid_cache: tuple[np.ndarray, torch.Tensor, TailRegions] | None = None

    def _get_grid(self, f_hz: np.ndarray) -> tuple[torch.Tensor, TailRegions]:
        cached = self._grid_cache
        if cached is not None and cached[0].shape == f_hz.shape and np.array_equal(cached[0], f_hz):
            return cached[1], cached[2]
        omega_t = torch.from_numpy(compute_omega_np(f_hz).astype(np.float32)).to(self.device)
        regions = TailRegions.from_frequency(f_hz)
        if int(regions.tail.sum()) != int(self.tail_cal["n_tail"]):
            raise ValueError("Frequency grid does not match calibrated tail dimension")
        self._grid_cache = (f_hz.copy(), omega_t, regions)
        return omega_t, regions

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        omega_t, regions = self._get_grid(f_hz)

        with torch.no_grad():
            accum = None
            for idx_k, cm in enumerate(self.cm_models):
                x_scaled = ((x_mm - self.scaler_means[idx_k]) / self.scaler_stds[idx_k]).astype(np.float32)
                xt = torch.from_numpy(x_scaled).to(self.device)
                sc = cm(xt, omega_t, return_complex128=True).cpu().numpy()
                accum = sc if accum is None else (accum + sc)
            curves = accum / len(self.cm_models)

        curves = apply_s11_oof_calibrator(x_mm, curves, f_hz, self.s11_cal)
        curves[:, 1, :] = apply_tail_calibrator(
            x_mm, curves[:, 1, :], regions, self.tail_cal, self.tail_amp_mlp, self.device
        )

        s_full = ref.assemble_sparams(curves[:, 0, :], curves[:, 1, :], curves[:, 2, :])
        s_passive = project_passivity_np(s_full)
        assert np.isfinite(s_passive).all(), "Predicted S-parameters contain NaN/Inf"
        return s_passive
