"""Black-box inference entrypoint for server_neurocm_tz_v2."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device

from .calibration import TailRegions, apply_tail_calibrator, build_amp_mlp_from_state
from .layers import (
    CompactResidualPOD,
    DispersiveNeuroCM,
    compute_omega_np,
    project_passivity_np,
)


class Model(BaseSurrogateModel):
    author = "server_team"
    model_type = "hybrid"
    architecture = "3x DispersiveNeuroCM (M0+wM1, sym6_Q) + Compact S11/S22 POD + OOF S21 TailCal"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        resolved = resolve_device(device)
        self.device = "cpu" if resolved == "numpy" else resolved

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        with np.load(self.model_dir / "scaler.npz") as sc:
            self.mean = sc["mean"].astype(np.float64)
            self.std = sc["std"].astype(np.float64)

        ckpt = torch.load(self.model_dir / "weights.pt", map_location="cpu", weights_only=True)
        cm_cfg = ckpt["cm_config"]
        self.cm_models: list[DispersiveNeuroCM] = []
        for state in ckpt["cm_state_dicts"]:
            cm = DispersiveNeuroCM(
                n_features=int(cm_cfg.get("n_features", 17)),
                hidden_dim=int(cm_cfg.get("hidden_dim", 384)),
                n_blocks=int(cm_cfg.get("n_blocks", 4)),
            )
            cm.load_state_dict(state)
            cm.to(self.device).eval()
            self.cm_models.append(cm)

        self.use_s11_res = bool(ckpt.get("use_s11_res", False))
        self.res_pod: CompactResidualPOD | None = None
        if self.use_s11_res:
            with np.load(self.model_dir / "s11_svd.npz") as svd:
                self.mu_s11 = svd["mu"].astype(np.complex128)
                self.vh_s11 = svd["Vh"].astype(np.complex128)
                self.r_s11 = int(svd["r_s11"])
            res_cfg = ckpt["res_config"]
            res_pod = CompactResidualPOD(
                n_features=int(res_cfg.get("n_features", 17)),
                d_emb=int(res_cfg.get("d_emb", 12)),
                hidden_dim=int(res_cfg.get("hidden_dim", 256)),
                n_blocks=int(res_cfg.get("n_blocks", 3)),
                k=int(res_cfg.get("k", 8)),
                out_dim=2 * self.r_s11,
                sigma=float(res_cfg.get("sigma", 0.03)),
                dropout=float(res_cfg.get("dropout", 0.10)),
            )
            res_pod.load_state_dict(ckpt["res_state_dict"])
            res_pod.to(self.device).eval()
            self.res_pod = res_pod

        self.use_tail_cal = bool(ckpt.get("use_tail_cal", False))
        self.tail_cal = None
        self.tail_amp_mlp = None
        if self.use_tail_cal:
            self.tail_cal = torch.load(self.model_dir / "tail_cal.pt", map_location="cpu", weights_only=True)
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
        if self.tail_cal is not None and int(regions.tail.sum()) != int(self.tail_cal["n_tail"]):
            raise ValueError("Frequency grid does not match calibrated tail dimension")
        self._grid_cache = (f_hz.copy(), omega_t, regions)
        return omega_t, regions

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        x_scaled = ((x_mm - self.mean) / self.std).astype(np.float32)
        omega_t, regions = self._get_grid(f_hz)
        xt = torch.from_numpy(x_scaled).to(self.device)

        with torch.no_grad():
            accum = None
            for cm in self.cm_models:
                sc = cm(xt, omega_t, return_complex128=True).cpu().numpy()
                accum = sc if accum is None else (accum + sc)
            curves = accum / len(self.cm_models)

            if self.use_s11_res and self.res_pod is not None:
                c_res = self.res_pod(xt).mean(dim=1).cpu().numpy().astype(np.float64)
                c_c = c_res[:, : self.r_s11] + 1j * c_res[:, self.r_s11 :]
                dv = (self.mu_s11[None, :] + c_c @ self.vh_s11).reshape(x_mm.shape[0], 2, len(f_hz))
                curves[:, 0, :] += dv[:, 0, :]
                curves[:, 2, :] += dv[:, 1, :]

        if self.use_tail_cal and self.tail_cal is not None:
            curves[:, 1, :] = apply_tail_calibrator(
                x_mm, curves[:, 1, :], regions, self.tail_cal, self.tail_amp_mlp, self.device
            )

        s_full = ref.assemble_sparams(curves[:, 0, :], curves[:, 1, :], curves[:, 2, :])
        s_passive = project_passivity_np(s_full)
        assert np.isfinite(s_passive).all(), "Predicted S-parameters contain NaN/Inf"
        return s_passive
