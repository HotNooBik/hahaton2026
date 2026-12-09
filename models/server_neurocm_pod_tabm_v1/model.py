"""Black-box entrypoint for server_neurocm_pod_tabm_v1 (Fast Neuro-CM + Residual POD-TabM)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device

from .layers import (
    FastNeuroCM,
    ResidualPODTabM,
    compute_omega_np,
    project_passivity_np,
)


class Model(BaseSurrogateModel):
    author = "server_team"
    model_type = "hybrid"
    architecture = "Fast Neuro-CM (Schur+eigh) + Residual POD-TabM(k=32, r=120)"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        resolved = resolve_device(device)
        if resolved == "numpy":
            resolved = "cpu"
        self.device = resolved

        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        with np.load(self.model_dir / "scaler.npz") as sc:
            self.mean = sc["mean"].astype(np.float64)
            self.std = sc["std"].astype(np.float64)

        with np.load(self.model_dir / "res_svd.npz") as svd:
            self.mu = svd["mu"].astype(np.complex128)
            self.Vh = svd["Vh"].astype(np.complex128)
            self.r_res = int(svd["r_c"])

        ckpt = torch.load(self.model_dir / "weights.pt", map_location="cpu", weights_only=True)
        cm_cfg = ckpt["cm_config"]
        res_cfg = ckpt["res_config"]

        self.cm = FastNeuroCM(
            n_features=int(cm_cfg.get("n_features", 17)),
            hidden_dim=int(cm_cfg.get("hidden_dim", 384)),
        )
        self.cm.load_state_dict(ckpt["cm_state_dict"])
        self.cm.to(self.device)
        self.cm.eval()

        self.res_tabm = ResidualPODTabM(
            n_features=int(res_cfg.get("n_features", 17)),
            d_emb=int(res_cfg.get("d_emb", 16)),
            hidden_dim=int(res_cfg.get("hidden_dim", 512)),
            n_blocks=int(res_cfg.get("n_blocks", 4)),
            k=int(res_cfg.get("k", 32)),
            out_dim=2 * self.r_res,
            sigma=float(res_cfg.get("sigma", 0.05)),
        )
        self.res_tabm.load_state_dict(ckpt["res_state_dict"])
        self.res_tabm.to(self.device)
        self.res_tabm.eval()

        self._omega_cache_hz: np.ndarray | None = None
        self._omega_cache_t: torch.Tensor | None = None

    def _get_omega_tensor(self, f_hz: np.ndarray) -> torch.Tensor:
        if (
            self._omega_cache_hz is not None
            and self._omega_cache_t is not None
            and self._omega_cache_hz.shape == f_hz.shape
            and np.array_equal(self._omega_cache_hz, f_hz)
        ):
            return self._omega_cache_t
        omega_np = compute_omega_np(f_hz).astype(np.float32)
        omega_t = torch.from_numpy(omega_np).to(self.device)
        self._omega_cache_hz = f_hz.copy()
        self._omega_cache_t = omega_t
        return omega_t

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        x_scaled = ((x_mm - self.mean) / self.std).astype(np.float32)
        omega_t = self._get_omega_tensor(f_hz)

        with torch.no_grad():
            xt = torch.from_numpy(x_scaled).to(self.device)
            s_cm_re, s_cm_im = self.cm(xt, omega_t)
            c_res = self.res_tabm(xt).mean(dim=1).cpu().numpy().astype(np.float64)
            cm_re_np = s_cm_re.cpu().numpy().astype(np.float64)
            cm_im_np = s_cm_im.cpu().numpy().astype(np.float64)

        c_complex = c_res[:, : self.r_res] + 1j * c_res[:, self.r_res :]
        y_res = self.mu[None, :] + c_complex @ self.Vh

        n_freq = len(f_hz)
        s11 = (cm_re_np[:, 0, :] + 1j * cm_im_np[:, 0, :]) + y_res[:, :n_freq]
        s21 = (cm_re_np[:, 1, :] + 1j * cm_im_np[:, 1, :]) + y_res[:, n_freq : 2 * n_freq]
        s22 = (cm_re_np[:, 2, :] + 1j * cm_im_np[:, 2, :]) + y_res[:, 2 * n_freq :]

        s_full = ref.assemble_sparams(s11, s21, s22)
        s_passive = project_passivity_np(s_full)
        assert np.isfinite(s_passive).all(), "Predicted S-parameters contain NaN/Inf"
        return s_passive
