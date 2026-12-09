"""PCA-MLP ensemble surrogate for Case 01 (17 geometry params -> S11/S21/S22).

Inference contract:
  * input  x_mm: (B, 17) float64 in millimetres, order = ref.PARAMETER_NAMES
  * grid   f_hz: (2001,) float64 in hertz
  * output      (B, 2001, 2, 2) complex128, S12 == S21 via ref.assemble_sparams

The response is compressed with a complex PCA (128 components, basis trained
on fold_0 train only) and an ensemble of 10 residual MLPs predicts the PCA
coefficients.  The ensemble prediction is the mean over the 10 members.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device

try:  # loaded as a package by src/model_registry.py
    from .layers import ResMLP
except ImportError:  # direct script execution / debugging
    from layers import ResMLP


class Model(BaseSurrogateModel):
    author = "team"
    model_type = "neural"
    architecture = "PCA(128) + ResMLP ensemble (10)"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        resolved = resolve_device(device)
        if resolved == "numpy":
            resolved = "cpu"
        self.device = resolved
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        self.k = int(cfg["k"])

        with np.load(self.model_dir / "preproc.npz") as pre:
            self.x_mean = pre["x_mean"].astype(np.float64)
            self.x_std = pre["x_std"].astype(np.float64)
            self.pca_mean = pre["pca_mean"].astype(np.complex128)
            self.pca_vh = pre["pca_vh"].astype(np.complex128)
            if "target_scale" in pre.files:
                self.target_scale = pre["target_scale"].astype(np.float64)
            else:
                self.target_scale = np.asarray(cfg["target_scale"], dtype=np.float64)

        state_files = list(cfg.get("state_files", []))
        if not state_files:
            state_files = sorted(p.name for p in self.model_dir.glob("model_s*.pt"))
        if not state_files:
            raise FileNotFoundError(f"no weights (model_s*.pt) in {self.model_dir}")

        self.models: list[ResMLP] = []
        for name in state_files:
            net = ResMLP(
                in_dim=17,
                out_dim=2 * self.k,
                hidden=int(cfg.get("hidden", 768)),
                blocks=int(cfg.get("blocks", 4)),
                fourier=int(cfg.get("fourier", 0)),
                scale=float(cfg.get("scale", 1.0)),
                dropout=float(cfg.get("dropout", 0.0)),
            )
            state = torch.load(self.model_dir / name, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            net.to(self.device)
            net.eval()
            self.models.append(net)
        self.chunk_size = int(cfg.get("inference_chunk", 256))

    @torch.no_grad()
    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        x = np.asarray(x_mm, dtype=np.float64)
        xs = ((x - self.x_mean) / self.x_std).astype(np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(xs), self.chunk_size):
            xt = torch.from_numpy(xs[start : start + self.chunk_size]).to(self.device)
            acc = None
            for net in self.models:
                out = net(xt)
                acc = out if acc is None else acc + out
            chunks.append((acc / len(self.models)).cpu().numpy())
        scaled = np.concatenate(chunks, axis=0).astype(np.float64)

        coef = (scaled[:, : self.k] + 1j * scaled[:, self.k :]) * self.target_scale
        y = (coef @ self.pca_vh + self.pca_mean).reshape(len(x), ref.N_FREQUENCIES, 3)
        return ref.assemble_sparams(y[:, :, 0], y[:, :, 1], y[:, :, 2])
