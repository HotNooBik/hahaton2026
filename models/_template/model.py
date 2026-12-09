"""Template black-box surrogate model implementing BaseSurrogateModel."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from ml.reference import case01_reference as ref
from src.model_interface import BaseSurrogateModel, resolve_device


class Model(BaseSurrogateModel):
    """Copy this folder to models/<author>_<name>_v1/ and implement load() + predict_raw()."""

    author = "your_name"
    model_type = "neural"  # "neural" | "hybrid" | "physics"
    architecture = "MyArchitecture"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        self.device = resolve_device(device)
        # Example:
        # import torch
        # ckpt = torch.load(self.model_dir / "weights.pt", map_location=self.device, weights_only=True)
        # self.net.load_state_dict(ckpt["state_dict"])
        raise NotImplementedError("Implement load() in your model.py")

    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        # x_mm: float64 (B, 17) in mm, order = ref.PARAMETER_NAMES
        # f_hz: float64 (2001,) in Hz
        # Return complex128 (B, 2001, 2, 2) via ref.assemble_sparams(s11, s21, s22)
        raise NotImplementedError("Implement predict_raw() in your model.py")
