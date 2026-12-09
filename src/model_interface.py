"""Unified black-box surrogate model interface for Case 01."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import time

import numpy as np

from ml.reference import case01_reference as ref
from src.inference import (
    TARGET_F0_HZ,
    extract_transmission_zeros,
    max_sigma_max_np,
    phase_deg_with_breaks,
    to_db_clipped,
)


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto' to 'cuda' when available, otherwise 'cpu'."""
    if device == "numpy":
        return "numpy"
    if device in ("auto", "cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"


class BaseSurrogateModel(ABC):
    """Abstract base contract that every team model in models/<id>/model.py must implement."""

    model_id: str = "unnamed"
    display_name: str = "Unnamed Model"
    author: str = "unknown"
    model_type: str = "neural"
    architecture: str = "custom"

    def __init__(self) -> None:
        self.model_dir: Path | None = None
        self.device: str = "cpu"
        self.is_loaded: bool = False
        self.f_hz: np.ndarray = ref.reference_grid()
        self.f_ghz: np.ndarray = self.f_hz / 1e9
        self.f0_idx: int = int(np.argmin(np.abs(self.f_hz - TARGET_F0_HZ)))

    @abstractmethod
    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Load weights, scalers, and assets from model_dir once."""

    @abstractmethod
    def predict_raw(self, x_mm: np.ndarray, f_hz: np.ndarray) -> np.ndarray:
        """Predict complex S-parameters (B, 2001, 2, 2) for (B, 17) float64 input in mm."""

    def predict(
        self,
        x_mm: np.ndarray | list[float],
        f_hz: np.ndarray | None = None,
        *,
        check_bounds: bool = True,
    ) -> np.ndarray:
        """Validate inputs, run model inference, and enforce Case 01 output invariants."""
        if not self.is_loaded:
            raise RuntimeError(f"Model '{self.model_id}' is not loaded; call load() first.")

        x_val = ref.validate_geometry(x_mm, check_bounds=check_bounds)
        if x_val.ndim == 1:
            x_val = x_val.reshape(1, 17)

        grid = self.f_hz if f_hz is None else ref.validate_frequency_grid(f_hz)
        raw = self.predict_raw(x_val.astype(np.float64, copy=False), grid)
        s = np.asarray(raw, dtype=np.complex128)

        expected_shape = (x_val.shape[0], ref.N_FREQUENCIES, 2, 2)
        if s.shape != expected_shape:
            raise ValueError(f"{self.model_id}: expected shape {expected_shape}, got {s.shape}")
        if not np.isfinite(s).all():
            raise ValueError(f"{self.model_id}: NaN or Inf detected in predicted S-parameters")
        if not np.allclose(s[:, :, 0, 1], s[:, :, 1, 0], rtol=0.0, atol=1e-12):
            raise ValueError(f"{self.model_id}: reciprocity violated (S12 != S21)")
        return s

    def predict_detailed(
        self,
        x_mm: np.ndarray | list[float],
        *,
        check_bounds: bool = True,
    ) -> dict:
        """Run single-sample prediction and format curves/metrics for the FastAPI UI."""
        t0 = time.perf_counter()
        s = self.predict(x_mm, check_bounds=check_bounds)
        if self.device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except ImportError:
                pass
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        s0 = s[0]
        s11 = s0[:, 0, 0]
        s21 = s0[:, 1, 0]
        s22 = s0[:, 1, 1]

        s11_db = to_db_clipped(s11)
        s21_db = to_db_clipped(s21)
        s22_db = to_db_clipped(s22)

        tz = extract_transmission_zeros(self.f_hz, s21_db)
        max_smax = max_sigma_max_np(s)

        return {
            "f_ghz": self.f_ghz.tolist(),
            "s11_db": s11_db.tolist(),
            "s21_db": s21_db.tolist(),
            "s22_db": s22_db.tolist(),
            "s11_phase_deg": phase_deg_with_breaks(s11),
            "s21_phase_deg": phase_deg_with_breaks(s21),
            "s22_phase_deg": phase_deg_with_breaks(s22),
            "s11_mag": np.abs(s11).tolist(),
            "s21_mag": np.abs(s21).tolist(),
            "s22_mag": np.abs(s22).tolist(),
            "inference_ms": round(elapsed_ms, 3),
            "max_sigma_max": round(max_smax, 6),
            "is_passive": bool(max_smax <= 1.005),
            "s21_f0_db": round(float(s21_db[self.f0_idx]), 4),
            "f0_ghz": round(float(self.f_ghz[self.f0_idx]), 6),
            "transmission_zeros": tz,
            "model_name": self.model_id,
            "model_id": self.model_id,
            "model_display_name": self.display_name,
            "model_arch": self.architecture,
        }
