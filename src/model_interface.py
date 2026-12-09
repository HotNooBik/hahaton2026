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

    def _sync_cuda(self) -> None:
        if self.device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except ImportError:
                pass

    def _run_timed_single(
        self,
        x_mm: np.ndarray | list[float],
        *,
        check_bounds: bool = True,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        s = self.predict(x_mm, check_bounds=check_bounds)
        self._sync_cuda()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        s0 = s[0]
        s11 = s0[:, 0, 0]
        s21 = s0[:, 1, 0]
        s22 = s0[:, 1, 1]
        return s, elapsed_ms, s11, s21, s22, to_db_clipped(s11), to_db_clipped(s21), to_db_clipped(s22)

    @staticmethod
    def _break_indices(deg: np.ndarray) -> list[int]:
        if len(deg) == 0:
            return []
        return (np.flatnonzero(np.abs(np.diff(deg)) > 180.0) + 1).tolist()

    def _build_binary_item(
        self,
        *,
        s11_db: np.ndarray,
        s21_db: np.ndarray,
        s11_deg: np.ndarray,
        s21_deg: np.ndarray,
        s22_deg: np.ndarray,
        max_smax: float,
        elapsed_ms: float,
        payload_bytes: bytes,
    ) -> tuple[dict, bytes]:
        _ = s11_db  # part of payload_bytes; kept in signature for clarity
        tz = extract_transmission_zeros(self.f_hz, s21_db)
        meta = {
            "n_freq": len(self.f_ghz),
            "inference_ms": round(elapsed_ms, 3),
            "max_sigma_max": round(float(max_smax), 6),
            "is_passive": bool(max_smax <= 1.005),
            "s21_f0_db": round(float(s21_db[self.f0_idx]), 4),
            "f0_ghz": round(float(self.f_ghz[self.f0_idx]), 6),
            "transmission_zeros": tz,
            "phase_breaks": {
                "s11": self._break_indices(s11_deg),
                "s21": self._break_indices(s21_deg),
                "s22": self._break_indices(s22_deg),
            },
            "model_id": self.model_id,
            "model_display_name": self.display_name,
            "model_arch": self.architecture,
        }
        return meta, payload_bytes

    def predict_detailed(
        self,
        x_mm: np.ndarray | list[float],
        *,
        check_bounds: bool = True,
        compact: bool = False,
    ) -> dict:
        """Run single-sample prediction and format curves/metrics for the FastAPI UI."""
        s, elapsed_ms, s11, s21, s22, s11_db, s21_db, s22_db = self._run_timed_single(
            x_mm, check_bounds=check_bounds
        )
        tz = extract_transmission_zeros(self.f_hz, s21_db)
        max_smax = max_sigma_max_np(s)

        if compact:
            return {
                "f_ghz": [],
                "s11_db": np.round(s11_db, 3).tolist(),
                "s21_db": np.round(s21_db, 3).tolist(),
                "s22_db": np.round(s22_db, 3).tolist(),
                "s11_phase_deg": phase_deg_with_breaks(s11, decimals=2),
                "s21_phase_deg": phase_deg_with_breaks(s21, decimals=2),
                "s22_phase_deg": phase_deg_with_breaks(s22, decimals=2),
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

    def predict_binary_parts(
        self,
        x_mm: np.ndarray | list[float],
        *,
        check_bounds: bool = True,
    ) -> tuple[dict, bytes]:
        """Run single-sample prediction and return (metadata_dict, float32_curves_bytes)."""
        s, elapsed_ms, s11, s21, s22, s11_db, s21_db, s22_db = self._run_timed_single(
            x_mm, check_bounds=check_bounds
        )
        s11_deg = np.angle(s11, deg=True)
        s21_deg = np.angle(s21, deg=True)
        s22_deg = np.angle(s22, deg=True)
        max_smax = max_sigma_max_np(s)

        payload_bytes = np.ascontiguousarray(
            np.stack([s11_db, s21_db, s22_db, s11_deg, s21_deg, s22_deg]),
            dtype="<f4",
        ).tobytes()

        return self._build_binary_item(
            s11_db=s11_db,
            s21_db=s21_db,
            s11_deg=s11_deg,
            s21_deg=s21_deg,
            s22_deg=s22_deg,
            max_smax=max_smax,
            elapsed_ms=elapsed_ms,
            payload_bytes=payload_bytes,
        )

    def predict_binary_batch(
        self,
        x_batch_mm: np.ndarray | list[list[float]],
        *,
        check_bounds: bool = True,
    ) -> list[tuple[dict, bytes]]:
        """Run batched prediction `(B, 17)` and return per-sample `(metadata_dict, float32_curves_bytes)`."""
        arr = np.asarray(x_batch_mm, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return []

        t0 = time.perf_counter()
        s = self.predict(arr, check_bounds=check_bounds)
        self._sync_cuda()
        total_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_elapsed_ms / float(arr.shape[0])

        s11 = s[:, :, 0, 0]
        s21 = s[:, :, 1, 0]
        s22 = s[:, :, 1, 1]
        s11_db = to_db_clipped(s11)
        s21_db = to_db_clipped(s21)
        s22_db = to_db_clipped(s22)
        s11_deg = np.angle(s11, deg=True)
        s21_deg = np.angle(s21, deg=True)
        s22_deg = np.angle(s22, deg=True)

        frob2 = np.abs(s11) ** 2 + 2.0 * np.abs(s21) ** 2 + np.abs(s22) ** 2
        det = s11 * s22 - s21 * s21
        disc = np.maximum(frob2 * frob2 - 4.0 * (np.abs(det) ** 2), 0.0)
        smax = np.sqrt(0.5 * (frob2 + np.sqrt(disc)))
        max_smax_per = np.max(smax, axis=1)

        stacked = np.ascontiguousarray(
            np.stack([s11_db, s21_db, s22_db, s11_deg, s21_deg, s22_deg], axis=1),
            dtype="<f4",
        )

        out: list[tuple[dict, bytes]] = []
        for i in range(arr.shape[0]):
            out.append(
                self._build_binary_item(
                    s11_db=s11_db[i],
                    s21_db=s21_db[i],
                    s11_deg=s11_deg[i],
                    s21_deg=s21_deg[i],
                    s22_deg=s22_deg[i],
                    max_smax=float(max_smax_per[i]),
                    elapsed_ms=per_item_ms,
                    payload_bytes=stacked[i].tobytes(),
                )
            )
        return out
