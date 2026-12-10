"""Frequency regions, guarded notch coupling head, reflection merge, and tail calibration helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


DB_FLOOR = 1e-7
LEFT_TZ_WINDOW_HZ = (12.68e9, 12.715e9)
RIGHT_TZ_WINDOW_HZ = (12.745e9, 12.78e9)
REFLECTION_WINDOW_HZ = (12.68e9, 12.78e9)
NOTCH_TRANSITION_HZ = 1.5e6
REFLECTION_TRANSITION_HZ = 3.0e6


@dataclass(frozen=True)
class Regions:
    f0: int
    tail: np.ndarray
    tail_side: np.ndarray
    tail_taper: np.ndarray
    center_taper: np.ndarray
    zero_windows: np.ndarray
    probes: np.ndarray
    center_probes: np.ndarray

    @classmethod
    def from_frequency(cls, frequency: np.ndarray, left_window, right_window, f0_hz: float) -> "Regions":
        left = frequency < left_window[0]
        right = frequency > right_window[1]
        tail = left | right
        distance = np.maximum(left_window[0] - frequency[tail], frequency[tail] - right_window[1])
        weight = 0.5 - 0.5 * np.cos(np.pi * np.minimum(distance / 3e6, 1.0))
        center = 0.5 + 0.5 * np.cos(np.pi * np.minimum(np.abs(frequency - f0_hz) / 6e6, 1.0))
        center_frequencies = f0_hz + 1e6 * np.array([-4, -1.5, 0, 1.5, 4])
        center_probes = np.abs(frequency[:, None] - center_frequencies).argmin(axis=0)
        zero_windows = np.zeros(len(frequency), dtype=bool)
        probes = []
        for indices, (lo, hi) in zip((np.flatnonzero(left), np.flatnonzero(right)), (left_window, right_window)):
            zero_windows |= (frequency >= lo) & (frequency <= hi)
            probes.extend(indices[np.linspace(0, len(indices) - 1, 7).astype(int)])
        if np.any(center[zero_windows]):
            raise ValueError("The center correction overlaps a transmission-zero window")
        return cls(
            int(center_probes[2]),
            tail,
            right[tail].astype(int),
            weight,
            center,
            zero_windows,
            np.asarray(probes, dtype=int),
            center_probes,
        )


class CrossCouplingOffset(nn.Module):
    """Bounded affine adjustment on the four cross-coupling entries (indices 23..26) of FastNeuroCM."""

    def __init__(self, base: nn.Module, nominal_cross) -> None:
        super().__init__()
        self.base = base
        self.adjustment = nn.Linear(17, len(nominal_cross))
        nn.init.zeros_(self.adjustment.weight)
        nn.init.zeros_(self.adjustment.bias)
        self.register_buffer(
            "bound",
            0.1 * torch.tensor([abs(link[2]) for link in nominal_cross], dtype=torch.float32),
        )

    def delta_fraction(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.adjustment(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        physical = self.base(x)
        delta = self.delta_fraction(x) * self.bound
        return torch.cat((physical[:, :23], physical[:, 23:27] + delta, physical[:, 27:]), dim=-1)


def db(magnitude: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(magnitude, DB_FLOOR))


def features(x: np.ndarray, cm: np.ndarray, hybrid: np.ndarray, regions: Regions) -> np.ndarray:
    cm_db = db(np.abs(cm[:, 1]))
    delta_db = db(np.abs(hybrid[:, 1])) - cm_db
    return np.column_stack((
        x,
        cm_db[:, regions.center_probes],
        delta_db[:, regions.center_probes],
        cm_db[:, regions.probes],
        delta_db[:, regions.probes],
    )).astype(np.float32)


def quadratic(feat: np.ndarray) -> np.ndarray:
    use = feat[:, :27].astype(np.float64)
    i, j = np.triu_indices(use.shape[1])
    return np.column_stack((np.ones(len(use)), use, use[:, i] * use[:, j]))


def window_taper(freq: np.ndarray, windows, transition_hz: float) -> np.ndarray:
    weight = np.zeros(len(freq), dtype=np.float64)
    for lo, hi in windows:
        distance = np.minimum(freq - lo, hi - freq)
        inner = np.clip(distance / transition_hz, 0.0, 1.0)
        weight += 0.5 - 0.5 * np.cos(np.pi * inner)
    return weight


def largest_sigma(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
    trace = np.abs(a) ** 2 + np.abs(d) ** 2 + 2.0 * np.abs(b) ** 2
    det = np.abs(a * d - b * b) ** 2
    return np.sqrt(0.5 * (trace + np.sqrt(np.maximum(trace**2 - 4.0 * det, 0.0))))


def merge_reflections(
    base: np.ndarray,
    replacement: np.ndarray,
    mask: np.ndarray,
    taper: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Convex reflection update for (S11, S22) with S21 held fixed and sigma_max <= 1 guaranteed."""
    a, d = base[:, 0, mask], base[:, 2, mask]
    b = base[:, 1, mask]
    da = (replacement[:, 0] - a) * taper
    dd = (replacement[:, 1] - d) * taper
    bad = largest_sigma(a + da, b, d + dd) > 1.0
    if bad.any():
        lo = np.zeros(int(bad.sum()), dtype=np.float64)
        hi = np.ones_like(lo)
        aa, bb, dd0, xa, xd = a[bad], b[bad], d[bad], da[bad], dd[bad]
        for _ in range(25):
            mid = (lo + hi) / 2.0
            accepted = largest_sigma(aa + mid * xa, bb, dd0 + mid * xd) <= 1.0
            lo = np.where(accepted, mid, lo)
            hi = np.where(accepted, hi, mid)
        da[bad] *= lo
        dd[bad] *= lo
    out = base.copy()
    out[:, 0, mask] += da
    out[:, 2, mask] += dd
    return out, int(np.count_nonzero(bad))
