"""Frequency regions and regression features shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


DB_FLOOR = 1e-7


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
    def from_frequency(cls, frequency, left_window, right_window, f0_hz):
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
            int(center_probes[2]), tail, right[tail].astype(int), weight, center, zero_windows,
            np.asarray(probes, dtype=int), center_probes,
        )


def db(magnitude):
    return 20.0 * np.log10(np.maximum(magnitude, DB_FLOOR))


def features(x, cm, hybrid, regions):
    cm_db = db(np.abs(cm[:, 1]))
    delta_db = db(np.abs(hybrid[:, 1])) - cm_db
    return np.column_stack((
        x,
        cm_db[:, regions.center_probes],
        delta_db[:, regions.center_probes],
        cm_db[:, regions.probes],
        delta_db[:, regions.probes],
    )).astype(np.float32)


def quadratic(features):
    use = features[:, :27].astype(np.float64)
    i, j = np.triu_indices(use.shape[1])
    return np.column_stack((np.ones(len(use)), use, use[:, i] * use[:, j]))
