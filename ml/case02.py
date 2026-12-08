"""Каркас извлечения матрицы связи M и добротности Q_u для Кейса 02."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from ml.reference import case02_reference as ref


@dataclass(slots=True)
class ExtractionResult:
    """Результат извлечения параметров эквивалентной модели."""

    matrix_m: np.ndarray        # (14, 14), float64
    q_u: float                  # > 0
    s_reconstructed: np.ndarray # (F, 2, 2), complex128


def vector29_to_matrix(values: np.ndarray | list[float]) -> np.ndarray:
    """Собрать симметричную матрицу связи 14x14 из 29 независимых элементов (порядок POSITIONS)."""
    vec = np.asarray(values, dtype=np.float64)
    if vec.shape != (29,):
        raise ValueError("Ожидается вектор из 29 независимых элементов матрицы M")
    m = np.zeros((14, 14), dtype=np.float64)
    for (i, j), val in zip(ref.POSITIONS, vec):
        m[i, j] = m[j, i] = float(val)
    return m


def matrix_to_vector29(matrix_m: np.ndarray) -> np.ndarray:
    """Извлечь 29 независимых элементов матрицы M в стандартном порядке POSITIONS."""
    m = np.asarray(matrix_m, dtype=np.float64)
    return np.array([m[i, j] for i, j in ref.POSITIONS], dtype=np.float64)


class CouplingMatrixExtractor:
    """Интерфейс алгоритма извлечения M и Q_u (Кейс 02).

    Команда может реализовать здесь CNN + локальное уточнение по ``forward_s``,
    численную оптимизацию или гибридный пайплайн.
    """

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path
        self.is_ready = False

    def forward(
        self,
        f_hz: np.ndarray,
        matrix_m: np.ndarray,
        q_u: float,
    ) -> np.ndarray:
        """Прямой физический расчёт S-параметров по M и Q_u."""
        return ref.forward_s(f_hz, matrix_m, q_u)

    def extract(self, f_hz: np.ndarray, s_params: np.ndarray) -> ExtractionResult:
        """Извлечь M (14x14) и Q_u по комплексным S-параметрам формы (F, 2, 2)."""
        raise NotImplementedError(
            "Алгоритм извлечения Кейса 02 ещё не подключён. "
            "Реализуйте extract() в ml/case02.py и положите веса в artifacts/."
        )
