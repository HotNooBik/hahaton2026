"""Каркас суррогатной модели для Кейса 01 (17 геометрических параметров -> S-параметры)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from ml.reference import case01_reference as ref


class SurrogateModel:
    """Интерфейс суррогатной модели Кейса 01.

    Команда может заменить метод ``predict`` на инференс обученной модели
    (PyTorch / CatBoost / MLP / RBF / и т.д.), загружаемой из ``artifacts/``.
    """

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path
        self.is_ready = False

    def predict(
        self,
        geometry_mm: np.ndarray | list[float],
        f_hz: np.ndarray | None = None,
        *,
        check_bounds: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Предсказать комплексные S-параметры формы (2001, 2, 2) по 17 размерам в мм."""
        _x = ref.validate_geometry(geometry_mm, check_bounds=check_bounds)
        _f = ref.reference_grid() if f_hz is None else ref.validate_frequency_grid(f_hz)
        raise NotImplementedError(
            "Суррогатная модель Кейса 01 ещё не подключена. "
            "Реализуйте инференс в ml/case01.py и положите веса в artifacts/."
        )
