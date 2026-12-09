"""Каркас суррогатной модели для Кейса 01 (17 геометрических параметров -> S-параметры)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from ml.reference import case01_reference as ref


class SurrogateModel:
    """Интерфейс суррогатной модели Кейса 01 (обёртка вокруг src.inference.FilterSurrogatePredictor)."""

    def __init__(self, weights_path: Path | None = None) -> None:
        self.weights_path = weights_path
        self._predictor = None
        self.is_ready = False
        self._try_load()

    def _try_load(self) -> None:
        manifest = Path(__file__).resolve().parent.parent / "artifacts" / "fold0" / "best_model_manifest.json"
        if manifest.exists():
            from src.inference import FilterSurrogatePredictor

            self._predictor = FilterSurrogatePredictor()
            self.is_ready = True

    def predict(
        self,
        geometry_mm: np.ndarray | list[float],
        f_hz: np.ndarray | None = None,
        *,
        check_bounds: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Предсказать комплексные S-параметры формы (2001, 2, 2) или (B, 2001, 2, 2)."""
        x_val = ref.validate_geometry(geometry_mm, check_bounds=check_bounds)
        f = ref.reference_grid() if f_hz is None else ref.validate_frequency_grid(f_hz)
        if self._predictor is None:
            raise NotImplementedError(
                "Суррогатная модель Кейса 01 ещё не обучена: отсутствует artifacts/fold0/best_model_manifest.json."
            )
        s = self._predictor.predict(x_val, check_bounds=check_bounds)
        if x_val.ndim == 1:
            return f, s[0]
        return f, s
