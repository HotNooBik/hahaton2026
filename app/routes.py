"""API-эндпоинты для Кейса 01 (суррогатная модель) и Кейса 02 (извлечение M и Q_u)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ml.case01 import SurrogateModel
from ml.case02 import CouplingMatrixExtractor, matrix_to_vector29, vector29_to_matrix
from ml.reference import case01_reference as ref01
from ml.reference import case02_reference as ref02

router = APIRouter(prefix="/api", tags=["filter-api"])

surrogate_model = SurrogateModel()
cm_extractor = CouplingMatrixExtractor()


class ForwardRequest(BaseModel):
    m_vector: list[float] | None = Field(
        default=None,
        description="29 независимых элементов матрицы M (если не задано — используется номинальная матрица).",
    )
    q_u: float = Field(default=6000.0, gt=0, description="Ненагруженная добротность резонаторов Q_u > 0.")
    n_points: int = Field(default=256, ge=16, le=2001, description="Число точек частотной сетки (256 или 2001).")


class Case01PredictRequest(BaseModel):
    geometry_mm: list[float] = Field(
        ...,
        min_length=17,
        max_length=17,
        description="Вектор из 17 геометрических размеров в мм в порядке case01_reference.PARAMETER_NAMES.",
    )
    check_bounds: bool = Field(default=True, description="Проверять допуск ±0.05 мм относительно базовых значений.")


@router.get("/info")
def get_info() -> dict:
    """Базовые константы фильтра и статус готовности моделей."""
    return {
        "filter": {
            "order": 12,
            "f0_hz": ref02.F0_HZ,
            "bw_hz": ref02.BW_HZ,
            "f_min_hz": ref01.F_MIN_HZ,
            "f_max_hz": ref01.F_MAX_HZ,
        },
        "case01": {
            "ready": surrogate_model.is_ready,
            "n_parameters": len(ref01.PARAMETER_NAMES),
            "parameter_names": list(ref01.PARAMETER_NAMES),
            "base_values_mm": ref01.BASE_VALUES_MM.tolist(),
            "max_deviation_mm": ref01.MAX_DEVIATION_MM,
            "n_frequencies": ref01.N_FREQUENCIES,
        },
        "case02": {
            "ready": cm_extractor.is_ready,
            "n_matrix_params": len(ref02.POSITIONS),
            "positions_1based": [[i + 1, j + 1] for i, j in ref02.POSITIONS],
            "nominal_vector29": matrix_to_vector29(ref02.nominal_matrix()).tolist(),
        },
    }


@router.post("/case02/forward")
def case02_forward(payload: ForwardRequest) -> dict:
    """Точный прямой расчёт S-параметров по матрице связи M и добротности Q_u."""
    try:
        matrix_m = (
            ref02.nominal_matrix()
            if payload.m_vector is None
            else vector29_to_matrix(payload.m_vector)
        )
        f_hz = np.linspace(ref01.F_MIN_HZ, ref01.F_MAX_HZ, payload.n_points)
        t0 = time.perf_counter()
        s = cm_extractor.forward(f_hz, matrix_m, payload.q_u)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "n_points": payload.n_points,
        "elapsed_ms": round(elapsed_ms, 3),
        "f_hz": f_hz.tolist(),
        "s11": {"re": s[:, 0, 0].real.tolist(), "im": s[:, 0, 0].imag.tolist()},
        "s21": {"re": s[:, 1, 0].real.tolist(), "im": s[:, 1, 0].imag.tolist()},
        "s22": {"re": s[:, 1, 1].real.tolist(), "im": s[:, 1, 1].imag.tolist()},
    }


@router.post("/case01/predict")
def case01_predict(payload: Case01PredictRequest) -> dict:
    """Заготовка эндпоинта предсказания S-параметров по 17 размерам (Кейс 01)."""
    try:
        f_hz, s = surrogate_model.predict(payload.geometry_mm, check_bounds=payload.check_bounds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    return {
        "n_points": len(f_hz),
        "f_hz": f_hz.tolist(),
        "s11": {"re": s[:, 0, 0].real.tolist(), "im": s[:, 0, 0].imag.tolist()},
        "s21": {"re": s[:, 1, 0].real.tolist(), "im": s[:, 1, 0].imag.tolist()},
        "s22": {"re": s[:, 1, 1].real.tolist(), "im": s[:, 1, 1].imag.tolist()},
    }


@router.post("/case02/extract")
async def case02_extract(file: UploadFile = File(...)) -> dict:
    """Заготовка эндпоинта извлечения M и Q_u из загруженного .s2p файла (Кейс 02)."""
    suffix = Path(file.filename or "sample.s2p").suffix or ".s2p"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Загруженный .s2p файл пуст.")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(content)
        tmp.flush()
        try:
            f_hz, s_true = ref02.read_s2p(tmp.name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Не удалось прочитать .s2p: {exc}") from exc

    try:
        result = cm_extractor.extract(f_hz, s_true)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    return {
        "q_u": float(result.q_u),
        "m_vector29": matrix_to_vector29(result.matrix_m).tolist(),
        "n_points": len(f_hz),
    }
