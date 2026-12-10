"""Pydantic-схемы API для Кейса 01 (17 геометрических параметров и S-параметры)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ml.reference import case01_reference as ref


class ParameterMeta(BaseModel):
    name: str
    label_ru: str
    group: Literal["cavities", "main_irises", "cross_irises"]
    group_label_ru: str
    base_mm: float
    min_mm: float
    max_mm: float
    step_mm: float = 0.0005


class PredictRequest(BaseModel):
    model_id: str | None = Field(
        default=None,
        description="Идентификатор модели из models/<model_id>. Если не задан — берётся лучшая модель.",
    )
    params: dict[str, float] | None = Field(
        default=None,
        description="Словарь из 17 именованных геометрических параметров в мм.",
    )
    geometry_mm: list[float] | None = Field(
        default=None,
        description="Вектор из 17 размеров в мм в порядке case01_reference.PARAMETER_NAMES.",
    )
    check_bounds: bool = Field(
        default=True,
        description="Проверять допуск ±0.05 мм относительно базовых значений.",
    )
    compact: bool = Field(
        default=False,
        description="Компактный ответ для живого UI: без f_ghz и *_mag, с округлением кривых.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "PredictRequest":
        if self.params is None and self.geometry_mm is None:
            raise ValueError("Передайте либо 'params' (dict из 17 полей), либо 'geometry_mm' (список из 17 чисел).")
        if self.geometry_mm is not None and len(self.geometry_mm) != len(ref.PARAMETER_NAMES):
            raise ValueError(f"Ожидается ровно {len(ref.PARAMETER_NAMES)} значений в geometry_mm.")
        if self.params is not None:
            missing = [n for n in ref.PARAMETER_NAMES if n not in self.params]
            if missing:
                raise ValueError("Отсутствуют параметры в params: " + ", ".join(missing))
        return self

    def to_vector(self) -> list[float]:
        if self.geometry_mm is not None:
            return [float(v) for v in self.geometry_mm]
        assert self.params is not None
        return [float(self.params[name]) for name in ref.PARAMETER_NAMES]


class PredictSweepRequest(PredictRequest):
    compare_model_id: str | None = Field(
        default=None,
        description="Необязательная вторая модель для фонового прогрева в режиме сравнения.",
    )
    param_name: str = Field(
        ...,
        description="Имя геометрического параметра, по всему диапазону которого выполняется sweep.",
    )
    step_mm: float = Field(default=0.0005, gt=0.0)
    radius_steps: int | None = Field(default=None, ge=1, le=400)


class FavoriteModelRequest(BaseModel):
    model_id: str | None = Field(
        default=None,
        description="ID избранной модели по умолчанию, либо null для сброса к лучшей по R².",
    )


class TransmissionZeroPoint(BaseModel):
    freq_ghz: float
    depth_db: float
    index: int


class PredictResponse(BaseModel):
    f_ghz: list[float]
    s11_db: list[float]
    s21_db: list[float]
    s22_db: list[float]
    s11_phase_deg: list[float | None]
    s21_phase_deg: list[float | None]
    s22_phase_deg: list[float | None]
    s11_mag: list[float]
    s21_mag: list[float]
    s22_mag: list[float]
    inference_ms: float
    max_sigma_max: float
    is_passive: bool
    s21_f0_db: float
    f0_ghz: float
    transmission_zeros: dict[str, list[TransmissionZeroPoint]]
    model_name: str
    model_id: str
    model_display_name: str
    model_arch: str
