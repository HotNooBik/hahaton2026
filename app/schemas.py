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
    filter_id: str | None = Field(
        default=None,
        description="Идентификатор проекта СВЧ-фильтра (по умолчанию case01_u12_ku).",
    )
    model_id: str | None = Field(
        default=None,
        description="Идентификатор модели из models/<model_id>. Если не задан — берётся лучшая модель.",
    )
    params: dict[str, float] | None = Field(
        default=None,
        description="Словарь именованных геометрических параметров в мм.",
    )
    geometry_mm: list[float] | None = Field(
        default=None,
        description="Вектор размеров в мм в порядке parameter_names фильтра.",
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
            raise ValueError("Передайте либо 'params', либо 'geometry_mm'.")
        return self

    def to_vector(self, parameter_names: tuple[str, ...] = ref.PARAMETER_NAMES) -> list[float]:
        if self.geometry_mm is not None:
            if len(self.geometry_mm) != len(parameter_names):
                raise ValueError(f"Ожидается ровно {len(parameter_names)} значений в geometry_mm.")
            return [float(v) for v in self.geometry_mm]
        assert self.params is not None
        missing = [n for n in parameter_names if n not in self.params]
        if missing:
            raise ValueError("Отсутствуют параметры в params: " + ", ".join(missing))
        return [float(self.params[name]) for name in parameter_names]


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


class CreateFilterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120, description="Название проекта СВЧ-фильтра.")
    description: str = Field(default="", max_length=600, description="Краткое описание конструкции.")
    filter_type: Literal["symmetric_u"] = Field(default="symmetric_u")
    n_cavities: int = Field(default=12, ge=4, le=20, description="Чётное количество резонаторов (4..20).")
    cross_couplings: list[list[int]] = Field(
        default_factory=list,
        description="Пары перекрёстных диафрагм [a, b], где a + b = N + 1.",
    )
    target_freq_ghz: float = Field(default=12.73, gt=0.5, le=100.0, description="Центральная частота, ГГц.")
    bandwidth_mhz: float = Field(default=100.0, gt=1.0, le=5000.0, description="Ширина полосы пропускания, МГц.")
    base_values_mm: dict[str, float] | None = Field(
        default=None,
        description="Необязательные переопределения базовых геометрических размеров в мм.",
    )


class CreateFoldFromPathRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120, description="Название фолда / контрольной выборки.")
    description: str = Field(default="", max_length=600, description="Краткое описание выборки.")
    path: str = Field(..., min_length=1, description="Путь на сервере к папке с .s2p, архиву или .npz.")
    check_bounds: bool = Field(
        default=False,
        description="Проверять допуск ±max_deviation_mm относительно базовых размеров.",
    )


class EvaluateFoldRequest(BaseModel):
    model_ids: list[str] | None = Field(
        default=None,
        description="Список ID моделей для оценки; если пусто и all_models=false — оценивается лучшая модель.",
    )
    all_models: bool = Field(
        default=False,
        description="Оценить все доступные модели данного фильтра.",
    )


class ExportParamsRequest(BaseModel):
    params: dict[str, float] = Field(
        ...,
        description="Словарь именованных геометрических параметров в мм.",
    )
    format: Literal["csv", "npz", "dataset_npz", "json", "zip"] = Field(
        default="csv",
        description="Формат экспорта параметров (или обучающего .npz вместе с предсказанными S-параметрами).",
    )
    model_id: str | None = Field(
        default=None,
        description="Необязательный ID модели для расчёта S-параметров (используется при format='dataset_npz').",
    )
    sample_id: str | None = Field(
        default=None,
        max_length=80,
        description="Необязательный идентификатор образца (sample_id).",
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
