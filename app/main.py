"""FastAPI-приложение для Кейса 01: мульти-модельный 3D/2D симулятор и лидерборд команды."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np

from app.config import (
    ALLOW_TEST_EVAL,
    ARTIFACTS_DIR,
    FOLD0_DIR,
    FRONTEND_DIST_DIR,
    MODELS_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
)
from app.schemas import ParameterMeta, PredictRequest, PredictResponse
from ml.reference import case01_reference as ref
from src.inference import phase_deg_with_breaks, to_db_clipped
from src.model_registry import ModelRegistry

PARAMETER_METADATA_DEFS: dict[str, tuple[str, str, str]] = {
    "cavity_l1": ("Длина полости 1 (и 12)", "cavities", "Длины полостей (6)"),
    "cavity_l2": ("Длина полости 2 (и 11)", "cavities", "Длины полостей (6)"),
    "cavity_l3": ("Длина полости 3 (и 10)", "cavities", "Длины полостей (6)"),
    "cavity_l4": ("Длина полости 4 (и 9)", "cavities", "Длины полостей (6)"),
    "cavity_l5": ("Длина полости 5 (и 8)", "cavities", "Длины полостей (6)"),
    "cavity_l6": ("Длина полости 6 (и 7)", "cavities", "Длины полостей (6)"),
    "iris_h01": ("Высота входной/выходной диафрагмы (0–1, 12–0)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h12": ("Высота диафрагмы связи 1–2 (и 11–12)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h23": ("Высота диафрагмы связи 2–3 (и 10–11)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h34": ("Высота диафрагмы связи 3–4 (и 9–10)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h45": ("Высота диафрагмы связи 4–5 (и 8–9)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h56": ("Высота диафрагмы связи 5–6 (и 7–8)", "main_irises", "Основные диафрагмы (7)"),
    "iris_h67": ("Высота диафрагмы торцевой связи 6–7", "main_irises", "Основные диафрагмы (7)"),
    "iris_h211": ("Высота перекрёстной диафрагмы 2–11", "cross_irises", "Перекрёстные диафрагмы (4)"),
    "iris_h310": ("Высота перекрёстной диафрагмы 3–10", "cross_irises", "Перекрёстные диафрагмы (4)"),
    "iris_h49": ("Высота перекрёстной диафрагмы 4–9", "cross_irises", "Перекрёстные диафрагмы (4)"),
    "iris_h58": ("Высота перекрёстной диафрагмы 5–8", "cross_irises", "Перекрёстные диафрагмы (4)"),
}


def build_parameter_metas() -> list[dict]:
    metas = []
    for name, base_val in zip(ref.PARAMETER_NAMES, ref.BASE_VALUES_MM):
        label_ru, group, group_label_ru = PARAMETER_METADATA_DEFS[name]
        base = float(base_val)
        metas.append(
            ParameterMeta(
                name=name,
                label_ru=label_ru,
                group=group,  # type: ignore[arg-type]
                group_label_ru=group_label_ru,
                base_mm=round(base, 6),
                min_mm=round(base - ref.MAX_DEVIATION_MM, 6),
                max_mm=round(base + ref.MAX_DEVIATION_MM, 6),
                step_mm=0.0005,
            ).model_dump()
        )
    return metas


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = ModelRegistry(models_dir=MODELS_DIR)
    best_id = registry.get_best_model_id()
    best_model = registry.get_model(best_id)
    best_model.predict(ref.BASE_VALUES_MM)  # Warmup kernels once at startup

    svd_audit_path = FOLD0_DIR / "svd_audit.json"
    svd_audit = json.loads(svd_audit_path.read_text(encoding="utf-8")) if svd_audit_path.exists() else None

    splits = json.loads((ARTIFACTS_DIR / "splits.json").read_text(encoding="utf-8"))
    val_idx = np.asarray(splits["folds"]["fold_0"]["val"], dtype=np.int64)
    with np.load(ARTIFACTS_DIR / "dataset.npz") as ds:
        f_hz = ds["f_hz"].astype(np.float64)
        X_val = ds["X"][val_idx].astype(np.float64)
        S_val = ds["S"][val_idx]
        val_filenames = [str(x) for x in ds["filenames"][val_idx]]

    app.state.registry = registry
    app.state.svd_audit = svd_audit
    app.state.param_metas = build_parameter_metas()
    app.state.f_hz = f_hz
    app.state.f_ghz = (f_hz / 1e9).tolist()
    app.state.val_data = {
        "f_hz": f_hz,
        "f_ghz": app.state.f_ghz,
        "X": X_val,
        "S_true": S_val,
        "filenames": val_filenames,
    }
    yield


app = FastAPI(
    title="Ku-Band СВЧ-фильтр — Кейс 01 (ИФ СО РАН)",
    description="Мульти-модельный 3D/2D симулятор и командный лидерборд суррогатных моделей.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST_DIR / "assets"), name="spa-assets")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _resolve_model_id(registry: ModelRegistry, model_id: str | None) -> str:
    registry.sync()
    if model_id is None or not model_id.strip():
        return registry.get_best_model_id()
    if not registry.has_model(model_id):
        registry.sync(force=True)
    if not registry.has_model(model_id):
        raise HTTPException(status_code=404, detail=f"Модель '{model_id}' не найдена в реестре models/.")
    return model_id


@app.get("/health", tags=["system"])
def health(request: Request) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    best_id = registry.get_best_model_id()
    best_model = registry.get_model(best_id)
    return {
        "status": "ok",
        "model": best_id,
        "best_model_id": best_id,
        "arch": best_model.architecture,
        "device": best_model.device,
        "models_count": len(registry.list_models()),
        "models_version": registry.version,
        "allow_test_eval": ALLOW_TEST_EVAL,
    }


@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> FileResponse:
    icon_path = FRONTEND_DIST_DIR / "favicon.svg"
    if not icon_path.is_file():
        raise HTTPException(status_code=404, detail="favicon.svg not found")
    return FileResponse(icon_path, media_type="image/svg+xml")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def simulator_page(request: Request) -> Response:
    spa_index = FRONTEND_DIST_DIR / "index.html"
    if spa_index.is_file():
        return FileResponse(spa_index)
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    best_id = registry.get_best_model_id()
    best_entry = registry.get_entry(best_id)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "active_page": "simulator",
            "model_name": best_entry["display_name"],
            "verdict": best_entry["verdict"]["status"],
        },
    )


@app.get("/results", response_class=HTMLResponse, include_in_schema=False)
def results_page(request: Request) -> Response:
    spa_index = FRONTEND_DIST_DIR / "index.html"
    if spa_index.is_file():
        return FileResponse(spa_index)
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    best_id = registry.get_best_model_id()
    best_entry = registry.get_entry(best_id)
    return templates.TemplateResponse(
        request=request,
        name="results.html",
        context={
            "active_page": "results",
            "allow_test_eval": ALLOW_TEST_EVAL,
            "verdict": best_entry["verdict"]["status"],
        },
    )


@app.get("/api/models", tags=["models"])
def list_models(request: Request) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    return {
        "version": registry.version,
        "best_model_id": registry.get_best_model_id(),
        "models": registry.list_models(),
    }


@app.post("/api/models/reload", tags=["models"])
def reload_models(request: Request) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    models = registry.reload()
    best_id = registry.get_best_model_id() if models else None
    return {
        "status": "ok",
        "version": registry.version,
        "count": len(models),
        "best_model_id": best_id,
        "models": models,
    }


@app.get("/api/config", tags=["case01"])
def get_config(request: Request) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    best_id = registry.get_best_model_id()
    best_entry = registry.get_entry(best_id)
    return {
        "n_parameters": len(ref.PARAMETER_NAMES),
        "parameter_names": list(ref.PARAMETER_NAMES),
        "parameters": request.app.state.param_metas,
        "max_deviation_mm": ref.MAX_DEVIATION_MM,
        "f_min_hz": ref.F_MIN_HZ,
        "f_max_hz": ref.F_MAX_HZ,
        "f0_ghz": 12.73,
        "n_frequencies": ref.N_FREQUENCIES,
        "f_ghz": request.app.state.f_ghz,
        "allow_test_eval": ALLOW_TEST_EVAL,
        "default_model_id": best_id,
        "models_version": registry.version,
        "models": registry.list_models(),
        "model": {
            "id": best_id,
            "name": best_entry["display_name"],
            "arch": best_entry["architecture"],
        },
    }


@app.post("/api/predict", response_model=PredictResponse, tags=["case01"])
def predict(request: Request, payload: PredictRequest) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    mid = _resolve_model_id(registry, payload.model_id)
    try:
        model = registry.get_model(mid)
        vec = payload.to_vector()
        return model.predict_detailed(vec, check_bounds=payload.check_bounds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка модели '{mid}': {exc}") from exc


@app.get("/api/training-summary", tags=["case01"])
def get_training_summary(
    request: Request,
    model_id: str | None = Query(default=None),
) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    mid = _resolve_model_id(registry, model_id)
    selected_entry = registry.get_entry(mid)

    diag = None
    if selected_entry["is_evaluated"]:
        diag = registry.get_diagnostics(mid)

    histories = {}
    for entry in registry.list_models():
        if entry["has_history"]:
            hist = registry.get_history(entry["model_id"])
            if hist:
                histories[entry["model_id"]] = hist

    return {
        "best_model_id": registry.get_best_model_id(),
        "selected_model_id": mid,
        "selected_model": selected_entry,
        "model_card_md": registry.get_model_card(mid),
        "models_version": registry.version,
        "models": registry.list_models(),
        "svd_audit": request.app.state.svd_audit,
        "histories": histories,
        "physics_checks": diag["physics_checks"] if diag else {},
        "verdict": selected_entry["verdict"],
    }


def _check_split_access(split: str) -> None:
    if split == "internal_test":
        if not ALLOW_TEST_EVAL:
            raise HTTPException(
                status_code=403,
                detail="Выборка internal_test заблокирована на День 1 (ALLOW_TEST_EVAL=false).",
            )
        raise HTTPException(
            status_code=501,
            detail="Оценка на internal_test перенесена на День 2.",
        )
    if split != "val":
        raise HTTPException(status_code=400, detail=f"Неизвестный split: {split}")


@app.get("/api/eval/samples", tags=["case01"])
def get_eval_samples(
    request: Request,
    model_id: str | None = Query(default=None),
    split: Literal["val", "internal_test"] = Query(default="val"),
    category: Literal["all", "best", "worst", "high_target_db_diff", "tz_mismatch"] = Query(default="all"),
    limit: int = Query(default=50, ge=1, le=1000),
    q: str = Query(default="", description="Поиск по sample_id или имени файла"),
) -> dict[str, object]:
    _check_split_access(split)
    registry: ModelRegistry = request.app.state.registry
    mid = _resolve_model_id(registry, model_id)
    try:
        diag = registry.get_diagnostics(mid)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if category == "all":
        items = diag["samples"]
    else:
        items = diag["top_lists"][category]

    query_str = q.strip().lower()
    if query_str:
        base_pool = diag["samples"] if category == "all" else items
        items = [
            row
            for row in base_pool
            if query_str in str(row["sample_id"]) or query_str in row["filename"].lower()
        ]

    slim_items = [
        {
            "sample_id": r["sample_id"],
            "dataset_idx": r["dataset_idx"],
            "filename": Path(r["filename"]).name,
            "full_path": r["filename"],
            "sse": r["sse"],
            "mae_mag": r["mae_mag"],
            "target_freq_db_diff": r["target_freq_db_diff"],
            "passband_max_db_diff": r["passband_max_db_diff"],
            "tz_count_diff": r["tz_count_diff"],
            "tz_mismatch_mhz": r["tz_mismatch_mhz"],
            "tz_depth_diff_db": r["tz_depth_diff_db"],
        }
        for r in items[:limit]
    ]

    return {
        "model_id": mid,
        "split": split,
        "category": category,
        "total_in_split": diag["n_samples"],
        "returned": len(slim_items),
        "items": slim_items,
        "histograms": diag["histograms"],
    }


@app.get("/api/eval/sample/{sample_id}", tags=["case01"])
def get_eval_sample_detail(
    request: Request,
    sample_id: int,
    model_id: str | None = Query(default=None),
    split: Literal["val", "internal_test"] = Query(default="val"),
) -> dict[str, object]:
    _check_split_access(split)
    registry: ModelRegistry = request.app.state.registry
    mid = _resolve_model_id(registry, model_id)
    val_data = request.app.state.val_data
    n = len(val_data["filenames"])
    if sample_id < 0 or sample_id >= n:
        raise HTTPException(status_code=404, detail=f"sample_id={sample_id} вне диапазона [0, {n - 1}]")

    try:
        diag = registry.get_diagnostics(mid)
        s_pred_all = registry.get_val_predictions(mid)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    row = diag["samples"][sample_id]
    x_vec = val_data["X"][sample_id]
    s_true = val_data["S_true"][sample_id]
    s_pred = s_pred_all[sample_id]

    params_dict = {
        name: round(float(val), 6)
        for name, val in zip(ref.PARAMETER_NAMES, x_vec)
    }

    err_s11 = np.abs(s_pred[:, 0, 0] - s_true[:, 0, 0])
    err_s21 = np.abs(s_pred[:, 1, 0] - s_true[:, 1, 0])
    err_s22 = np.abs(s_pred[:, 1, 1] - s_true[:, 1, 1])
    err_rms = np.sqrt((err_s11**2 + err_s21**2 + err_s22**2) / 3.0)

    return {
        "model_id": mid,
        "split": split,
        "sample_id": sample_id,
        "dataset_idx": row["dataset_idx"],
        "filename": val_data["filenames"][sample_id],
        "metrics": {
            "sse": row["sse"],
            "mae_mag": row["mae_mag"],
            "target_freq_db_diff": row["target_freq_db_diff"],
            "passband_max_db_diff": row["passband_max_db_diff"],
            "tz_count_diff": row["tz_count_diff"],
            "tz_mismatch_mhz": row["tz_mismatch_mhz"],
            "tz_depth_diff_db": row["tz_depth_diff_db"],
        },
        "params": params_dict,
        "geometry_mm": [round(float(v), 6) for v in x_vec],
        "f_ghz": val_data["f_ghz"],
        "f0_ghz": 12.73,
        "true": {
            "s11_db": to_db_clipped(s_true[:, 0, 0]).tolist(),
            "s21_db": to_db_clipped(s_true[:, 1, 0]).tolist(),
            "s22_db": to_db_clipped(s_true[:, 1, 1]).tolist(),
            "s11_phase_deg": phase_deg_with_breaks(s_true[:, 0, 0]),
            "s21_phase_deg": phase_deg_with_breaks(s_true[:, 1, 0]),
            "s22_phase_deg": phase_deg_with_breaks(s_true[:, 1, 1]),
            "transmission_zeros": row["tz_true"],
        },
        "pred": {
            "s11_db": to_db_clipped(s_pred[:, 0, 0]).tolist(),
            "s21_db": to_db_clipped(s_pred[:, 1, 0]).tolist(),
            "s22_db": to_db_clipped(s_pred[:, 1, 1]).tolist(),
            "s11_phase_deg": phase_deg_with_breaks(s_pred[:, 0, 0]),
            "s21_phase_deg": phase_deg_with_breaks(s_pred[:, 1, 0]),
            "s22_phase_deg": phase_deg_with_breaks(s_pred[:, 1, 1]),
            "transmission_zeros": row["tz_pred"],
        },
        "complex_error": {
            "s11": err_s11.tolist(),
            "s21": err_s21.tolist(),
            "s22": err_s22.tolist(),
            "rms": err_rms.tolist(),
        },
    }
