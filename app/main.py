"""FastAPI-приложение для Кейса 01: мульти-модельный 3D/2D симулятор и лидерборд команды."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import csv
import io
import json
from pathlib import Path
import re
import struct
import threading
from typing import Literal
import zipfile

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np

from starlette.background import BackgroundTask

from app.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    FOLD0_DIR,
    FRONTEND_DIST_DIR,
    MAX_LOADED_MODELS,
    MAX_PRED_CACHE,
    MODELS_DIR,
    PREDICT_CACHE_MAX_MB,
    PREDICT_CACHE_SIZE,
    PROJECT_ROOT,
    PROJECTS_DIR,
    STATIC_DIR,
    TEMPLATES_DIR,
)
from app.schemas import (
    CreateFilterRequest,
    CreateFoldFromPathRequest,
    EvaluateFoldRequest,
    ExportParamsRequest,
    FavoriteModelRequest,
    PredictRequest,
    PredictResponse,
    PredictSweepRequest,
)
from ml.reference import case01_reference as ref
from src.case_exporter import build_fold_results_zip, build_model_submission_zip
from src.fold_manager import BUILTIN_VAL_FOLD_ID, FoldManager
from src.inference import phase_deg_with_breaks, to_db_clipped
from src.model_registry import ModelRegistry
from src.prediction_cache import PredictionCache, make_params_key
from src.project_registry import DEFAULT_FILTER_ID, FilterProject, ProjectManager


@asynccontextmanager
async def lifespan(app: FastAPI):
    pm = ProjectManager(
        projects_dir=PROJECTS_DIR,
        builtin_models_dir=MODELS_DIR,
        artifacts_dir=ARTIFACTS_DIR,
        fold0_dir=FOLD0_DIR,
        max_loaded_models=MAX_LOADED_MODELS,
        max_pred_cache=MAX_PRED_CACHE,
    )
    fm = FoldManager(
        projects_dir=PROJECTS_DIR,
        project_root=PROJECT_ROOT,
        allowed_roots=[PROJECT_ROOT, DATA_DIR, PROJECTS_DIR, ARTIFACTS_DIR],
    )
    default_proj = pm.get_filter(DEFAULT_FILTER_ID)

    app.state.project_manager = pm
    app.state.fold_manager = fm
    app.state.registry = default_proj.registry
    app.state.predict_cache = PredictionCache(
        max_entries=PREDICT_CACHE_SIZE,
        max_bytes=PREDICT_CACHE_MAX_MB * 1024 * 1024,
    )
    app.state.http_sweep_cancel = None
    app.state.svd_audit = default_proj.svd_audit
    app.state.param_metas = default_proj.parameter_metas
    app.state.f_hz = default_proj.f_hz
    app.state.f_ghz = default_proj.f_ghz
    app.state.val_data = default_proj.val_data
    yield


app = FastAPI(
    title="Ku-Band СВЧ-фильтр — Кейс 01 (ИФ СО РАН)",
    description="Мульти-модельный 3D/2D симулятор и командный лидерборд суррогатных моделей.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=1)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST_DIR / "assets"), name="spa-assets")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _resolve_project(app_state: object, filter_id: str | None = None) -> FilterProject:
    pm: ProjectManager = app_state.project_manager  # type: ignore[attr-defined]
    try:
        return pm.get_filter(filter_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Проект фильтра '{filter_id}' не найден.") from exc


def _resolve_model_id_optional(registry: ModelRegistry, model_id: str | None) -> str | None:
    registry.sync()
    if model_id is None or not model_id.strip():
        return registry.get_best_model_id_or_none()
    if not registry.has_model(model_id):
        registry.sync(force=True)
    if not registry.has_model(model_id):
        raise HTTPException(status_code=404, detail=f"Модель '{model_id}' не найдена в реестре фильтра.")
    return model_id


def _resolve_model_id(registry: ModelRegistry, model_id: str | None) -> str:
    mid = _resolve_model_id_optional(registry, model_id)
    if mid is None:
        raise HTTPException(
            status_code=404,
            detail="Для данного фильтра ещё не добавлено ни одной суррогатной модели.",
        )
    return mid


@app.get("/health", tags=["system"])
def health(request: Request) -> dict[str, object]:
    pm: ProjectManager = request.app.state.project_manager
    default_proj = pm.get_filter(DEFAULT_FILTER_ID)
    registry = default_proj.registry
    registry.sync()
    best_id = registry.get_best_model_id_or_none()
    best_model = registry.get_model(best_id) if best_id else None
    return {
        "status": "ok",
        "model": best_id,
        "best_model_id": best_id,
        "arch": best_model.architecture if best_model else None,
        "device": best_model.device if best_model else None,
        "models_count": len(registry.list_models()),
        "models_version": registry.version,
        "filters_count": len(pm.list_filters()),
        "predict_cache": request.app.state.predict_cache.stats(),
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
    best_id = registry.get_best_model_id_or_none()
    best_entry = registry.get_entry(best_id) if best_id else None
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "active_page": "simulator",
            "model_name": best_entry["display_name"] if best_entry else "Нет моделей",
            "verdict": best_entry["verdict"]["status"] if best_entry else "NO_MODEL",
        },
    )


@app.get("/results", response_class=HTMLResponse, include_in_schema=False)
def results_page(request: Request) -> Response:
    spa_index = FRONTEND_DIST_DIR / "index.html"
    if spa_index.is_file():
        return FileResponse(spa_index)
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    best_id = registry.get_best_model_id_or_none()
    best_entry = registry.get_entry(best_id) if best_id else None
    return templates.TemplateResponse(
        request=request,
        name="results.html",
        context={
            "active_page": "results",
            "verdict": best_entry["verdict"]["status"] if best_entry else "NO_MODEL",
        },
    )


@app.get("/filters/{full_path:path}", response_class=HTMLResponse, include_in_schema=False)
def filter_spa_page(request: Request, full_path: str) -> Response:
    spa_index = FRONTEND_DIST_DIR / "index.html"
    if spa_index.is_file():
        return FileResponse(spa_index)
    return simulator_page(request)


@app.get("/api/filters", tags=["filters"])
def list_filters(request: Request) -> dict[str, object]:
    pm: ProjectManager = request.app.state.project_manager
    return {
        "default_filter_id": DEFAULT_FILTER_ID,
        "filters": pm.list_filters(),
    }


@app.post("/api/filters", tags=["filters"])
def create_filter(request: Request, payload: CreateFilterRequest) -> dict[str, object]:
    pm: ProjectManager = request.app.state.project_manager
    try:
        proj = pm.create_filter(
            name=payload.name,
            description=payload.description,
            filter_type=payload.filter_type,
            n_cavities=payload.n_cavities,
            cross_couplings=payload.cross_couplings,
            target_freq_ghz=payload.target_freq_ghz,
            bandwidth_mhz=payload.bandwidth_mhz,
            base_values_mm=payload.base_values_mm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "status": "ok",
        "filter": proj.to_summary(),
    }


@app.delete("/api/filters/{filter_id}", tags=["filters"])
def delete_filter(request: Request, filter_id: str) -> dict[str, object]:
    pm: ProjectManager = request.app.state.project_manager
    try:
        pm.delete_filter(filter_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Проект фильтра '{filter_id}' не найден.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.app.state.predict_cache.delete_prefix(f"{filter_id}::")
    request.app.state.fold_manager.evict_filter(filter_id)
    return {
        "status": "ok",
        "deleted_filter_id": filter_id,
    }


def _handle_list_folds(project: FilterProject, fm: FoldManager) -> dict[str, object]:
    folds = fm.list_folds(project)
    default_fid = next((f["fold_id"] for f in folds if f["fold_id"] == BUILTIN_VAL_FOLD_ID), None)
    if default_fid is None and folds:
        default_fid = str(folds[0]["fold_id"])
    return {
        "filter_id": project.filter_id,
        "default_fold_id": default_fid,
        "folds": folds,
        "active_jobs": fm.list_jobs(project.filter_id),
    }


@app.get("/api/folds", tags=["folds"])
def list_default_folds(request: Request) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_list_folds(project, request.app.state.fold_manager)


@app.get("/api/filters/{filter_id}/folds", tags=["folds"])
def list_filter_folds(request: Request, filter_id: str) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_list_folds(project, request.app.state.fold_manager)


async def _handle_create_fold_upload(
    project: FilterProject,
    fm: FoldManager,
    *,
    name: str,
    description: str,
    check_bounds: bool,
    files: list[UploadFile],
) -> dict[str, object]:
    uploaded: list[tuple[str, bytes]] = []
    for idx, up in enumerate(files):
        raw = await up.read()
        uploaded.append((up.filename or f"upload_{idx}.s2p", raw))
    try:
        fold = await asyncio.to_thread(
            fm.create_fold_from_uploaded_files,
            project,
            name=name,
            description=description,
            check_bounds=check_bounds,
            uploaded_files=uploaded,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", "fold": fold}


@app.post("/api/folds", tags=["folds"])
async def create_default_fold(
    request: Request,
    name: str = Form(...),
    description: str = Form(default=""),
    check_bounds: bool = Form(default=False),
    files: list[UploadFile] = File(...),
) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return await _handle_create_fold_upload(
        project,
        request.app.state.fold_manager,
        name=name,
        description=description,
        check_bounds=check_bounds,
        files=files,
    )


@app.post("/api/filters/{filter_id}/folds", tags=["folds"])
async def create_filter_fold(
    request: Request,
    filter_id: str,
    name: str = Form(...),
    description: str = Form(default=""),
    check_bounds: bool = Form(default=False),
    files: list[UploadFile] = File(...),
) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return await _handle_create_fold_upload(
        project,
        request.app.state.fold_manager,
        name=name,
        description=description,
        check_bounds=check_bounds,
        files=files,
    )


async def _handle_create_fold_from_path(
    project: FilterProject,
    fm: FoldManager,
    payload: CreateFoldFromPathRequest,
) -> dict[str, object]:
    try:
        fold = await asyncio.to_thread(
            fm.create_fold_from_server_path,
            project,
            name=payload.name,
            description=payload.description,
            server_path=payload.path,
            check_bounds=payload.check_bounds,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", "fold": fold}


@app.post("/api/folds/from-path", tags=["folds"])
async def create_default_fold_from_path(
    request: Request,
    payload: CreateFoldFromPathRequest,
) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return await _handle_create_fold_from_path(project, request.app.state.fold_manager, payload)


@app.post("/api/filters/{filter_id}/folds/from-path", tags=["folds"])
async def create_filter_fold_from_path(
    request: Request,
    filter_id: str,
    payload: CreateFoldFromPathRequest,
) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return await _handle_create_fold_from_path(project, request.app.state.fold_manager, payload)


def _handle_delete_fold(project: FilterProject, fm: FoldManager, fold_id: str) -> dict[str, object]:
    try:
        fm.delete_fold(project, fold_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Фолд '{fold_id}' не найден.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "deleted_fold_id": fold_id}


@app.delete("/api/folds/{fold_id}", tags=["folds"])
def delete_default_fold(request: Request, fold_id: str) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_delete_fold(project, request.app.state.fold_manager, fold_id)


@app.delete("/api/filters/{filter_id}/folds/{fold_id}", tags=["folds"])
def delete_filter_fold(request: Request, filter_id: str, fold_id: str) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_delete_fold(project, request.app.state.fold_manager, fold_id)


def _handle_evaluate_fold(
    project: FilterProject,
    fm: FoldManager,
    fold_id: str,
    payload: EvaluateFoldRequest,
) -> dict[str, object]:
    try:
        job = fm.start_evaluation_job(
            project,
            fold_id,
            model_ids=payload.model_ids,
            all_models=payload.all_models,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Фолд '{fold_id}' не найден.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "ok", "job": job}


@app.post("/api/folds/{fold_id}/evaluate", tags=["folds"])
def evaluate_default_fold(
    request: Request,
    fold_id: str,
    payload: EvaluateFoldRequest,
) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_evaluate_fold(project, request.app.state.fold_manager, fold_id, payload)


@app.post("/api/filters/{filter_id}/folds/{fold_id}/evaluate", tags=["folds"])
def evaluate_filter_fold(
    request: Request,
    filter_id: str,
    fold_id: str,
    payload: EvaluateFoldRequest,
) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_evaluate_fold(project, request.app.state.fold_manager, fold_id, payload)


@app.get("/api/folds/{fold_id}/jobs/{job_id}", tags=["folds"])
def get_default_fold_job(request: Request, fold_id: str, job_id: str) -> dict[str, object]:
    fm: FoldManager = request.app.state.fold_manager
    job = fm.get_job(job_id)
    if job is None or job["fold_id"] != fold_id:
        raise HTTPException(status_code=404, detail=f"Задача '{job_id}' не найдена.")
    return job


@app.get("/api/filters/{filter_id}/folds/{fold_id}/jobs/{job_id}", tags=["folds"])
def get_filter_fold_job(
    request: Request,
    filter_id: str,
    fold_id: str,
    job_id: str,
) -> dict[str, object]:
    fm: FoldManager = request.app.state.fold_manager
    job = fm.get_job(job_id)
    if job is None or job["filter_id"] != filter_id or job["fold_id"] != fold_id:
        raise HTTPException(status_code=404, detail=f"Задача '{job_id}' не найдена.")
    return job


def _handle_export_fold_results(
    project: FilterProject,
    fm: FoldManager,
    fold_id: str,
    model_id: str | None,
) -> FileResponse:
    mid = _resolve_model_id(project.registry, model_id)
    try:
        zip_path, download_name = build_fold_results_zip(
            project,
            fm,
            fold_id,
            mid,
            artifacts_dir=ARTIFACTS_DIR,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Фолд '{fold_id}' не найден.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=download_name,
        headers={"Access-Control-Expose-Headers": "Content-Disposition"},
        background=BackgroundTask(zip_path.unlink, missing_ok=True),
    )


@app.get("/api/folds/{fold_id}/export-results", tags=["folds"])
def export_default_fold_results(
    request: Request,
    fold_id: str,
    model_id: str | None = Query(default=None),
) -> FileResponse:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_export_fold_results(project, request.app.state.fold_manager, fold_id, model_id)


@app.get("/api/filters/{filter_id}/folds/{fold_id}/export-results", tags=["folds"])
def export_filter_fold_results(
    request: Request,
    filter_id: str,
    fold_id: str,
    model_id: str | None = Query(default=None),
) -> FileResponse:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_export_fold_results(project, request.app.state.fold_manager, fold_id, model_id)


def _handle_export_model_bundle(project: FilterProject, model_id: str) -> FileResponse:
    mid = _resolve_model_id(project.registry, model_id)
    try:
        zip_path, download_name = build_model_submission_zip(
            project,
            mid,
            project_root=PROJECT_ROOT,
            artifacts_dir=ARTIFACTS_DIR,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=download_name,
        headers={"Access-Control-Expose-Headers": "Content-Disposition"},
        background=BackgroundTask(zip_path.unlink, missing_ok=True),
    )


@app.get("/api/models/{model_id}/export", tags=["models"])
def export_default_model_bundle(request: Request, model_id: str) -> FileResponse:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_export_model_bundle(project, model_id)


@app.get("/api/filters/{filter_id}/models/{model_id}/export", tags=["filters"])
def export_filter_model_bundle(request: Request, filter_id: str, model_id: str) -> FileResponse:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_export_model_bundle(project, model_id)


def _handle_list_models(project: FilterProject) -> dict[str, object]:
    project.registry.sync()
    return {
        "filter_id": project.filter_id,
        "version": project.registry.version,
        "best_model_id": project.registry.get_best_model_id_or_none(),
        "favorite_model_id": project.registry.get_favorite_model_id(),
        "models": project.registry.list_models(),
    }


def _handle_reload_models(project: FilterProject, cache: PredictionCache) -> dict[str, object]:
    cache.delete_prefix(f"{project.filter_id}::")
    models = project.registry.reload()
    best_id = project.registry.get_best_model_id_or_none() if models else None
    return {
        "status": "ok",
        "filter_id": project.filter_id,
        "version": project.registry.version,
        "count": len(models),
        "best_model_id": best_id,
        "favorite_model_id": project.registry.get_favorite_model_id() if models else None,
        "models": models,
    }


def _handle_favorite_model(project: FilterProject, payload: FavoriteModelRequest) -> dict[str, object]:
    project.registry.sync()
    try:
        fav_id = project.registry.set_favorite_model_id(payload.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Модель '{payload.model_id}' не найдена в реестре фильтра.") from exc
    return {
        "status": "ok",
        "filter_id": project.filter_id,
        "version": project.registry.version,
        "favorite_model_id": fav_id,
        "best_model_id": project.registry.get_best_model_id_or_none(),
        "models": project.registry.list_models(),
    }


def _handle_warmup_model(project: FilterProject, model_id: str) -> dict[str, object]:
    mid = _resolve_model_id(project.registry, model_id)
    try:
        resolved_id, was_loaded, elapsed_ms = project.registry.warmup_model(mid, project.base_values_mm)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка прогрева модели '{mid}': {exc}") from exc
    return {
        "status": "ok",
        "filter_id": project.filter_id,
        "model_id": resolved_id,
        "already_loaded": was_loaded,
        "warmup_ms": round(elapsed_ms, 2),
    }


def _handle_get_config(project: FilterProject) -> dict[str, object]:
    project.registry.sync()
    best_id = project.registry.get_best_model_id_or_none()
    best_entry = project.registry.get_entry(best_id) if best_id else None
    return {
        "filter_id": project.filter_id,
        "filter": project.to_spec(),
        "topology": project.topology,
        "n_parameters": len(project.parameter_names),
        "parameter_names": list(project.parameter_names),
        "parameters": project.parameter_metas,
        "max_deviation_mm": project.max_deviation_mm,
        "f_min_hz": project.f_min_hz,
        "f_max_hz": project.f_max_hz,
        "f0_ghz": project.target_freq_ghz,
        "bandwidth_mhz": project.bandwidth_mhz,
        "n_frequencies": project.n_frequencies,
        "f_ghz": project.f_ghz,
        "default_model_id": best_id,
        "favorite_model_id": project.registry.get_favorite_model_id(),
        "models_version": project.registry.version,
        "models": project.registry.list_models(),
        "model": (
            {
                "id": best_id,
                "name": best_entry["display_name"],
                "arch": best_entry["architecture"],
            }
            if best_entry and best_id
            else None
        ),
    }


@app.get("/api/models", tags=["models"])
def list_models(request: Request) -> dict[str, object]:
    return _handle_list_models(_resolve_project(request.app.state, DEFAULT_FILTER_ID))


@app.get("/api/filters/{filter_id}/models", tags=["filters"])
def list_filter_models(request: Request, filter_id: str) -> dict[str, object]:
    return _handle_list_models(_resolve_project(request.app.state, filter_id))


@app.post("/api/models/reload", tags=["models"])
def reload_models(request: Request) -> dict[str, object]:
    return _handle_reload_models(_resolve_project(request.app.state, DEFAULT_FILTER_ID), request.app.state.predict_cache)


@app.post("/api/filters/{filter_id}/models/reload", tags=["filters"])
def reload_filter_models(request: Request, filter_id: str) -> dict[str, object]:
    return _handle_reload_models(_resolve_project(request.app.state, filter_id), request.app.state.predict_cache)


@app.put("/api/models/favorite", tags=["models"])
def set_favorite_model(request: Request, payload: FavoriteModelRequest) -> dict[str, object]:
    return _handle_favorite_model(_resolve_project(request.app.state, DEFAULT_FILTER_ID), payload)


@app.put("/api/filters/{filter_id}/models/favorite", tags=["filters"])
def set_filter_favorite_model(request: Request, filter_id: str, payload: FavoriteModelRequest) -> dict[str, object]:
    return _handle_favorite_model(_resolve_project(request.app.state, filter_id), payload)


@app.post("/api/models/{model_id}/warmup", tags=["models"])
def warmup_model_endpoint(request: Request, model_id: str) -> dict[str, object]:
    return _handle_warmup_model(_resolve_project(request.app.state, DEFAULT_FILTER_ID), model_id)


@app.post("/api/filters/{filter_id}/models/{model_id}/warmup", tags=["filters"])
def warmup_filter_model_endpoint(request: Request, filter_id: str, model_id: str) -> dict[str, object]:
    return _handle_warmup_model(_resolve_project(request.app.state, filter_id), model_id)


@app.get("/api/config", tags=["case01"])
def get_config(request: Request) -> dict[str, object]:
    return _handle_get_config(_resolve_project(request.app.state, DEFAULT_FILTER_ID))


@app.get("/api/filters/{filter_id}/config", tags=["filters"])
def get_filter_config(request: Request, filter_id: str) -> dict[str, object]:
    return _handle_get_config(_resolve_project(request.app.state, filter_id))


def _pack_ws_binary(header: dict[str, object], *chunks: bytes) -> bytes:
    """Pack `[uint32 header_len][padded UTF-8 JSON header][float32 chunks]` with 4-byte alignment."""
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (-len(header_bytes)) % 4
    if pad_len:
        header_bytes += b" " * pad_len
    return struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(chunks)


def _cache_scope(filter_id: str, model_id: str) -> str:
    return f"{filter_id}::{model_id}"


def _predict_binary_cached(
    filter_id: str,
    registry: ModelRegistry,
    cache: PredictionCache,
    model_id: str,
    vec: list[float],
    check_bounds: bool,
) -> tuple[dict[str, object], bytes, bool]:
    entry = registry.get_entry(model_id)
    model_version = str(entry.get("version", ""))
    key = (_cache_scope(filter_id, model_id), model_version, bool(check_bounds), make_params_key(vec))
    hit = cache.get(key)
    if hit is not None:
        meta, payload_bytes = hit
        return {**meta, "cached": True}, payload_bytes, True

    model = registry.get_model(model_id)
    meta, payload_bytes = model.predict_binary_parts(vec, check_bounds=check_bounds)
    cache.put(key, (meta, payload_bytes))
    return {**meta, "cached": False}, payload_bytes, False


def _binary_parts_to_compact_json(
    meta: dict[str, object],
    payload_bytes: bytes,
    *,
    cached: bool,
) -> dict[str, object]:
    n_freq = int(meta["n_freq"])  # type: ignore[arg-type]
    arr = np.frombuffer(payload_bytes, dtype="<f4").reshape(6, n_freq)
    breaks = meta["phase_breaks"]  # type: ignore[index]

    def _phase_list(row: np.ndarray, break_idxs: list[int]) -> list[float | None]:
        vals: list[float | None] = np.round(row.astype(np.float64), 2).tolist()
        for idx in break_idxs:
            if 0 <= idx < len(vals):
                vals[idx] = None
        return vals

    return {
        "f_ghz": [],
        "s11_db": np.round(arr[0].astype(np.float64), 3).tolist(),
        "s21_db": np.round(arr[1].astype(np.float64), 3).tolist(),
        "s22_db": np.round(arr[2].astype(np.float64), 3).tolist(),
        "s11_phase_deg": _phase_list(arr[3], breaks["s11"]),  # type: ignore[index]
        "s21_phase_deg": _phase_list(arr[4], breaks["s21"]),  # type: ignore[index]
        "s22_phase_deg": _phase_list(arr[5], breaks["s22"]),  # type: ignore[index]
        "inference_ms": meta["inference_ms"],
        "max_sigma_max": meta["max_sigma_max"],
        "is_passive": meta["is_passive"],
        "s21_f0_db": meta["s21_f0_db"],
        "f0_ghz": meta["f0_ghz"],
        "transmission_zeros": meta["transmission_zeros"],
        "model_name": meta["model_id"],
        "model_id": meta["model_id"],
        "model_display_name": meta["model_display_name"],
        "model_arch": meta["model_arch"],
        "cached": cached,
    }


def _build_sweep_vectors(
    project: FilterProject,
    base_vec: list[float],
    param_name: str,
    step_mm: float,
    radius_steps: int | None = None,
) -> list[list[float]]:
    if param_name not in project.parameter_names:
        raise ValueError(f"Неизвестный параметр: {param_name}")
    idx = project.parameter_names.index(param_name)
    base_val = float(project.base_values_mm[idx])
    min_val = base_val - project.max_deviation_mm
    max_val = base_val + project.max_deviation_mm
    cur_val = float(base_vec[idx])
    step = max(1e-6, float(step_mm))

    n_total = round((max_val - min_val) / step)
    candidates: list[float] = []
    max_dist = None if radius_steps is None else radius_steps * step + step * 0.25
    for k in range(n_total + 1):
        val = round(min_val + k * step, 6)
        if val < min_val - 1e-9 or val > max_val + 1e-9:
            continue
        val = max(min_val, min(max_val, val))
        if max_dist is None or abs(val - cur_val) <= max_dist:
            candidates.append(val)

    candidates.sort(key=lambda v: abs(v - cur_val))
    out: list[list[float]] = []
    for val in candidates:
        vec_copy = list(base_vec)
        vec_copy[idx] = val
        out.append(vec_copy)
    return out


def _sweep_context_key(
    project: FilterProject,
    mid: str,
    cmp_id: str | None,
    param_name: str,
    vec: list[float],
) -> tuple[str, str, str | None, str, tuple[int, ...]]:
    q = list(make_params_key(vec))
    if param_name in project.parameter_names:
        q[project.parameter_names.index(param_name)] = 0
    return (project.filter_id, mid, cmp_id, param_name, tuple(q))


def _run_sweep_chunk_sync(
    filter_id: str,
    registry: ModelRegistry,
    cache: PredictionCache,
    model_id: str,
    chunk_vecs: list[list[float]],
    check_bounds: bool,
    cancel_event: threading.Event,
) -> int:
    if cancel_event.is_set() or not chunk_vecs:
        return 0
    entry = registry.get_entry(model_id)
    model_version = str(entry.get("version", ""))
    scope = _cache_scope(filter_id, model_id)

    missing_vecs: list[list[float]] = []
    missing_keys = []
    for vec in chunk_vecs:
        key = (scope, model_version, bool(check_bounds), make_params_key(vec))
        if not cache.has(key):
            missing_vecs.append(vec)
            missing_keys.append(key)

    if not missing_vecs or cancel_event.is_set():
        return 0

    model = registry.get_model(model_id)
    results = model.predict_binary_batch(missing_vecs, check_bounds=check_bounds)
    items = list(zip(missing_keys, results))
    cache.put_many(items)
    return len(items)


def _is_ws_predict_cached(
    filter_id: str,
    registry: ModelRegistry,
    cache: PredictionCache,
    mid: str,
    cmp_id: str | None,
    vec: list[float],
    check_bounds: bool,
) -> bool:
    p_key = make_params_key(vec)
    entry = registry.get_entry(mid)
    if not cache.has((_cache_scope(filter_id, mid), str(entry.get("version", "")), bool(check_bounds), p_key)):
        return False
    if cmp_id and cmp_id.strip() and cmp_id != mid:
        try:
            cmp_entry = registry.get_entry(cmp_id)
            if not cache.has(
                (_cache_scope(filter_id, cmp_id), str(cmp_entry.get("version", "")), bool(check_bounds), p_key)
            ):
                return False
        except Exception:
            return True
    return True


def _run_http_sweep_sync(
    filter_id: str,
    registry: ModelRegistry,
    cache: PredictionCache,
    target_models: list[str],
    base_vec: list[float],
    vectors: list[list[float]],
    check_bounds: bool,
    cancel_ev: threading.Event,
) -> int:
    computed = 0
    for target_mid in target_models:
        if cancel_ev.is_set():
            return computed
        computed += _run_sweep_chunk_sync(filter_id, registry, cache, target_mid, [base_vec], check_bounds, cancel_ev)
    for target_mid in target_models:
        if cancel_ev.is_set():
            return computed
        computed += _run_sweep_chunk_sync(filter_id, registry, cache, target_mid, vectors, check_bounds, cancel_ev)
    return computed


def _run_ws_predict_sync(
    filter_id: str,
    registry: ModelRegistry,
    cache: PredictionCache,
    model_id: str | None,
    compare_model_id: str | None,
    vec: list[float],
    check_bounds: bool,
) -> tuple[dict[str, object], bytes, bytes]:
    mid = _resolve_model_id(registry, model_id)
    p_meta, p_bytes, _ = _predict_binary_cached(filter_id, registry, cache, mid, vec, check_bounds)

    c_meta: dict[str, object] | None = None
    c_bytes = b""
    if compare_model_id and compare_model_id.strip() and compare_model_id != mid:
        try:
            cmp_id = _resolve_model_id(registry, compare_model_id)
            c_meta, c_bytes, _ = _predict_binary_cached(filter_id, registry, cache, cmp_id, vec, check_bounds)
        except Exception:
            c_meta = None
            c_bytes = b""

    return {"primary": p_meta, "compare": c_meta}, p_bytes, c_bytes


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket) -> None:
    await websocket.accept()
    cache: PredictionCache = websocket.app.state.predict_cache
    send_lock = asyncio.Lock()
    live_idle_event = asyncio.Event()
    live_idle_event.set()
    sweep_task: asyncio.Task[None] | None = None
    sweep_cancel: threading.Event | None = None
    active_sweep_ctx: tuple[str, str, str | None, str, tuple[int, ...]] | None = None

    async def send_json_locked(data: dict[str, object]) -> None:
        async with send_lock:
            await websocket.send_json(data)

    async def send_bytes_locked(data: bytes) -> None:
        async with send_lock:
            await websocket.send_bytes(data)

    def cancel_active_sweep() -> None:
        nonlocal sweep_task, sweep_cancel, active_sweep_ctx
        if sweep_cancel is not None:
            sweep_cancel.set()
            sweep_cancel = None
        if sweep_task is not None and not sweep_task.done():
            sweep_task.cancel()
        sweep_task = None
        active_sweep_ctx = None

    async def run_sweep_job(
        *,
        req_id: object,
        project: FilterProject,
        mid: str,
        cmp_id: str | None,
        param_name: str,
        base_vec: list[float],
        vectors: list[list[float]],
        sweep_ctx: tuple[str, str, str | None, str, tuple[int, ...]],
        check_bounds: bool,
        cancel_ev: threading.Event,
    ) -> None:
        nonlocal active_sweep_ctx
        computed = 0
        target_models = [mid]
        if cmp_id and cmp_id.strip() and cmp_id != mid:
            target_models.append(cmp_id)

        try:
            # Phase 1: Current user-selected point strictly first
            await live_idle_event.wait()
            if cancel_ev.is_set():
                return
            for target_mid in target_models:
                await live_idle_event.wait()
                if cancel_ev.is_set():
                    return
                computed += await asyncio.to_thread(
                    _run_sweep_chunk_sync,
                    project.filter_id,
                    project.registry,
                    cache,
                    target_mid,
                    [base_vec],
                    check_bounds,
                    cancel_ev,
                )

            # Phase 2: Single-shot full-range batch of all remaining missing points
            for target_mid in target_models:
                await live_idle_event.wait()
                if cancel_ev.is_set():
                    return
                computed += await asyncio.to_thread(
                    _run_sweep_chunk_sync,
                    project.filter_id,
                    project.registry,
                    cache,
                    target_mid,
                    vectors,
                    check_bounds,
                    cancel_ev,
                )
                await asyncio.sleep(0)

            if not cancel_ev.is_set():
                if active_sweep_ctx == sweep_ctx:
                    active_sweep_ctx = None
                await send_json_locked(
                    {
                        "type": "prefetch_ok",
                        "req_id": req_id,
                        "param_name": param_name,
                        "total_points": len(vectors),
                        "computed": computed,
                    }
                )
        except asyncio.CancelledError:
            return
        except Exception:
            return

    try:
        while True:
            msg = await websocket.receive_json()
            if not isinstance(msg, dict):
                await send_json_locked({"type": "error", "req_id": None, "detail": "Ожидался JSON-объект."})
                continue

            req_id = msg.get("req_id")
            msg_type = msg.get("type")

            try:
                raw_fid = msg.get("filter_id")
                fid = str(raw_fid) if isinstance(raw_fid, str) and raw_fid.strip() else DEFAULT_FILTER_ID
                project = _resolve_project(websocket.app.state, fid)
                registry = project.registry

                if msg_type == "warmup":
                    mid = _resolve_model_id(registry, msg.get("model_id"))
                    resolved_id, was_loaded, elapsed_ms = await asyncio.to_thread(
                        registry.warmup_model, mid, project.base_values_mm
                    )
                    await send_json_locked(
                        {
                            "type": "warmup_ok",
                            "req_id": req_id,
                            "filter_id": project.filter_id,
                            "model_id": resolved_id,
                            "already_loaded": was_loaded,
                            "warmup_ms": round(elapsed_ms, 2),
                        }
                    )
                elif msg_type == "predict":
                    req = PredictRequest(
                        filter_id=project.filter_id,
                        model_id=msg.get("model_id"),
                        params=msg.get("params"),
                        geometry_mm=msg.get("geometry_mm"),
                        check_bounds=bool(msg.get("check_bounds", True)),
                    )
                    vec = req.to_vector(project.parameter_names)
                    mid = _resolve_model_id(registry, req.model_id)
                    cmp_raw = msg.get("compare_model_id")
                    cmp_id: str | None = None
                    if isinstance(cmp_raw, str) and cmp_raw.strip() and cmp_raw.strip() != mid:
                        try:
                            cmp_id = _resolve_model_id(registry, cmp_raw.strip())
                        except HTTPException:
                            cmp_id = None

                    is_hit = _is_ws_predict_cached(
                        project.filter_id, registry, cache, mid, cmp_id, vec, req.check_bounds
                    )
                    if not is_hit:
                        if active_sweep_ctx is not None:
                            cur_ctx = _sweep_context_key(project, mid, cmp_id, active_sweep_ctx[3], vec)
                            if cur_ctx == active_sweep_ctx and sweep_task is not None and not sweep_task.done():
                                try:
                                    await asyncio.shield(sweep_task)
                                except (asyncio.CancelledError, Exception):
                                    pass
                            elif cur_ctx != active_sweep_ctx:
                                cancel_active_sweep()

                        live_idle_event.clear()
                        try:
                            meta_pair, p_bytes, c_bytes = await asyncio.to_thread(
                                _run_ws_predict_sync,
                                project.filter_id,
                                registry,
                                cache,
                                mid,
                                cmp_id,
                                vec,
                                req.check_bounds,
                            )
                        finally:
                            live_idle_event.set()
                    else:
                        meta_pair, p_bytes, c_bytes = await asyncio.to_thread(
                            _run_ws_predict_sync,
                            project.filter_id,
                            registry,
                            cache,
                            mid,
                            cmp_id,
                            vec,
                            req.check_bounds,
                        )

                    frame = _pack_ws_binary(
                        {"type": "predict_ok", "req_id": req_id, **meta_pair},
                        p_bytes,
                        c_bytes,
                    )
                    await send_bytes_locked(frame)
                elif msg_type == "prefetch_sweep":
                    cancel_active_sweep()
                    req = PredictRequest(
                        filter_id=project.filter_id,
                        model_id=msg.get("model_id"),
                        params=msg.get("params"),
                        geometry_mm=msg.get("geometry_mm"),
                        check_bounds=bool(msg.get("check_bounds", True)),
                    )
                    vec = req.to_vector(project.parameter_names)
                    mid = _resolve_model_id(registry, req.model_id)
                    cmp_raw = msg.get("compare_model_id")
                    cmp_id = None
                    if isinstance(cmp_raw, str) and cmp_raw.strip() and cmp_raw.strip() != mid:
                        try:
                            cmp_id = _resolve_model_id(registry, cmp_raw.strip())
                        except HTTPException:
                            cmp_id = None
                    param_name = str(msg.get("param_name") or "")
                    step_mm = float(msg.get("step_mm", 0.0005))
                    radius_raw = msg.get("radius_steps")
                    radius_steps = None if radius_raw is None else max(1, min(400, int(radius_raw)))
                    vectors = _build_sweep_vectors(project, vec, param_name, step_mm, radius_steps)

                    sweep_ctx = _sweep_context_key(project, mid, cmp_id, param_name, vec)
                    active_sweep_ctx = sweep_ctx
                    sweep_cancel = threading.Event()
                    sweep_task = asyncio.create_task(
                        run_sweep_job(
                            req_id=req_id,
                            project=project,
                            mid=mid,
                            cmp_id=cmp_id,
                            param_name=param_name,
                            base_vec=vec,
                            vectors=vectors,
                            sweep_ctx=sweep_ctx,
                            check_bounds=req.check_bounds,
                            cancel_ev=sweep_cancel,
                        )
                    )
                else:
                    await send_json_locked(
                        {"type": "error", "req_id": req_id, "detail": f"Неизвестный тип сообщения: {msg_type}"}
                    )
            except HTTPException as exc:
                await send_json_locked({"type": "error", "req_id": req_id, "detail": exc.detail})
            except ValueError as exc:
                await send_json_locked({"type": "error", "req_id": req_id, "detail": str(exc)})
            except Exception as exc:
                await send_json_locked({"type": "error", "req_id": req_id, "detail": f"Ошибка сервера: {exc}"})
    except WebSocketDisconnect:
        return
    finally:
        cancel_active_sweep()


def _handle_predict(
    project: FilterProject,
    cache: PredictionCache,
    payload: PredictRequest,
) -> Response | dict[str, object]:
    mid = _resolve_model_id(project.registry, payload.model_id)
    try:
        vec = payload.to_vector(project.parameter_names)
        if payload.compact:
            meta, payload_bytes, was_cached = _predict_binary_cached(
                project.filter_id, project.registry, cache, mid, vec, payload.check_bounds
            )
            return JSONResponse(content=_binary_parts_to_compact_json(meta, payload_bytes, cached=was_cached))
        model = project.registry.get_model(mid)
        result = model.predict_detailed(vec, check_bounds=payload.check_bounds, compact=False)
        return PredictResponse(**result).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка модели '{mid}': {exc}") from exc


def _handle_predict_sweep(
    project: FilterProject,
    cache: PredictionCache,
    payload: PredictSweepRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, object]:
    mid = _resolve_model_id(project.registry, payload.model_id)
    try:
        vec = payload.to_vector(project.parameter_names)
        vectors = _build_sweep_vectors(project, vec, payload.param_name, payload.step_mm, payload.radius_steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    target_models = [mid]
    cmp_raw = payload.compare_model_id
    if cmp_raw and cmp_raw.strip() and cmp_raw.strip() != mid:
        try:
            target_models.append(_resolve_model_id(project.registry, cmp_raw.strip()))
        except HTTPException:
            pass

    prev_cancel: threading.Event | None = project.http_sweep_cancel
    if prev_cancel is not None:
        prev_cancel.set()

    cancel_ev = threading.Event()
    project.http_sweep_cancel = cancel_ev
    background_tasks.add_task(
        _run_http_sweep_sync,
        project.filter_id,
        project.registry,
        cache,
        target_models,
        vec,
        vectors,
        payload.check_bounds,
        cancel_ev,
    )
    return {
        "status": "scheduled",
        "filter_id": project.filter_id,
        "param_name": payload.param_name,
        "total_points": len(vectors),
    }


def _overlay_fold_metrics(entry: dict, diag: dict | None, *, is_custom_fold: bool) -> dict:
    out = dict(entry)
    if not is_custom_fold:
        return out
    if diag is None:
        out["is_evaluated"] = False
        out["val_r2"] = None
        out["val_magnitude_mae"] = None
        out["sse_median"] = None
        out["sse_p95"] = None
        out["sse_max"] = None
        out["max_sigma_max"] = None
        out["passband_edge_median_mhz"] = None
        out["tz_median_mismatch_mhz"] = None
        out["verdict"] = {"status": "PENDING", "reason": "Модель ещё не оценена на этом фолде"}
        return out
    phys = diag.get("physics_checks", {}) if isinstance(diag, dict) else {}
    out["is_evaluated"] = True
    out["val_r2"] = diag.get("val_r2")
    out["val_magnitude_mae"] = diag.get("val_magnitude_mae")
    out["sse_median"] = phys.get("sse_median")
    out["sse_p95"] = phys.get("sse_p95")
    out["sse_max"] = phys.get("sse_max")
    out["max_sigma_max"] = phys.get("max_sigma_max_pred")
    out["passband_edge_median_mhz"] = phys.get("passband_edge_median_mhz")
    out["tz_median_mismatch_mhz"] = phys.get("tz_median_mismatch_mhz")
    out["verdict"] = diag.get("verdict") or {"status": "PENDING", "reason": ""}
    return out


_HISTORY_METRIC_KEYS = (
    "val_r2",
    "val_mag_mae",
    "val_loss",
    "train_loss",
    "val_tz_f1",
    "val_pb_gd_ns",
    "val_sb_phase_p95_deg",
)

_EXTRA_HIST_METRICS = (
    "tz_mismatch_mhz",
    "tz_depth_diff_db",
    "target_freq_db_diff",
    "passband_max_db_diff",
    "tz_count_diff",
)


def _compute_histogram_payload(values: list[float], *, discrete_int: bool = False) -> dict[str, list] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    if discrete_int:
        lo = int(np.floor(np.min(arr)))
        hi = int(np.ceil(np.max(arr)))
        edges = np.arange(lo - 0.5, hi + 1.5, 1.0, dtype=np.float64)
        counts, edges = np.histogram(arr, bins=edges)
        return {"counts": counts.tolist(), "edges": [round(float(e), 4) for e in edges]}
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax <= vmin + 1e-12:
        span = max(abs(vmin) * 0.1, 1e-3)
        counts, edges = np.histogram(arr, bins=1, range=(vmin - span, vmax + span))
    else:
        n_bins = min(28, max(6, int(arr.size // 25)))
        counts, edges = np.histogram(arr, bins=n_bins)
    return {"counts": counts.tolist(), "edges": [round(float(e), 6) for e in edges]}


def _extract_diag_histograms(diag: dict | None) -> dict[str, dict[str, list]]:
    if not isinstance(diag, dict) or not diag.get("has_ground_truth", True):
        return {}
    out: dict[str, dict[str, list]] = {}
    raw_hists = diag.get("histograms")
    if isinstance(raw_hists, dict):
        for k, v in raw_hists.items():
            if isinstance(v, dict) and v.get("counts") and v.get("edges"):
                out[str(k)] = v

    samples = diag.get("samples")
    if isinstance(samples, list) and samples:
        for key in _EXTRA_HIST_METRICS:
            if key in out:
                continue
            vals = [
                float(row[key])
                for row in samples
                if isinstance(row, dict) and row.get(key) is not None
            ]
            h = _compute_histogram_payload(vals, discrete_int=(key == "tz_count_diff"))
            if h is not None:
                out[key] = h
    return out


def _compact_history_rows(hist: list[dict]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in hist:
        if "epoch" not in row:
            continue
        item: dict[str, object] = {"epoch": row["epoch"]}
        has_any = False
        for k in _HISTORY_METRIC_KEYS:
            v = row.get(k)
            if isinstance(v, (int, float)) and np.isfinite(v):
                item[k] = round(float(v), 6)
                has_any = True
        if has_any:
            out.append(item)
    return out


def _handle_training_summary(
    project: FilterProject,
    fm: FoldManager,
    model_id: str | None,
    fold_id: str | None = None,
) -> dict[str, object]:
    registry = project.registry
    folds = fm.list_folds(project)
    active_fold_id: str | None = None
    active_fold: dict | None = None
    if fold_id and fold_id.strip():
        req_fid = fold_id.strip()
        active_fold = next((f for f in folds if f["fold_id"] == req_fid), None)
        if active_fold is None:
            raise HTTPException(status_code=404, detail=f"Фолд '{req_fid}' не найден.")
        active_fold_id = req_fid
    elif folds:
        active_fold = next((f for f in folds if f["fold_id"] == BUILTIN_VAL_FOLD_ID), folds[0])
        active_fold_id = str(active_fold["fold_id"])

    active_jobs = fm.list_jobs(project.filter_id, active_fold_id) if active_fold_id else []
    mid = _resolve_model_id_optional(registry, model_id)
    if mid is None:
        return {
            "filter_id": project.filter_id,
            "filter": project.to_spec(),
            "has_dataset": bool(folds),
            "folds": folds,
            "active_fold_id": active_fold_id,
            "active_fold": active_fold,
            "active_jobs": active_jobs,
            "best_model_id": None,
            "favorite_model_id": None,
            "selected_model_id": None,
            "selected_model": None,
            "model_card_md": None,
            "models_version": registry.version,
            "models": [],
            "svd_audit": project.svd_audit,
            "histories": {},
            "error_histograms": {},
            "physics_checks": {},
            "verdict": None,
        }

    is_custom_fold = active_fold_id is not None and active_fold_id != BUILTIN_VAL_FOLD_ID
    raw_selected = registry.get_entry(mid)
    diag = fm.get_diagnostics(project, active_fold_id, mid) if active_fold_id else None
    selected_entry = _overlay_fold_metrics(raw_selected, diag, is_custom_fold=is_custom_fold)

    histories = {}
    error_histograms: dict[str, object] = {}
    overlaid_models: list[dict] = []
    for entry in registry.list_models():
        eid = entry["model_id"]
        if entry["has_history"]:
            hist = registry.get_history(eid)
            if hist:
                compact_rows = _compact_history_rows(hist)
                if compact_rows:
                    histories[eid] = compact_rows
        model_diag = fm.get_diagnostics(project, active_fold_id, eid) if active_fold_id else None
        hists = _extract_diag_histograms(model_diag)
        if hists:
            error_histograms[eid] = hists
        overlaid_models.append(_overlay_fold_metrics(entry, model_diag, is_custom_fold=is_custom_fold))

    return {
        "filter_id": project.filter_id,
        "filter": project.to_spec(),
        "has_dataset": bool(folds),
        "folds": folds,
        "active_fold_id": active_fold_id,
        "active_fold": active_fold,
        "active_jobs": active_jobs,
        "best_model_id": registry.get_best_model_id_or_none(),
        "favorite_model_id": registry.get_favorite_model_id(),
        "selected_model_id": mid,
        "selected_model": selected_entry,
        "model_card_md": registry.get_model_card(mid),
        "models_version": registry.version,
        "models": overlaid_models,
        "svd_audit": project.svd_audit,
        "histories": histories,
        "error_histograms": error_histograms,
        "physics_checks": diag["physics_checks"] if diag else {},
        "verdict": selected_entry["verdict"],
    }


@app.post("/api/predict", response_model=None, responses={200: {"model": PredictResponse}}, tags=["case01"])
def predict(request: Request, payload: PredictRequest) -> Response | dict[str, object]:
    project = _resolve_project(request.app.state, payload.filter_id or DEFAULT_FILTER_ID)
    return _handle_predict(project, request.app.state.predict_cache, payload)


@app.post("/api/filters/{filter_id}/predict", response_model=None, responses={200: {"model": PredictResponse}}, tags=["filters"])
def predict_filter(request: Request, filter_id: str, payload: PredictRequest) -> Response | dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_predict(project, request.app.state.predict_cache, payload)


@app.post("/api/predict/sweep", tags=["case01"])
def schedule_predict_sweep(
    request: Request,
    payload: PredictSweepRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, object]:
    project = _resolve_project(request.app.state, payload.filter_id or DEFAULT_FILTER_ID)
    return _handle_predict_sweep(project, request.app.state.predict_cache, payload, background_tasks)


@app.post("/api/filters/{filter_id}/predict/sweep", tags=["filters"])
def schedule_filter_predict_sweep(
    request: Request,
    filter_id: str,
    payload: PredictSweepRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_predict_sweep(project, request.app.state.predict_cache, payload, background_tasks)


def _handle_export_params(project: FilterProject, payload: ExportParamsRequest) -> Response:
    missing = [n for n in project.parameter_names if n not in payload.params]
    if missing:
        raise HTTPException(
            status_code=422,
            detail="Отсутствуют параметры в params: " + ", ".join(missing),
        )
    vec = [float(payload.params[name]) for name in project.parameter_names]
    raw_sid = (payload.sample_id or "").strip()
    if raw_sid:
        sample_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw_sid).strip("._-") or f"{project.filter_id}_000000"
    else:
        default_prefix = "case01" if project.filter_id == DEFAULT_FILTER_ID else project.filter_id
        sample_id = f"{default_prefix}_000000"

    f_hz_arr = np.asarray(project.f_hz, dtype=np.float64)
    step_hz = float(np.median(np.diff(f_hz_arr))) if f_hz_arr.size > 1 else 0.0

    def _geometry_csv_bytes() -> bytes:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["sample_id", *project.parameter_names])
        writer.writerow([sample_id, *(repr(v) for v in vec)])
        return buf.getvalue().encode("utf-8")

    def _frequency_csv_bytes() -> bytes:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["frequency_hz"])
        for freq in f_hz_arr.tolist():
            writer.writerow([int(freq) if float(freq).is_integer() else repr(float(freq))])
        return buf.getvalue().encode("utf-8")

    def _inputs_npz_bytes() -> bytes:
        buf = io.BytesIO()
        np.savez(
            buf,
            sample_id=np.asarray([sample_id]),
            parameter_names=np.asarray(list(project.parameter_names)),
            X_mm=np.asarray([vec], dtype=np.float64),
            f_hz=f_hz_arr,
        )
        return buf.getvalue()

    def _dataset_info_dict() -> dict[str, object]:
        return {
            "case": 1 if project.filter_id == DEFAULT_FILTER_ID else project.filter_id,
            "filter_id": project.filter_id,
            "samples": 1,
            "geometry_unit": "mm",
            "parameter_names": list(project.parameter_names),
            "frequency_unit": "Hz",
            "frequency_points": int(f_hz_arr.size),
            "frequency_start_hz": float(f_hz_arr[0]) if f_hz_arr.size else float(project.f_min_hz),
            "frequency_end_hz": float(f_hz_arr[-1]) if f_hz_arr.size else float(project.f_max_hz),
            "nominal_frequency_step_hz": round(step_hz, 6),
            "reference_impedance_ohm": 50,
            "csv_and_npz": "Two equivalent representations of the same 1 input; no target S included",
        }

    fmt = payload.format
    if fmt == "csv":
        content = _geometry_csv_bytes()
        filename = f"{sample_id}_geometry.csv"
        media_type = "text/csv; charset=utf-8"
    elif fmt == "npz":
        content = _inputs_npz_bytes()
        filename = f"{sample_id}_inputs.npz"
        media_type = "application/octet-stream"
    elif fmt == "dataset_npz":
        mid = _resolve_model_id(project.registry, payload.model_id)
        try:
            model = project.registry.get_model(mid)
            x_arr = np.asarray([vec], dtype=np.float64)
            s_pred = model.predict(x_arr, f_hz_arr, check_bounds=False)
            s_c128 = np.asarray(s_pred, dtype=np.complex128).copy()
            s_c128[:, :, 0, 1] = s_c128[:, :, 1, 0]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ошибка модели '{mid}': {exc}") from exc
        ds_buf = io.BytesIO()
        np.savez(
            ds_buf,
            X=x_arr,
            f_hz=f_hz_arr,
            S=s_c128,
            filenames=np.asarray([f"{sample_id}.s2p"]),
        )
        content = ds_buf.getvalue()
        filename = f"{sample_id}_dataset.npz"
        media_type = "application/octet-stream"
    elif fmt == "json":
        info = _dataset_info_dict()
        info["sample_id"] = sample_id
        info["params"] = {name: val for name, val in zip(project.parameter_names, vec)}
        info["X_mm"] = vec
        content = (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        filename = f"{sample_id}_params.json"
        media_type = "application/json; charset=utf-8"
    else:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("geometry.csv", _geometry_csv_bytes())
            zf.writestr("frequency_hz.csv", _frequency_csv_bytes())
            zf.writestr("inputs.npz", _inputs_npz_bytes())
            zf.writestr(
                "dataset_info.json",
                (json.dumps(_dataset_info_dict(), ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            )
        content = zip_buf.getvalue()
        filename = f"{sample_id}_closed_test.zip"
        media_type = "application/zip"

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@app.post("/api/export-params", tags=["case01"])
def export_default_params(request: Request, payload: ExportParamsRequest) -> Response:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_export_params(project, payload)


@app.post("/api/filters/{filter_id}/export-params", tags=["filters"])
def export_filter_params(request: Request, filter_id: str, payload: ExportParamsRequest) -> Response:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_export_params(project, payload)


@app.get("/api/training-summary", tags=["case01"])
def get_training_summary(
    request: Request,
    model_id: str | None = Query(default=None),
    fold_id: str | None = Query(default=None),
) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_training_summary(project, request.app.state.fold_manager, model_id, fold_id)


@app.get("/api/filters/{filter_id}/training-summary", tags=["filters"])
def get_filter_training_summary(
    request: Request,
    filter_id: str,
    model_id: str | None = Query(default=None),
    fold_id: str | None = Query(default=None),
) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_training_summary(project, request.app.state.fold_manager, model_id, fold_id)


def _resolve_effective_fold_id(fold_id: str | None, split: str | None) -> str:
    if fold_id and fold_id.strip():
        return fold_id.strip()
    if split and split.strip():
        return split.strip()
    return BUILTIN_VAL_FOLD_ID


def _handle_eval_samples(
    project: FilterProject,
    fm: FoldManager,
    *,
    model_id: str | None,
    fold_id: str,
    category: str,
    limit: int,
    offset: int,
    q: str,
    sort_by: str,
    sort_dir: str,
    sse_min: float | None,
    sse_max: float | None,
    mae_min: float | None,
    mae_max: float | None,
    target_db_min: float | None,
    target_db_max: float | None,
    tz_mismatch_min: float | None,
    tz_mismatch_max: float | None,
    tz_count_diff_only: bool,
) -> dict[str, object]:
    try:
        fold_meta = fm.get_fold_meta(project, fold_id)
    except KeyError:
        return {
            "model_id": None,
            "fold_id": fold_id,
            "split": fold_id,
            "has_ground_truth": True,
            "evaluated": False,
            "category": category,
            "total_in_split": 0,
            "total_filtered": 0,
            "offset": offset,
            "limit": limit,
            "returned": 0,
            "has_more": False,
            "items": [],
            "histograms": {},
        }

    fold_has_gt = bool(fold_meta.get("has_ground_truth", True))
    mid = _resolve_model_id_optional(project.registry, model_id)
    if mid is None:
        return {
            "model_id": None,
            "fold_id": fold_id,
            "split": fold_id,
            "has_ground_truth": fold_has_gt,
            "evaluated": False,
            "category": category,
            "total_in_split": fold_meta["n_samples"],
            "total_filtered": 0,
            "offset": offset,
            "limit": limit,
            "returned": 0,
            "has_more": False,
            "items": [],
            "histograms": {},
        }
    diag = fm.get_diagnostics(project, fold_id, mid)
    if diag is None:
        return {
            "model_id": mid,
            "fold_id": fold_id,
            "split": fold_id,
            "has_ground_truth": fold_has_gt,
            "evaluated": False,
            "category": category,
            "total_in_split": fold_meta["n_samples"],
            "total_filtered": 0,
            "offset": offset,
            "limit": limit,
            "returned": 0,
            "has_more": False,
            "items": [],
            "histograms": {},
        }

    has_gt = bool(diag.get("has_ground_truth", fold_has_gt))
    if category == "all" or not has_gt:
        items = list(diag["samples"])
    else:
        items = list(diag["top_lists"][category])

    query_str = q.strip().lower()
    if query_str:
        items = [
            row
            for row in items
            if query_str in str(row["sample_id"]) or query_str in row["filename"].lower()
        ]

    if has_gt:
        if sse_min is not None:
            items = [row for row in items if row.get("sse") is not None and float(row["sse"]) >= sse_min]
        if sse_max is not None:
            items = [row for row in items if row.get("sse") is not None and float(row["sse"]) <= sse_max]
        if mae_min is not None:
            items = [row for row in items if row.get("mae_mag") is not None and float(row["mae_mag"]) >= mae_min]
        if mae_max is not None:
            items = [row for row in items if row.get("mae_mag") is not None and float(row["mae_mag"]) <= mae_max]
        if target_db_min is not None:
            items = [
                row
                for row in items
                if row.get("target_freq_db_diff") is not None and float(row["target_freq_db_diff"]) >= target_db_min
            ]
        if target_db_max is not None:
            items = [
                row
                for row in items
                if row.get("target_freq_db_diff") is not None and float(row["target_freq_db_diff"]) <= target_db_max
            ]
        if tz_mismatch_min is not None or tz_mismatch_max is not None:
            filtered_tz = []
            for row in items:
                tz_val = row.get("tz_mismatch_mhz")
                if tz_val is None:
                    continue
                tz_f = float(tz_val)
                if tz_mismatch_min is not None and tz_f < tz_mismatch_min:
                    continue
                if tz_mismatch_max is not None and tz_f > tz_mismatch_max:
                    continue
                filtered_tz.append(row)
            items = filtered_tz
        if tz_count_diff_only:
            items = [row for row in items if int(row.get("tz_count_diff") or 0) != 0]

    gt_only_sorts = {
        "sse",
        "mae_mag",
        "target_freq_db_diff",
        "passband_max_db_diff",
        "tz_mismatch_mhz",
        "tz_count_diff",
    }
    eff_sort_by = sort_by
    is_desc = sort_dir == "desc"
    if not has_gt and eff_sort_by in gt_only_sorts:
        eff_sort_by = "sample_id"
        is_desc = False

    if eff_sort_by == "filename":
        items.sort(key=lambda r: Path(r["filename"]).name.lower(), reverse=is_desc)
    else:
        items.sort(
            key=lambda r: (
                r.get(eff_sort_by) is None,
                (-float(r[eff_sort_by]) if is_desc else float(r[eff_sort_by]))
                if r.get(eff_sort_by) is not None
                else 0.0,
            )
        )

    total_filtered = len(items)
    page = items[offset : offset + limit]

    slim_items = [
        {
            "sample_id": r["sample_id"],
            "dataset_idx": r["dataset_idx"],
            "filename": Path(r["filename"]).name,
            "full_path": r["filename"],
            "sse": r.get("sse"),
            "mae_mag": r.get("mae_mag"),
            "target_freq_db_diff": r.get("target_freq_db_diff"),
            "passband_max_db_diff": r.get("passband_max_db_diff"),
            "tz_count_diff": r.get("tz_count_diff"),
            "tz_mismatch_mhz": r.get("tz_mismatch_mhz"),
            "tz_depth_diff_db": r.get("tz_depth_diff_db"),
            "s21_f0_db": r.get("s21_f0_db"),
            "max_sigma_max": r.get("max_sigma_max"),
            "is_passive": r.get("is_passive"),
            "tz_left_count": r.get("tz_left_count"),
            "tz_right_count": r.get("tz_right_count"),
            "tz_total_count": r.get("tz_total_count"),
        }
        for r in page
    ]

    return {
        "model_id": mid,
        "fold_id": fold_id,
        "split": fold_id,
        "has_ground_truth": has_gt,
        "evaluated": True,
        "category": category,
        "total_in_split": diag["n_samples"],
        "total_filtered": total_filtered,
        "offset": offset,
        "limit": limit,
        "returned": len(slim_items),
        "has_more": (offset + len(slim_items)) < total_filtered,
        "items": slim_items,
        "histograms": _extract_diag_histograms(diag),
    }


def _handle_eval_sample_detail(
    project: FilterProject,
    fm: FoldManager,
    sample_id: int,
    model_id: str | None,
    fold_id: str,
    compact: bool,
) -> JSONResponse:
    mid = _resolve_model_id(project.registry, model_id)
    try:
        ds = fm.get_fold_dataset(project, fold_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Фолд '{fold_id}' не найден.") from exc
    if ds is None:
        raise HTTPException(status_code=404, detail=f"Для фолда '{fold_id}' отсутствует датасет.")
    n = len(ds["filenames"])
    if sample_id < 0 or sample_id >= n:
        raise HTTPException(status_code=404, detail=f"sample_id={sample_id} вне диапазона [0, {n - 1}]")

    diag = fm.get_diagnostics(project, fold_id, mid)
    s_pred_all = fm.get_predictions(project, fold_id, mid)
    if diag is None or s_pred_all is None:
        raise HTTPException(
            status_code=404,
            detail=f"Модель '{mid}' ещё не оценена на фолде '{fold_id}'.",
        )

    row = diag["samples"][sample_id]
    x_vec = ds["X"][sample_id]
    s_pred = s_pred_all[sample_id]
    has_gt = bool(diag.get("has_ground_truth", True)) and ds.get("S_true") is not None

    params_dict = {
        name: round(float(val), 6)
        for name, val in zip(project.parameter_names, x_vec)
    }

    true_payload: dict[str, object] | None = None
    complex_error_payload: dict[str, object] | None = None
    if has_gt:
        s_true = ds["S_true"][sample_id]
        err_s11 = np.abs(s_pred[:, 0, 0] - s_true[:, 0, 0])
        err_s21 = np.abs(s_pred[:, 1, 0] - s_true[:, 1, 0])
        err_s22 = np.abs(s_pred[:, 1, 1] - s_true[:, 1, 1])
        err_rms = np.sqrt((err_s11**2 + err_s21**2 + err_s22**2) / 3.0)
        true_payload = {
            "s11_db": np.round(to_db_clipped(s_true[:, 0, 0]), 3).tolist(),
            "s21_db": np.round(to_db_clipped(s_true[:, 1, 0]), 3).tolist(),
            "s22_db": np.round(to_db_clipped(s_true[:, 1, 1]), 3).tolist(),
            "s11_phase_deg": phase_deg_with_breaks(s_true[:, 0, 0], decimals=2),
            "s21_phase_deg": phase_deg_with_breaks(s_true[:, 1, 0], decimals=2),
            "s22_phase_deg": phase_deg_with_breaks(s_true[:, 1, 1], decimals=2),
            "transmission_zeros": row.get("tz_true", {"left": [], "right": []}),
        }
        complex_error_payload = {
            "s11": np.round(err_s11, 5).tolist(),
            "s21": np.round(err_s21, 5).tolist(),
            "s22": np.round(err_s22, 5).tolist(),
            "rms": np.round(err_rms, 5).tolist(),
        }

    return JSONResponse(
        content={
            "model_id": mid,
            "fold_id": fold_id,
            "split": fold_id,
            "has_ground_truth": has_gt,
            "sample_id": sample_id,
            "dataset_idx": row["dataset_idx"],
            "filename": ds["filenames"][sample_id],
            "metrics": {
                "sse": row.get("sse"),
                "mae_mag": row.get("mae_mag"),
                "target_freq_db_diff": row.get("target_freq_db_diff"),
                "passband_max_db_diff": row.get("passband_max_db_diff"),
                "tz_count_diff": row.get("tz_count_diff"),
                "tz_mismatch_mhz": row.get("tz_mismatch_mhz"),
                "tz_depth_diff_db": row.get("tz_depth_diff_db"),
                "s21_f0_db": row.get("s21_f0_db"),
                "max_sigma_max": row.get("max_sigma_max"),
                "is_passive": row.get("is_passive"),
                "tz_left_count": row.get("tz_left_count"),
                "tz_right_count": row.get("tz_right_count"),
                "tz_total_count": row.get("tz_total_count"),
            },
            "params": params_dict,
            "geometry_mm": [round(float(v), 6) for v in x_vec],
            "f_ghz": [] if compact else ds["f_ghz"],
            "f0_ghz": project.target_freq_ghz,
            "true": true_payload,
            "pred": {
                "s11_db": np.round(to_db_clipped(s_pred[:, 0, 0]), 3).tolist(),
                "s21_db": np.round(to_db_clipped(s_pred[:, 1, 0]), 3).tolist(),
                "s22_db": np.round(to_db_clipped(s_pred[:, 1, 1]), 3).tolist(),
                "s11_phase_deg": phase_deg_with_breaks(s_pred[:, 0, 0], decimals=2),
                "s21_phase_deg": phase_deg_with_breaks(s_pred[:, 1, 0], decimals=2),
                "s22_phase_deg": phase_deg_with_breaks(s_pred[:, 1, 1], decimals=2),
                "transmission_zeros": row.get("tz_pred", {"left": [], "right": []}),
            },
            "complex_error": complex_error_payload,
        }
    )


@app.get("/api/eval/samples", tags=["case01"])
def get_eval_samples(
    request: Request,
    model_id: str | None = Query(default=None),
    fold_id: str | None = Query(default=None),
    split: str | None = Query(default=None),
    category: Literal["all", "best", "worst", "high_target_db_diff", "tz_mismatch"] = Query(default="all"),
    limit: int = Query(default=50, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    q: str = Query(default="", description="Поиск по sample_id или имени файла"),
    sort_by: Literal[
        "sample_id",
        "filename",
        "sse",
        "mae_mag",
        "target_freq_db_diff",
        "passband_max_db_diff",
        "tz_mismatch_mhz",
        "tz_count_diff",
        "s21_f0_db",
        "max_sigma_max",
        "tz_total_count",
    ] = Query(default="sse"),
    sort_dir: Literal["asc", "desc"] = Query(default="desc"),
    sse_min: float | None = Query(default=None),
    sse_max: float | None = Query(default=None),
    mae_min: float | None = Query(default=None),
    mae_max: float | None = Query(default=None),
    target_db_min: float | None = Query(default=None),
    target_db_max: float | None = Query(default=None),
    tz_mismatch_min: float | None = Query(default=None),
    tz_mismatch_max: float | None = Query(default=None),
    tz_count_diff_only: bool = Query(default=False),
) -> dict[str, object]:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_eval_samples(
        project,
        request.app.state.fold_manager,
        model_id=model_id,
        fold_id=_resolve_effective_fold_id(fold_id, split),
        category=category,
        limit=limit,
        offset=offset,
        q=q,
        sort_by=sort_by,
        sort_dir=sort_dir,
        sse_min=sse_min,
        sse_max=sse_max,
        mae_min=mae_min,
        mae_max=mae_max,
        target_db_min=target_db_min,
        target_db_max=target_db_max,
        tz_mismatch_min=tz_mismatch_min,
        tz_mismatch_max=tz_mismatch_max,
        tz_count_diff_only=tz_count_diff_only,
    )


@app.get("/api/filters/{filter_id}/eval/samples", tags=["filters"])
def get_filter_eval_samples(
    request: Request,
    filter_id: str,
    model_id: str | None = Query(default=None),
    fold_id: str | None = Query(default=None),
    split: str | None = Query(default=None),
    category: Literal["all", "best", "worst", "high_target_db_diff", "tz_mismatch"] = Query(default="all"),
    limit: int = Query(default=50, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    q: str = Query(default="", description="Поиск по sample_id или имени файла"),
    sort_by: Literal[
        "sample_id",
        "filename",
        "sse",
        "mae_mag",
        "target_freq_db_diff",
        "passband_max_db_diff",
        "tz_mismatch_mhz",
        "tz_count_diff",
        "s21_f0_db",
        "max_sigma_max",
        "tz_total_count",
    ] = Query(default="sse"),
    sort_dir: Literal["asc", "desc"] = Query(default="desc"),
    sse_min: float | None = Query(default=None),
    sse_max: float | None = Query(default=None),
    mae_min: float | None = Query(default=None),
    mae_max: float | None = Query(default=None),
    target_db_min: float | None = Query(default=None),
    target_db_max: float | None = Query(default=None),
    tz_mismatch_min: float | None = Query(default=None),
    tz_mismatch_max: float | None = Query(default=None),
    tz_count_diff_only: bool = Query(default=False),
) -> dict[str, object]:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_eval_samples(
        project,
        request.app.state.fold_manager,
        model_id=model_id,
        fold_id=_resolve_effective_fold_id(fold_id, split),
        category=category,
        limit=limit,
        offset=offset,
        q=q,
        sort_by=sort_by,
        sort_dir=sort_dir,
        sse_min=sse_min,
        sse_max=sse_max,
        mae_min=mae_min,
        mae_max=mae_max,
        target_db_min=target_db_min,
        target_db_max=target_db_max,
        tz_mismatch_min=tz_mismatch_min,
        tz_mismatch_max=tz_mismatch_max,
        tz_count_diff_only=tz_count_diff_only,
    )


@app.get("/api/eval/sample/{sample_id}", tags=["case01"])
def get_eval_sample_detail(
    request: Request,
    sample_id: int,
    model_id: str | None = Query(default=None),
    fold_id: str | None = Query(default=None),
    split: str | None = Query(default=None),
    compact: bool = Query(default=False),
) -> JSONResponse:
    project = _resolve_project(request.app.state, DEFAULT_FILTER_ID)
    return _handle_eval_sample_detail(
        project,
        request.app.state.fold_manager,
        sample_id,
        model_id,
        _resolve_effective_fold_id(fold_id, split),
        compact,
    )


@app.get("/api/filters/{filter_id}/eval/sample/{sample_id}", tags=["filters"])
def get_filter_eval_sample_detail(
    request: Request,
    filter_id: str,
    sample_id: int,
    model_id: str | None = Query(default=None),
    fold_id: str | None = Query(default=None),
    split: str | None = Query(default=None),
    compact: bool = Query(default=False),
) -> JSONResponse:
    project = _resolve_project(request.app.state, filter_id)
    return _handle_eval_sample_detail(
        project,
        request.app.state.fold_manager,
        sample_id,
        model_id,
        _resolve_effective_fold_id(fold_id, split),
        compact,
    )
