"""FastAPI-приложение для Кейса 01: мульти-модельный 3D/2D симулятор и лидерборд команды."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import struct
import threading
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import numpy as np

from app.config import (
    ALLOW_TEST_EVAL,
    ARTIFACTS_DIR,
    FOLD0_DIR,
    FRONTEND_DIST_DIR,
    MAX_LOADED_MODELS,
    MAX_PRED_CACHE,
    MODELS_DIR,
    PREDICT_CACHE_MAX_MB,
    PREDICT_CACHE_SIZE,
    STATIC_DIR,
    TEMPLATES_DIR,
)
from app.schemas import FavoriteModelRequest, ParameterMeta, PredictRequest, PredictResponse, PredictSweepRequest
from ml.reference import case01_reference as ref
from src.inference import phase_deg_with_breaks, to_db_clipped
from src.model_registry import ModelRegistry
from src.prediction_cache import PredictionCache, make_params_key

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
    registry = ModelRegistry(
        models_dir=MODELS_DIR,
        max_loaded=MAX_LOADED_MODELS,
        max_pred_cache=MAX_PRED_CACHE,
    )
    best_id = registry.get_best_model_id()
    best_model = registry.get_model(best_id)
    best_model.predict(ref.BASE_VALUES_MM)  # Warmup kernels once at startup
    try:
        registry.get_diagnostics(best_id)
    except FileNotFoundError:
        pass
    for entry in registry.list_models():
        if entry["has_history"]:
            registry.get_history(entry["model_id"])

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
    app.state.predict_cache = PredictionCache(
        max_entries=PREDICT_CACHE_SIZE,
        max_bytes=PREDICT_CACHE_MAX_MB * 1024 * 1024,
    )
    app.state.http_sweep_cancel = None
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
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=1)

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
        "favorite_model_id": registry.get_favorite_model_id(),
        "models": registry.list_models(),
    }


@app.post("/api/models/reload", tags=["models"])
def reload_models(request: Request) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    request.app.state.predict_cache.clear()
    models = registry.reload()
    best_id = registry.get_best_model_id() if models else None
    return {
        "status": "ok",
        "version": registry.version,
        "count": len(models),
        "best_model_id": best_id,
        "favorite_model_id": registry.get_favorite_model_id() if models else None,
        "models": models,
    }


@app.put("/api/models/favorite", tags=["models"])
def set_favorite_model(request: Request, payload: FavoriteModelRequest) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    registry.sync()
    try:
        fav_id = registry.set_favorite_model_id(payload.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Модель '{payload.model_id}' не найдена в реестре models/.") from exc
    return {
        "status": "ok",
        "version": registry.version,
        "favorite_model_id": fav_id,
        "best_model_id": registry.get_best_model_id(),
        "models": registry.list_models(),
    }


@app.post("/api/models/{model_id}/warmup", tags=["models"])
def warmup_model_endpoint(request: Request, model_id: str) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    mid = _resolve_model_id(registry, model_id)
    try:
        resolved_id, was_loaded, elapsed_ms = registry.warmup_model(mid, ref.BASE_VALUES_MM)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка прогрева модели '{mid}': {exc}") from exc
    return {
        "status": "ok",
        "model_id": resolved_id,
        "already_loaded": was_loaded,
        "warmup_ms": round(elapsed_ms, 2),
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
        "favorite_model_id": registry.get_favorite_model_id(),
        "models_version": registry.version,
        "models": registry.list_models(),
        "model": {
            "id": best_id,
            "name": best_entry["display_name"],
            "arch": best_entry["architecture"],
        },
    }


def _pack_ws_binary(header: dict[str, object], *chunks: bytes) -> bytes:
    """Pack `[uint32 header_len][padded UTF-8 JSON header][float32 chunks]` with 4-byte alignment."""
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_len = (-len(header_bytes)) % 4
    if pad_len:
        header_bytes += b" " * pad_len
    return struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(chunks)


def _predict_binary_cached(
    registry: ModelRegistry,
    cache: PredictionCache,
    model_id: str,
    vec: list[float],
    check_bounds: bool,
) -> tuple[dict[str, object], bytes, bool]:
    entry = registry.get_entry(model_id)
    model_version = str(entry.get("version", ""))
    key = (model_id, model_version, bool(check_bounds), make_params_key(vec))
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
    base_vec: list[float],
    param_name: str,
    step_mm: float,
    radius_steps: int | None = None,
) -> list[list[float]]:
    if param_name not in ref.PARAMETER_NAMES:
        raise ValueError(f"Неизвестный параметр: {param_name}")
    idx = ref.PARAMETER_NAMES.index(param_name)
    base_val = float(ref.BASE_VALUES_MM[idx])
    min_val = base_val - ref.MAX_DEVIATION_MM
    max_val = base_val + ref.MAX_DEVIATION_MM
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
    mid: str,
    cmp_id: str | None,
    param_name: str,
    vec: list[float],
) -> tuple[str, str | None, str, tuple[int, ...]]:
    q = list(make_params_key(vec))
    if param_name in ref.PARAMETER_NAMES:
        q[ref.PARAMETER_NAMES.index(param_name)] = 0
    return (mid, cmp_id, param_name, tuple(q))


def _run_sweep_chunk_sync(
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

    missing_vecs: list[list[float]] = []
    missing_keys = []
    for vec in chunk_vecs:
        key = (model_id, model_version, bool(check_bounds), make_params_key(vec))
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
    registry: ModelRegistry,
    cache: PredictionCache,
    mid: str,
    cmp_id: str | None,
    vec: list[float],
    check_bounds: bool,
) -> bool:
    p_key = make_params_key(vec)
    entry = registry.get_entry(mid)
    if not cache.has((mid, str(entry.get("version", "")), bool(check_bounds), p_key)):
        return False
    if cmp_id and cmp_id.strip() and cmp_id != mid:
        try:
            cmp_entry = registry.get_entry(cmp_id)
            if not cache.has((cmp_id, str(cmp_entry.get("version", "")), bool(check_bounds), p_key)):
                return False
        except Exception:
            return True
    return True


def _run_http_sweep_sync(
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
        computed += _run_sweep_chunk_sync(registry, cache, target_mid, [base_vec], check_bounds, cancel_ev)
    for target_mid in target_models:
        if cancel_ev.is_set():
            return computed
        computed += _run_sweep_chunk_sync(registry, cache, target_mid, vectors, check_bounds, cancel_ev)
    return computed


def _run_ws_predict_sync(
    registry: ModelRegistry,
    cache: PredictionCache,
    model_id: str | None,
    compare_model_id: str | None,
    vec: list[float],
    check_bounds: bool,
) -> tuple[dict[str, object], bytes, bytes]:
    mid = _resolve_model_id(registry, model_id)
    p_meta, p_bytes, _ = _predict_binary_cached(registry, cache, mid, vec, check_bounds)

    c_meta: dict[str, object] | None = None
    c_bytes = b""
    if compare_model_id and compare_model_id.strip() and compare_model_id != mid:
        try:
            cmp_id = _resolve_model_id(registry, compare_model_id)
            c_meta, c_bytes, _ = _predict_binary_cached(registry, cache, cmp_id, vec, check_bounds)
        except Exception:
            c_meta = None
            c_bytes = b""

    return {"primary": p_meta, "compare": c_meta}, p_bytes, c_bytes


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket) -> None:
    await websocket.accept()
    registry: ModelRegistry = websocket.app.state.registry
    cache: PredictionCache = websocket.app.state.predict_cache
    send_lock = asyncio.Lock()
    live_idle_event = asyncio.Event()
    live_idle_event.set()
    sweep_task: asyncio.Task[None] | None = None
    sweep_cancel: threading.Event | None = None
    active_sweep_ctx: tuple[str, str | None, str, tuple[int, ...]] | None = None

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
        mid: str,
        cmp_id: str | None,
        param_name: str,
        base_vec: list[float],
        vectors: list[list[float]],
        sweep_ctx: tuple[str, str | None, str, tuple[int, ...]],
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
                    registry,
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
                    registry,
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
                if msg_type == "warmup":
                    mid = _resolve_model_id(registry, msg.get("model_id"))
                    resolved_id, was_loaded, elapsed_ms = await asyncio.to_thread(
                        registry.warmup_model, mid, ref.BASE_VALUES_MM
                    )
                    await send_json_locked(
                        {
                            "type": "warmup_ok",
                            "req_id": req_id,
                            "model_id": resolved_id,
                            "already_loaded": was_loaded,
                            "warmup_ms": round(elapsed_ms, 2),
                        }
                    )
                elif msg_type == "predict":
                    req = PredictRequest(
                        model_id=msg.get("model_id"),
                        params=msg.get("params"),
                        geometry_mm=msg.get("geometry_mm"),
                        check_bounds=bool(msg.get("check_bounds", True)),
                    )
                    vec = req.to_vector()
                    mid = _resolve_model_id(registry, req.model_id)
                    cmp_raw = msg.get("compare_model_id")
                    cmp_id: str | None = None
                    if isinstance(cmp_raw, str) and cmp_raw.strip() and cmp_raw.strip() != mid:
                        try:
                            cmp_id = _resolve_model_id(registry, cmp_raw.strip())
                        except HTTPException:
                            cmp_id = None

                    is_hit = _is_ws_predict_cached(registry, cache, mid, cmp_id, vec, req.check_bounds)
                    if not is_hit:
                        if active_sweep_ctx is not None:
                            cur_ctx = _sweep_context_key(mid, cmp_id, active_sweep_ctx[2], vec)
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
                        model_id=msg.get("model_id"),
                        params=msg.get("params"),
                        geometry_mm=msg.get("geometry_mm"),
                        check_bounds=bool(msg.get("check_bounds", True)),
                    )
                    vec = req.to_vector()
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
                    vectors = _build_sweep_vectors(vec, param_name, step_mm, radius_steps)

                    sweep_ctx = _sweep_context_key(mid, cmp_id, param_name, vec)
                    active_sweep_ctx = sweep_ctx
                    sweep_cancel = threading.Event()
                    sweep_task = asyncio.create_task(
                        run_sweep_job(
                            req_id=req_id,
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


@app.post("/api/predict", response_model=None, responses={200: {"model": PredictResponse}}, tags=["case01"])
def predict(request: Request, payload: PredictRequest) -> Response | dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    cache: PredictionCache = request.app.state.predict_cache
    mid = _resolve_model_id(registry, payload.model_id)
    try:
        vec = payload.to_vector()
        if payload.compact:
            meta, payload_bytes, was_cached = _predict_binary_cached(
                registry, cache, mid, vec, payload.check_bounds
            )
            return JSONResponse(content=_binary_parts_to_compact_json(meta, payload_bytes, cached=was_cached))
        model = registry.get_model(mid)
        result = model.predict_detailed(vec, check_bounds=payload.check_bounds, compact=False)
        return PredictResponse(**result).model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка модели '{mid}': {exc}") from exc


@app.post("/api/predict/sweep", tags=["case01"])
def schedule_predict_sweep(
    request: Request,
    payload: PredictSweepRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, object]:
    registry: ModelRegistry = request.app.state.registry
    cache: PredictionCache = request.app.state.predict_cache
    mid = _resolve_model_id(registry, payload.model_id)
    try:
        vec = payload.to_vector()
        vectors = _build_sweep_vectors(vec, payload.param_name, payload.step_mm, payload.radius_steps)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    target_models = [mid]
    cmp_raw = payload.compare_model_id
    if cmp_raw and cmp_raw.strip() and cmp_raw.strip() != mid:
        try:
            target_models.append(_resolve_model_id(registry, cmp_raw.strip()))
        except HTTPException:
            pass

    prev_cancel: threading.Event | None = getattr(request.app.state, "http_sweep_cancel", None)
    if prev_cancel is not None:
        prev_cancel.set()

    cancel_ev = threading.Event()
    request.app.state.http_sweep_cancel = cancel_ev
    background_tasks.add_task(
        _run_http_sweep_sync,
        registry,
        cache,
        target_models,
        vec,
        vectors,
        payload.check_bounds,
        cancel_ev,
    )
    return {
        "status": "scheduled",
        "param_name": payload.param_name,
        "total_points": len(vectors),
    }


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
    error_histograms: dict[str, object] = {}
    for entry in registry.list_models():
        eid = entry["model_id"]
        if entry["has_history"]:
            hist = registry.get_history(eid)
            if hist:
                histories[eid] = [
                    {"epoch": row["epoch"], "val_r2": round(float(row["val_r2"]), 6)}
                    for row in hist
                    if "val_r2" in row
                ]
        if entry["is_evaluated"]:
            try:
                model_diag = registry.get_diagnostics(eid)
                error_histograms[eid] = model_diag["histograms"]
            except FileNotFoundError:
                pass

    return {
        "best_model_id": registry.get_best_model_id(),
        "favorite_model_id": registry.get_favorite_model_id(),
        "selected_model_id": mid,
        "selected_model": selected_entry,
        "model_card_md": registry.get_model_card(mid),
        "models_version": registry.version,
        "models": registry.list_models(),
        "svd_audit": request.app.state.svd_audit,
        "histories": histories,
        "error_histograms": error_histograms,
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
    _check_split_access(split)
    registry: ModelRegistry = request.app.state.registry
    mid = _resolve_model_id(registry, model_id)
    try:
        diag = registry.get_diagnostics(mid)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if category == "all":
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

    if sse_min is not None:
        items = [row for row in items if float(row["sse"]) >= sse_min]
    if sse_max is not None:
        items = [row for row in items if float(row["sse"]) <= sse_max]
    if mae_min is not None:
        items = [row for row in items if float(row["mae_mag"]) >= mae_min]
    if mae_max is not None:
        items = [row for row in items if float(row["mae_mag"]) <= mae_max]
    if target_db_min is not None:
        items = [row for row in items if float(row["target_freq_db_diff"]) >= target_db_min]
    if target_db_max is not None:
        items = [row for row in items if float(row["target_freq_db_diff"]) <= target_db_max]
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
        items = [row for row in items if int(row.get("tz_count_diff", 0)) != 0]

    is_desc = sort_dir == "desc"
    if sort_by == "filename":
        items.sort(key=lambda r: Path(r["filename"]).name.lower(), reverse=is_desc)
    elif sort_by == "tz_mismatch_mhz":
        items.sort(
            key=lambda r: (
                r.get("tz_mismatch_mhz") is None,
                (-float(r["tz_mismatch_mhz"]) if is_desc else float(r["tz_mismatch_mhz"]))
                if r.get("tz_mismatch_mhz") is not None
                else 0.0,
            )
        )
    else:
        items.sort(key=lambda r: float(r[sort_by]), reverse=is_desc)

    total_filtered = len(items)
    page = items[offset : offset + limit]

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
        for r in page
    ]

    return {
        "model_id": mid,
        "split": split,
        "category": category,
        "total_in_split": diag["n_samples"],
        "total_filtered": total_filtered,
        "offset": offset,
        "limit": limit,
        "returned": len(slim_items),
        "has_more": (offset + len(slim_items)) < total_filtered,
        "items": slim_items,
        "histograms": diag["histograms"],
    }


@app.get("/api/eval/sample/{sample_id}", tags=["case01"])
def get_eval_sample_detail(
    request: Request,
    sample_id: int,
    model_id: str | None = Query(default=None),
    split: Literal["val", "internal_test"] = Query(default="val"),
    compact: bool = Query(default=False),
) -> JSONResponse:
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

    return JSONResponse(
        content={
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
            "f_ghz": [] if compact else val_data["f_ghz"],
            "f0_ghz": 12.73,
            "true": {
                "s11_db": np.round(to_db_clipped(s_true[:, 0, 0]), 3).tolist(),
                "s21_db": np.round(to_db_clipped(s_true[:, 1, 0]), 3).tolist(),
                "s22_db": np.round(to_db_clipped(s_true[:, 1, 1]), 3).tolist(),
                "s11_phase_deg": phase_deg_with_breaks(s_true[:, 0, 0], decimals=2),
                "s21_phase_deg": phase_deg_with_breaks(s_true[:, 1, 0], decimals=2),
                "s22_phase_deg": phase_deg_with_breaks(s_true[:, 1, 1], decimals=2),
                "transmission_zeros": row["tz_true"],
            },
            "pred": {
                "s11_db": np.round(to_db_clipped(s_pred[:, 0, 0]), 3).tolist(),
                "s21_db": np.round(to_db_clipped(s_pred[:, 1, 0]), 3).tolist(),
                "s22_db": np.round(to_db_clipped(s_pred[:, 1, 1]), 3).tolist(),
                "s11_phase_deg": phase_deg_with_breaks(s_pred[:, 0, 0], decimals=2),
                "s21_phase_deg": phase_deg_with_breaks(s_pred[:, 1, 0], decimals=2),
                "s22_phase_deg": phase_deg_with_breaks(s_pred[:, 1, 1], decimals=2),
                "transmission_zeros": row["tz_pred"],
            },
            "complex_error": {
                "s11": np.round(err_s11, 5).tolist(),
                "s21": np.round(err_s21, 5).tolist(),
                "s22": np.round(err_s22, 5).tolist(),
                "rms": np.round(err_rms, 5).tolist(),
            },
        }
    )
