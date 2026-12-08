"""Точка входа FastAPI веб-приложения для кейса хакатона (ИФ СО РАН)."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import INDEX_HTML, STATIC_DIR
from app.routes import router as api_router

app = FastAPI(
    title="Ku-Band СВЧ-фильтр — Хакатон 2026 (ИФ СО РАН)",
    description="Веб-прототип и API для Кейса 01 (суррогатная модель) и Кейса 02 (извлечение матрицы связи).",
    version="0.1.0",
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.include_router(api_router)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Главная страница веб-приложения (пока заглушка на базе filter_studio_demo.html)."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Главная страница app/static/index.html не найдена.")
    return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")


@app.get("/health", tags=["system"])
def health() -> dict[str, object]:
    """Проверка состояния сервиса (используется Docker healthcheck)."""
    return {"status": "ok", "index_ready": INDEX_HTML.exists()}
