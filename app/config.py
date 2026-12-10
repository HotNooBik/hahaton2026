"""Конфигурация путей и параметров веб-приложения (Кейс 01)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data")))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
PROJECTS_DIR = Path(os.getenv("PROJECTS_DIR", str(PROJECT_ROOT / "projects")))
FOLD0_DIR = ARTIFACTS_DIR / "fold0"


def _parse_optional_int(env_name: str, default: int | None) -> int | None:
    raw = os.getenv(env_name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned in ("", "none", "unlimited", "0", "-1"):
        return None
    return int(cleaned)


MAX_LOADED_MODELS = _parse_optional_int("MAX_LOADED_MODELS", None)
MAX_PRED_CACHE = _parse_optional_int("MAX_PRED_CACHE", None)
PREDICT_CACHE_MAX_MB = max(1, int(os.getenv("PREDICT_CACHE_MAX_MB", "2048")))
PREDICT_CACHE_SIZE = _parse_optional_int("PREDICT_CACHE_SIZE", None)
