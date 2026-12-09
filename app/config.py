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
FOLD0_DIR = ARTIFACTS_DIR / "fold0"

ALLOW_TEST_EVAL = os.getenv("ALLOW_TEST_EVAL", "false").lower() == "true"
