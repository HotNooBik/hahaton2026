# hahaton2026

Прототип решения кейсов ИФ СО РАН по моделированию и извлечению параметров 12-резонаторного СВЧ-фильтра Ku-диапазона (12.73 ГГц).

## Структура проекта

```text
hahaton2026/
├── app/                   # Веб-приложение на FastAPI
│   ├── main.py            # Точка входа (/, /results, /health, /api, раздача SPA)
│   ├── schemas.py         # Pydantic-схемы API
│   ├── config.py          # Пути к данным, артефактам и frontend/dist
│   └── templates/         # Резервные Jinja2-шаблоны (если frontend/dist не собран)
├── frontend/              # SPA-фронтенд (Vite + React + TS + R3F + uPlot)
│   ├── src/               # Исходники симулятора и лидерборда
│   ├── Dockerfile         # Dev/Build контейнер фронтенда (Node 22)
│   └── vite.config.ts     # HMR dev-сервер (:5173) с прокси /api -> :8000
├── ml/                    # Алгоритмы и модели решения кейсов
│   ├── case01.py          # Интерфейс суррогатной модели (Кейс 01)
│   ├── case02.py          # Интерфейс извлечения M и Q_u + forward_s (Кейс 02)
│   └── reference/         # Официальные скрипты проверок организаторов
│       ├── case01_reference.py
│       └── case02_reference.py
├── data/                  # Датасеты (.s2p) — игнорируется в git
├── artifacts/             # Веса моделей, скейлеры, разбиения — игнорируется в git
├── docs/                  # Описание кейсов и статьи
├── sandbox/               # Ноутбуки для экспериментов
├── Dockerfile             # Образ FastAPI-сервиса
└── docker-compose.yml     # Локальный запуск веб-приложения
```

## Быстрый старт после `git clone` (для жюри и локального запуска)

Бинарные веса моделей и валидационная выборка не хранятся в git — они опубликованы в **GitHub Releases** и скачиваются одной командой (требуется только стандартный Python 3, без дополнительных зависимостей):

```bash
git clone https://github.com/HotNooBik/hahaton2026.git
cd hahaton2026

# Полный набор: все 10 суррогатных моделей лидерборда + 1000 валидационных примеров (~850 МБ)
python3 scripts/download_assets.py

# Или быстрый старт: только лучшая модель + 1000 валидационных примеров (~104 МБ)
# python3 scripts/download_assets.py --best-only

docker compose up -d --build
```

Скрипт [scripts/download_assets.py](scripts/download_assets.py) автоматически проверяет контрольные суммы SHA-256 по [scripts/release_manifest.json](scripts/release_manifest.json) и раскладывает веса в `models/` и компактную валидационную выборку в `artifacts/val_dataset.npz`. Если репозиторий приватный, передайте переменную `GITHUB_TOKEN`.

### Как пересобрать и обновить ассеты в GitHub Releases (для команды)

```bash
# Упаковать веса всех моделей и компактный val_dataset.npz в release_assets/ + обновить scripts/release_manifest.json
./.venv/bin/python scripts/pack_release_assets.py --tag v1.0-assets

# Загрузить уже собранные файлы из release_assets/ в GitHub Release через API (либо вручную перетащить в Releases UI)
GITHUB_TOKEN=<ваш_токен> ./.venv/bin/python scripts/pack_release_assets.py --tag v1.0-assets --upload-only
```

## Запуск веб-приложения через Docker Compose

```bash
docker compose up -d --build
```

Полезные команды:

```bash
docker compose logs -f web   # логи сервиса
docker compose down          # остановка контейнера
```

После запуска доступны сервисы:
- **Фронтенд (Vite dev с автообновлением / HMR):** `http://localhost:5173/` (и `/results`)
- **Бэкенд FastAPI и Swagger API:** `http://localhost:8000/docs`, `/health` (а также раздаёт `frontend/dist`, если выполнена сборка `npm run build`)

### Подключение через VS Code Server Port Forwarding

1. Запустите контейнеры командой `docker compose up -d --build`.
2. В VS Code откройте панель **Ports** и пробросьте порт `5173` (для dev-фронтенда с HMR) и `8000` (для API).
3. Откройте локальный адрес `http://localhost:5173` в браузере на вашем ПК.

> По умолчанию Docker-образ собирается без PyTorch и JupyterLab для быстрой сборки. Когда потребуется инференс PyTorch внутри контейнера, соберите образ с флагом:
> `docker compose build --build-arg INSTALL_ML=true`

## Локальная разработка фронтенда (без Docker)

```bash
cd frontend
npm ci
npm run dev
```

Dev-сервер поднимется на `http://127.0.0.1:5173` с автоматическим обновлением страницы (HMR) при правках и проксированием `/api` на `http://127.0.0.1:8000`.
Для production-сборки (после чего FastAPI сам отдаёт собранный SPA на `:8000`):

```bash
cd frontend
npm run check   # typecheck + eslint
npm run build   # сборка в frontend/dist
```

## Локальная Python-среда через uv

Проект использует Python 3.14. Для развёртывания полной среды (включая `torch` и `jupyterlab`) выполните из корня репозитория:

```bash
uv sync --locked
```

Запуск проверок reference-скриптов:

```bash
uv run python ml/reference/case01_reference.py --self-check
uv run python ml/reference/case02_reference.py --self-check
```

Локальный запуск FastAPI без Docker:

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Запуск JupyterLab:

```bash
uv run jupyter lab
```

Для ноутбуков можно выбрать ядро `.venv` или ядро `Python (hahaton2026 / uv)`.
