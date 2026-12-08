# hahaton2026

Прототип решения кейсов ИФ СО РАН по моделированию и извлечению параметров 12-резонаторного СВЧ-фильтра Ku-диапазона (12.73 ГГц).

## Структура проекта

```text
hahaton2026/
├── app/                   # Веб-приложение на FastAPI
│   ├── main.py            # Точка входа (/, /health, /static, /api)
│   ├── routes.py          # API-эндпоинты для Кейса 01 и Кейса 02
│   ├── config.py          # Пути к данным, артефактам и статике
│   └── static/
│       └── index.html     # Главная страница (демо-заглушка СВЧ-фильтра)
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

## Запуск веб-приложения через Docker Compose

```bash
docker compose up -d --build
```

Полезные команды:

```bash
docker compose logs -f web   # логи сервиса
docker compose down          # остановка контейнера
```

После запуска сервис слушает `127.0.0.1:8000`:
- Главная страница: `http://localhost:8000/`
- Интерактивная документация API (Swagger): `http://localhost:8000/docs`
- Проверка состояния: `http://localhost:8000/health`

### Подключение через VS Code Server Port Forwarding

1. Запустите контейнер командой `docker compose up -d --build`.
2. В VS Code откройте панель **Ports** (внизу рядом с Terminal / Output) и нажмите **Forward a Port** → укажите порт `8000` (обычно VS Code подхватывает его автоматически).
3. Откройте локальный адрес `http://localhost:8000` в браузере на вашем ПК.

> По умолчанию Docker-образ собирается без PyTorch и JupyterLab для быстрой сборки. Когда потребуется инференс PyTorch внутри контейнера, соберите образ с флагом:
> `docker compose build --build-arg INSTALL_ML=true`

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
