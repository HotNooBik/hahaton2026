# hahaton2026
Кончились хиханьки хаханьки

Здарова барни

## Python-среда через uv

Проект использует Python 3.14. Для повторного развёртывания среды установите
[`uv`](https://docs.astral.sh/uv/) и выполните из корня репозитория:

```bash
uv sync --locked
```

Команда создаст `.venv` и установит зависимости из `uv.lock`. Запуск скриптов:

```bash
uv run python case01_reference.py --self-check
uv run python case02_reference.py --self-check
```

Запуск JupyterLab:

```bash
uv run jupyter lab
```

Для ноутбуков можно выбрать ядро `.venv` или ядро с именем
`Python (hahaton2026 / uv)`.