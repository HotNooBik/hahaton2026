FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/workspace/.venv/bin:$PATH"

WORKDIR /workspace

COPY pyproject.toml uv.lock .python-version ./

# Базовые зависимости веб-сервиса (FastAPI, Jinja2, NumPy, SciPy, scikit-rf).
# Если нужен полный CUDA-стек внутри контейнера: --build-arg INSTALL_ML=true
ARG INSTALL_ML=false
RUN if [ "$INSTALL_ML" = "true" ]; then \
      uv sync --locked --no-default-groups --group ml --no-install-project; \
    else \
      uv sync --locked --no-default-groups --no-install-project; \
    fi

# По умолчанию доставляем лёгкий CPU-only PyTorch (~200 МБ) и scikit-learn для произвольных моделей команды.
ARG INSTALL_RUNTIME_ML=true
RUN if [ "$INSTALL_RUNTIME_ML" = "true" ] && [ "$INSTALL_ML" != "true" ]; then \
      uv pip install --python /workspace/.venv/bin/python --no-cache scikit-learn && \
      uv pip install --python /workspace/.venv/bin/python --no-cache \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        --index-strategy unsafe-best-match \
        "torch==2.15.0+cpu"; \
    fi

COPY app ./app
COPY ml ./ml
COPY src ./src

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
