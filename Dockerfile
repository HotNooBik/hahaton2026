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

# По умолчанию устанавливаются только зависимости веб-сервиса и расчётов (без torch/jupyter).
# Чтобы включить PyTorch внутри контейнера: docker compose build --build-arg INSTALL_ML=true
ARG INSTALL_ML=false
RUN if [ "$INSTALL_ML" = "true" ]; then \
      uv sync --locked --no-default-groups --group ml --no-install-project; \
    else \
      uv sync --locked --no-default-groups --no-install-project; \
    fi

COPY app ./app
COPY ml ./ml

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
