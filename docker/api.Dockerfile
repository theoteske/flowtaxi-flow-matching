FROM python:3.11-slim AS builder

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

# README.md is required because pyproject.toml references it.
COPY pyproject.toml uv.lock README.md ./

RUN uv sync --frozen --no-dev --extra api --no-install-project

COPY src ./src
COPY services ./services

RUN uv sync --frozen --no-dev --extra api


FROM python:3.11-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash appuser

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser services ./services
COPY --chown=appuser:appuser models/production ./models/production

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app/src:/app"
ENV PYTHONUNBUFFERED=1
ENV FLOWTAXI_MODEL_DIR=/app/models/production
ENV PORT=8080

USER appuser

EXPOSE 8080

CMD ["sh", "-c", "uvicorn services.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
