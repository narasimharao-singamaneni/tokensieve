# TokenSieve — Multi-stage Dockerfile
# ─────────────────────────────────────
# Stage 1: Builder (install dependencies into a virtual env)
FROM python:3.12-slim AS builder

RUN pip install --no-cache-dir uv

WORKDIR /app

# Copy dependency specs first for layer caching
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY . .
RUN uv sync --frozen


# Stage 2: Runtime — minimal image, no build tools
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_SYNC=1

RUN useradd --create-home --shell /bin/bash tokensieve

WORKDIR /home/tokensieve/app

# Copy virtual env from builder
COPY --from=builder /app/.venv /app/.venv
# Copy project files
COPY --from=builder /app/app ./app
COPY --from=builder /app/main.py ./main.py
COPY --from=builder /app/README.md ./README.md

RUN chown -R tokensieve:tokensieve /home/tokensieve/app

USER tokensieve

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/home/tokensieve/app"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["curl", "-f", "http://localhost:8000/healthz"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]