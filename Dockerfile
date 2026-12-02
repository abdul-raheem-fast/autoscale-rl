# syntax=docker/dockerfile:1
# =============================================================================
# AutoScale-RL — single image for both the FastAPI inference service and the
# Streamlit console. Compose overrides the command for the UI container.
#
#   docker build -t autoscale-rl:latest .
#   docker run -p 8000:8000 autoscale-rl:latest
# =============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CONFIG_DIR=/app/configs \
    DEFAULT_MODEL_PATH=/app/models/dqn_policy.pt

WORKDIR /app

# curl is used by the container HEALTHCHECK and by the compose health gate.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Dependency layer first so code edits do not invalidate the wheel cache.
# The index args default to the official servers; CI uses the defaults, while a
# developer behind a slow link can pass a mirror without changing the file.
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-serve.txt ./
RUN python -m pip install --index-url "$PIP_INDEX_URL" \
        --extra-index-url "$PIP_EXTRA_INDEX_URL" \
        --timeout 300 --retries 10 \
        -r requirements.txt -r requirements-serve.txt

# Project metadata + source (editable install keeps the package importable
# without rebuilding the image when only Python files change).
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install -e . --no-deps

# Runtime assets: DVC-versioned configs + the local checkpoint fallback.
COPY configs ./configs
COPY models ./models
COPY ui ./ui
COPY docker ./docker

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 appuser \
    && chmod +x /app/docker/*.sh \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" || exit 1

# $PORT lets the same image run on Render/Railway/Cloud Run without overrides.
CMD ["sh", "-c", "uvicorn autoscale_rl.serving.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
