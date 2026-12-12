# =============================================================================
# Stage 1: Builder - install pinned dependencies into an isolated virtualenv
# =============================================================================
FROM python:3.10-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /build/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /build/requirements.txt

# =============================================================================
# Stage 2: Runtime - lightweight non-root container
# =============================================================================
FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app" \
    MPLCONFIGDIR="/tmp/matplotlib"

WORKDIR /app

RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid appgroup --shell /bin/bash --create-home appuser

COPY --from=builder /opt/venv /opt/venv

COPY api/ /app/api/
COPY ml_core/ /app/ml_core/
COPY config/ /app/config/
COPY tests/ /app/tests/
COPY scripts/ /app/scripts/
COPY pytest.ini /app/pytest.ini
COPY pyproject.toml /app/pyproject.toml
COPY requirements.txt /app/requirements.txt

RUN mkdir -p /app/data /app/artifacts /app/logs /tmp/matplotlib && \
    chown -R appuser:appgroup /app /tmp/matplotlib

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
