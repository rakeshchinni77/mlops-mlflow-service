FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /mlflow

RUN groupadd --gid 1000 mlflowgroup && \
    useradd --uid 1000 --gid mlflowgroup --shell /bin/bash --create-home mlflowuser && \
    mkdir -p /mlflow/artifacts && \
    chown -R mlflowuser:mlflowgroup /mlflow

COPY requirements.txt /mlflow/requirements.txt
RUN pip install --no-cache-dir -r /mlflow/requirements.txt

USER mlflowuser

EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=12 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=5)" || exit 1

CMD ["sh", "-c", "mlflow server --backend-store-uri \"${MLFLOW_BACKEND_STORE_URI}\" --artifacts-destination \"${MLFLOW_ARTIFACT_ROOT:-/mlflow/artifacts}\" --serve-artifacts --host 0.0.0.0 --port 5000"]
