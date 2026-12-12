# MLOps Experiment Tracking and Model Registry Service

A containerized, production-ready MLOps platform built with **MLflow**, **PostgreSQL**, **FastAPI**, **Scikit-learn**, and **Docker Compose** to manage the end-to-end machine learning lifecycle on the **MNIST** digit classification dataset.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Technology Stack](#2-technology-stack)
3. [System Architecture](#3-system-architecture)
4. [Folder Structure](#4-folder-structure)
5. [Prerequisites](#5-prerequisites)
6. [Local Environment Setup](#6-local-environment-setup)
7. [Docker Deployment](#7-docker-deployment)
8. [Running Training & Hyperparameter Experiments](#8-running-training--hyperparameter-experiments)
9. [Model Registration & Promotion Workflow](#9-model-registration--promotion-workflow)
10. [API Documentation & Examples](#10-api-documentation--examples)
11. [Testing & Coverage](#11-testing--coverage)
12. [CI/CD Pipeline](#12-cicd-pipeline)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project Overview

This service provides:
- **Centralized Experiment Tracking**: MLflow Tracking Server backed by PostgreSQL for metadata/registry and a persistent artifact volume with HTTP artifact proxy (`--serve-artifacts`).
- **Reproducible MNIST Pipeline**: Deterministic loading, caching, and leak-free splitting of the genuine `mnist_784` dataset with stateless `[0, 255] -> [0.0, 1.0]` pixel normalization.
- **Automated Hyperparameter Search**: `ml_core/run_experiments.py` orchestrates 12 distinct `SGDClassifier` runs, ranks `FINISHED` runs by `val_accuracy`, and registers the top model as `MNISTClassifier` in `Staging`.
- **Model Governance**: Controlled promotion from `Staging` to `Production` (archiving previous `Production` versions) via CLI or `POST /models/promote`.
- **RESTful FastAPI Service**: Endpoints for health checks, asynchronous training, job status tracking, experiment inspection, registry inspection, model promotion, and `Production` inference.

---

## 2. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ (Docker runtime: Python 3.10-slim) |
| **ML & Data** | Scikit-learn (`SGDClassifier`), NumPy, Pandas, Matplotlib |
| **MLOps** | MLflow `2.17.2` (Tracking Server, Artifact Proxy, Model Registry) |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| **Database** | PostgreSQL 13, `psycopg2-binary` |
| **Testing** | Pytest, HTTPX (`TestClient`), `pytest-cov`, `pytest-asyncio` |
| **Infrastructure** | Docker, Docker Compose, GitHub Actions |

---

## 3. System Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the complete Mermaid architecture diagram and design rationale.

- **PostgreSQL (`postgres:5432`)**: Internal metadata store for MLflow experiments, runs, parameters, metrics, and Model Registry tables.
- **MLflow Tracking Server (`mlflow_server:5000`)**: Exposed on `http://localhost:5000` (UI + Tracking API + Artifact Proxy).
- **FastAPI Service (`api:8000`)**: Exposed on `http://localhost:8000` (REST API + Swagger UI at `http://localhost:8000/docs`).

---

## 4. Folder Structure

```text
mlops-mlflow-service/
├── .github/workflows/ci.yml      # Automated CI pipeline (lint, unit, Docker integration)
├── api/
│   ├── core/                     # Settings, logging, centralized exception handlers
│   ├── routes/                   # FastAPI endpoint routers
│   ├── schemas/                  # Pydantic request/response schemas
│   ├── services/                 # MLflow client, training, registry, inference services
│   ├── utils/                    # Input validators and image preprocessing
│   ├── main.py                   # FastAPI app factory and lifespan
│   └── Dockerfile                # Multi-stage non-root production container
├── ml_core/
│   ├── data/                     # MNIST dataset downloader/cache and preprocessing
│   ├── model_config.py           # Hyperparameters, YAML config, shared MLflow helpers
│   ├── train.py                  # Standalone CLI training script
│   ├── evaluate.py               # Metrics, confusion matrix PNG, classification report
│   ├── run_experiments.py        # 12-run hyperparameter tuning + Staging registration
│   └── register_model.py         # Model registration and Production promotion CLI
├── mlflow_server/
│   ├── Dockerfile                # Containerized MLflow server with PostgreSQL support
│   └── requirements.txt
├── config/
│   ├── experiment_config.yaml    # Dataset, defaults, and 12-config search space
│   └── logging_config.yaml       # Structured logging configuration
├── scripts/
│   ├── wait_for_mlflow.py        # Polls MLflow /health readiness
│   └── verify_environment.py     # Validates dependencies, dirs, and config
├── tests/                        # Unit tests (mocked) & integration tests (live MLflow)
├── docker-compose.yml            # Multi-service orchestration
├── .env.example                  # Safe environment variable template
├── pyproject.toml
├── requirements.txt
├── pytest.ini
├── ARCHITECTURE.md
└── README.md
```

---

## 5. Prerequisites

- **Docker Desktop** (or Docker Engine + Docker Compose v2)
- **Python 3.10 or 3.11** (for local execution outside Docker)
- **Git**

---

## 6. Local Environment Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/rakeshchinni77/mlops-mlflow-service.git
   cd mlops-mlflow-service
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   > For running Python scripts directly on your host against Dockerized MLflow, set `MLFLOW_TRACKING_URI=http://localhost:5000` in `.env`. Inside Docker Compose, the `api` container automatically uses `http://mlflow_server:5000`.

3. **Create and activate a virtual environment**:
   ```bash
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

4. **Install dependencies and verify environment**:
   ```bash
   pip install -r requirements.txt
   python scripts/verify_environment.py
   ```

---

## 7. Docker Deployment

Bring up PostgreSQL, MLflow Tracking Server, and the FastAPI service with a single command:

```bash
docker-compose up -d --build
```

Verify service health and logs:

```bash
docker-compose ps
docker-compose logs mlflow_server
docker-compose logs api
```

Access the web interfaces:
- **FastAPI Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **FastAPI Health Check**: [http://localhost:8000/health](http://localhost:8000/health)
- **MLflow Tracking & Registry UI**: [http://localhost:5000](http://localhost:5000)

---

## 8. Running Training & Hyperparameter Experiments

### Single Training Run

Run locally or inside the `api` container:

```bash
# Inside Docker
docker-compose exec api python -m ml_core.train --alpha 0.0001 --max-iter 100 --penalty l2

# Or locally (with MLFLOW_TRACKING_URI=http://localhost:5000)
python -m ml_core.train --alpha 0.0001 --max-iter 100 --penalty l2 --random-state 42
```

### Hyperparameter Tuning (10+ Runs & Staging Registration)

Execute the automated search across all 12 configurations in `config/experiment_config.yaml`:

```bash
docker-compose exec api python -m ml_core.run_experiments
```

This script:
1. Runs 12 distinct `SGDClassifier` hyperparameter configurations.
2. Logs parameters, `val_accuracy`, `test_accuracy`, `precision`, `recall`, `f1_score`, `confusion_matrix_*.png`, `classification_report_*.txt/.json`, and the `sklearn` model artifact to MLflow.
3. Selects the best `FINISHED` run by `val_accuracy`.
4. Registers the winning model as `MNISTClassifier` and transitions it to `Staging`.

---

## 9. Model Registration & Promotion Workflow

After `run_experiments` stages `MNISTClassifier`, promote the candidate version to `Production`:

### Option A — via CLI

```bash
docker-compose exec api python -m ml_core.register_model --promote
```

### Option B — via REST API

```bash
curl -X POST http://localhost:8000/models/promote \
  -H "Content-Type: application/json" \
  -d '{"model_name": "MNISTClassifier", "archive_existing_production": true}'
```

Promoting safely transitions the selected `Staging` version to `Production`, sets the `champion` alias, and moves any prior `Production` version to `Archived`.

---

## 10. API Documentation & Examples

### `GET /health`
Check API readiness and MLflow Tracking Server connectivity.

```bash
curl http://localhost:8000/health
```
```json
{
  "status": "healthy",
  "service": "MLOps Experiment Tracking and Model Registry Service",
  "version": "1.0.0",
  "environment": "production",
  "mlflow_connected": true,
  "mlflow_tracking_uri": "http://mlflow_server:5000",
  "timestamp": "2026-12-12T08:00:00Z"
}
```

### `POST /train`
Initiate an asynchronous MLflow-tracked MNIST training run.

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "alpha": 0.0001,
    "max_iter": 100,
    "penalty": "l2",
    "loss": "log_loss",
    "random_state": 42
  }'
```
```json
{
  "message": "Training initiated",
  "run_id": "a1b2c3d4e5f64789a0b1c2d3e4f5a6b7",
  "experiment_id": "1",
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "RUNNING"
}
```

### `GET /jobs/{job_id}`
Poll background training job status.

```bash
curl http://localhost:8000/jobs/550e8400-e29b-41d4-a716-446655440000
```
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "run_id": "a1b2c3d4e5f64789a0b1c2d3e4f5a6b7",
  "experiment_id": "1",
  "status": "COMPLETED",
  "started_at": "2026-12-12T08:01:00Z",
  "completed_at": "2026-12-12T08:01:08Z",
  "error": null,
  "metrics": {
    "accuracy": 0.905,
    "val_accuracy": 0.912,
    "test_accuracy": 0.905
  }
}
```

### `GET /experiments`
List all active MLflow experiments and their top-performing runs.

```bash
curl http://localhost:8000/experiments
```
```json
{
  "experiments": [
    {
      "experiment_id": "1",
      "name": "mnist-classification",
      "lifecycle_stage": "active",
      "run_count": 12,
      "best_run": {
        "run_id": "a1b2c3d4e5f64789a0b1c2d3e4f5a6b7",
        "status": "FINISHED",
        "metrics": {"val_accuracy": 0.912, "test_accuracy": 0.905},
        "params": {"alpha": "0.0001", "penalty": "l2", "max_iter": "100"},
        "start_time": 1700000000000
      }
    }
  ],
  "total": 1
}
```

### `GET /models`
List all registered models, versions, stages, and aliases.

```bash
curl http://localhost:8000/models
```
```json
{
  "models": [
    {
      "name": "MNISTClassifier",
      "description": "MNIST digit classifier managed by MLOps service.",
      "latest_versions": [
        {
          "name": "MNISTClassifier",
          "version": "1",
          "current_stage": "Production",
          "status": "READY",
          "run_id": "a1b2c3d4e5f64789a0b1c2d3e4f5a6b7",
          "source": "runs:/a1b2c3d4e5f64789a0b1c2d3e4f5a6b7/model",
          "aliases": ["champion"]
        }
      ],
      "versions": [...]
    }
  ],
  "versions": [...],
  "total_models": 1,
  "total_versions": 1
}
```

### `POST /predict`
Classify a flattened 784-pixel MNIST image (`0-255`) using the `Production` version of `MNISTClassifier`.

```bash
python -c "import json, urllib.request; req = urllib.request.Request('http://localhost:8000/predict', data=json.dumps({'image_data': [0]*784}).encode(), headers={'Content-Type': 'application/json'}); print(urllib.request.urlopen(req).read().decode())"
```
```json
{
  "predicted_class": 5,
  "probabilities": [0.02, 0.01, 0.05, 0.08, 0.04, 0.62, 0.06, 0.03, 0.07, 0.02],
  "model_name": "MNISTClassifier",
  "model_version": "1",
  "model_stage": "Production"
}
```

---

## 11. Testing & Coverage

### Run the Full Test Suite Inside Docker

```bash
docker-compose exec api pytest
```

### Run Unit Tests with Coverage Report

```bash
# Locally
pytest -m unit --cov=api --cov-report=term-missing --cov-fail-under=80

# Inside Docker
docker-compose exec api pytest -m unit --cov=api --cov-report=term-missing --cov-fail-under=80
```

### Run Integration Tests Against Live Stack

```bash
docker-compose exec api pytest -m integration
```

---

## 12. CI/CD Pipeline

The GitHub Actions workflow in [.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push and pull request:
1. Validates environment and Python configuration.
2. Runs unit tests (`pytest -m unit`) and enforces `>= 80%` coverage on `api/`.
3. Builds Docker Compose images (`postgres`, `mlflow_server`, `api`), starts the stack, waits for container health checks, and executes `docker-compose exec -T api pytest`.

---

## 13. Troubleshooting

- **`POST /predict` returns `404 production_model_missing`**: No version of `MNISTClassifier` is currently in `Production`. Run `docker-compose exec api python -m ml_core.run_experiments` followed by `docker-compose exec api python -m ml_core.register_model --promote`.
- **MLflow Tracking Server returns `503 mlflow_unavailable`**: Ensure `postgres` and `mlflow_server` containers are healthy via `docker-compose ps` and `docker-compose logs mlflow_server`.
- **Slow initial MNIST download**: On first run, `ml_core/data/dataset.py` downloads `mnist_784` from OpenML and caches `mnist_784_cached.npz` into the persistent `mnist_data` Docker volume (`./data` locally). Subsequent runs load instantaneously from cache.
