# System Architecture — MLOps Experiment Tracking and Model Registry Service

## 1. Architectural Overview

This service provides an end-to-end MLOps platform built around **MLflow** for experiment tracking and model governance, **PostgreSQL** for persistent metadata and registry storage, **Scikit-learn** for reproducible MNIST digit classification, and **FastAPI** for programmatic training, registry inspection, model promotion, and production inference.

```mermaid
flowchart LR
    Client["Client / Developer<br/>(Swagger UI · cURL · Postman)"] -->|"HTTP :8000"| API["FastAPI Service<br/>(api/main.py)"]

    subgraph DockerNetwork["Docker Compose Bridge Network (mlops_network)"]
        API -->|"REST / MLflow Client<br/>http://mlflow_server:5000"| MLflow["MLflow Tracking Server<br/>(Port 5000, Artifact Proxy)"]
        API -->|"BackgroundTasks<br/>ml_core.train"| MLCore["ML Core Pipeline<br/>(MNIST · SGDClassifier · Eval)"]
        MLCore -->|"Logs Params, Metrics,<br/>Models & Plots"| MLflow
        MLflow -->|"SQLAlchemy / psycopg2<br/>postgres:5432"| Postgres[("PostgreSQL 13<br/>(postgres_data volume)")]
        MLflow -->|"Artifact Store<br/>/mlflow/artifacts"| Artifacts[("Artifact Volume<br/>(mlflow_artifacts)")]
        MLCore -->|"Cached Dataset<br/>/app/data"| DataVol[("MNIST Data Volume<br/>(mnist_data)")]
    end
```

## 2. Component Responsibilities

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| **API Routes** | `api/routes/` | HTTP endpoints (`GET /health`, `POST /train`, `GET /jobs/{job_id}`, `GET /experiments`, `GET /models`, `POST /models/promote`, `POST /predict`). |
| **Pydantic Schemas** | `api/schemas/` | Strict request validation (e.g., 784 pixels in `[0, 255]`, positive `alpha`, `eta0 > 0` for non-optimal learning rate) and structured response serialization. |
| **API Services** | `api/services/` | Business logic for MLflow client calls, in-process background job tracking, model promotion, and Production model caching/inference. |
| **Core Infrastructure** | `api/core/` | Environment-driven `Settings` (`pydantic-settings`), YAML-configured logging, and centralized domain exception handlers (`400`, `404`, `422`, `503`, `500`). |
| **ML Core** | `ml_core/` | Standalone MNIST dataset downloader/splitter (`ml_core/data/`), `SGDClassifier` training (`train.py`), evaluation & plot generation (`evaluate.py`), 12-run hyperparameter search (`run_experiments.py`), and Model Registry transitions (`register_model.py`). |
| **MLflow Server** | `mlflow_server/` | Containerized MLflow `2.17.2` Tracking Server with PostgreSQL backend store and `--serve-artifacts` HTTP artifact proxy. |
| **PostgreSQL** | `docker-compose.yml` | Persistent relational backend for MLflow experiments, runs, parameters, metrics, tags, and registered model metadata. |

## 3. Storage Separation & Artifact Proxy Design

MLflow separates **metadata storage** from **artifact storage**:

1. **Metadata & Model Registry Store (PostgreSQL)**: Stores experiment definitions, run statuses, hyperparameters, scalar metrics, tags, registered models, versions, stages (`Staging`, `Production`, `Archived`), and aliases (`challenger`, `champion`).
2. **Binary Artifact Store (`mlflow_artifacts` volume)**: Stores serialized `sklearn` models, `MLmodel` signatures, confusion matrix PNGs, and classification reports.

The MLflow container runs with `--serve-artifacts --artifacts-destination /mlflow/artifacts`. Using the HTTP artifact proxy allows the `api` container and local developer scripts to upload and download artifacts directly over `http://mlflow_server:5000` (or `http://localhost:5000`) without requiring shared host filesystem mounts.

## 4. Model Lifecycle & Governance Flow

1. **Experimentation**: `ml_core/run_experiments.py` executes 12 distinct `SGDClassifier` configurations against the genuine 70,000-image `mnist_784` dataset (60,000 train pool / 10,000 test pool, zero test leakage).
2. **Best-Run Selection**: Only `FINISHED` runs are ranked programmatically by `val_accuracy`.
3. **Staging Registration**: The winning run's `runs:/<best_run_id>/model` artifact is registered under `MNISTClassifier` and transitioned to `Staging` (with alias `challenger`).
4. **Production Promotion**: Operators or CI promote a validated `Staging` version to `Production` via `POST /models/promote` or `python -m ml_core.register_model --promote`, safely archiving any previous `Production` version.
5. **Production Inference**: `POST /predict` strictly loads `models:/MNISTClassifier/Production`, caches the loaded `pyfunc` model keyed by `(model_name, version)`, normalizes incoming 784-element pixel vectors to `[0.0, 1.0]`, and returns the predicted digit plus 10 class probabilities.

## 5. Design Trade-offs & Persistence Notes

- **Scikit-learn `SGDClassifier(loss="log_loss")`**: Chosen over heavy deep learning frameworks to support rapid 10+ hyperparameter tuning runs inside lightweight CPU containers while still delivering genuine probabilistic outputs (`predict_proba`).
- **MLflow `2.17.2` Stages + Aliases**: Pinned to MLflow `2.17.2` to guarantee full compatibility with `Staging` and `Production` stage transitions alongside modern aliases (`challenger`, `champion`).
- **Background Job Tracking (`JobService`)**: `POST /train` creates the MLflow run synchronously (persisted immediately in PostgreSQL) and executes `train_and_log` via FastAPI `BackgroundTasks`. In-memory `JobService` tracks live job status for `GET /jobs/{job_id}`; if the API container restarts, in-memory job records reset while the MLflow run itself remains persisted in PostgreSQL.
