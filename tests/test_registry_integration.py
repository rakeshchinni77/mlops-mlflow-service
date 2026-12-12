"""End-to-end integration tests for MLflow Model Registry and FastAPI endpoints."""

import os
import uuid

import pytest

from ml_core.model_config import Hyperparameters, check_mlflow_connection, get_mlflow_client
from ml_core.register_model import promote_model_version, register_best_model
from ml_core.train import train_and_log
from tests.conftest import get_live_tracking_uri


@pytest.fixture
def live_mlflow_uri() -> str:
    uri = get_live_tracking_uri()
    if not check_mlflow_connection(uri, timeout=3):
        pytest.skip(f"Live MLflow Tracking Server not reachable at {uri}")
    return uri


@pytest.mark.integration
def test_register_stage_promote_and_query_endpoints(live_mlflow_uri: str, client):
    exp_name = f"integration-registry-{uuid.uuid4().hex[:8]}"
    hp = Hyperparameters(
        alpha=0.0001,
        max_iter=30,
        penalty="l2",
        loss="log_loss",
        random_state=42,
        train_sample_size=1200,
        test_sample_size=300,
    )
    run_id, _, _ = train_and_log(
        params=hp,
        experiment_name=exp_name,
        tracking_uri=live_mlflow_uri,
        data_dir=os.getenv("DATA_DIR", "./data"),
    )

    reg = register_best_model(
        run_id=run_id,
        model_name="MNISTClassifier",
        stage="Staging",
        tracking_uri=live_mlflow_uri,
    )
    assert reg.model_name == "MNISTClassifier"
    assert reg.stage == "Staging"

    promoted = promote_model_version(
        model_name="MNISTClassifier",
        version=reg.version,
        archive_existing_production=True,
        tracking_uri=live_mlflow_uri,
    )
    assert promoted.stage == "Production"
    assert promoted.version == reg.version

    mlflow_client = get_mlflow_client(live_mlflow_uri)
    mv = mlflow_client.get_model_version("MNISTClassifier", reg.version)
    assert mv.current_stage == "Production"
    assert mv.run_id == run_id

    exp_resp = client.get("/experiments")
    assert exp_resp.status_code == 200
    exp_names = [e["name"] for e in exp_resp.json()["experiments"]]
    assert exp_name in exp_names

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    model_names = [m["name"] for m in models_resp.json()["models"]]
    assert "MNISTClassifier" in model_names
