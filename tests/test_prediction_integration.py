"""End-to-end integration tests for Production inference and async training API."""

import os
import uuid

import pytest

from ml_core.data.dataset import load_mnist_splits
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


def _ensure_production_model(live_mlflow_uri: str) -> None:
    mlflow_client = get_mlflow_client(live_mlflow_uri)
    versions = mlflow_client.search_model_versions("name='MNISTClassifier'")
    prod = [v for v in versions if v.current_stage == "Production"]
    if prod:
        return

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
        experiment_name=f"integration-prod-setup-{uuid.uuid4().hex[:8]}",
        tracking_uri=live_mlflow_uri,
        data_dir=os.getenv("DATA_DIR", "./data"),
    )
    reg = register_best_model(
        run_id=run_id,
        model_name="MNISTClassifier",
        stage="Staging",
        tracking_uri=live_mlflow_uri,
    )
    promote_model_version(
        model_name="MNISTClassifier",
        version=reg.version,
        archive_existing_production=True,
        tracking_uri=live_mlflow_uri,
    )


@pytest.mark.integration
def test_predict_endpoint_with_real_production_model(live_mlflow_uri: str, client):
    _ensure_production_model(live_mlflow_uri)

    splits = load_mnist_splits(
        data_dir=os.getenv("DATA_DIR", "./data"),
        train_sample_size=500,
        test_sample_size=100,
        random_state=42,
    )
    sample_pixels = splits.X_test[0].tolist()

    response = client.post("/predict", json={"image_data": sample_pixels})
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["predicted_class"] <= 9
    assert len(body["probabilities"]) == 10
    assert pytest.approx(sum(body["probabilities"]), abs=1e-3) == 1.0
    assert body["model_name"] == "MNISTClassifier"
    assert body["model_stage"] == "Production"


@pytest.mark.integration
def test_predict_invalid_payload_returns_422(live_mlflow_uri: str, client):
    response = client.post("/predict", json={"image_data": [0, 1, 2]})
    assert response.status_code == 422


@pytest.mark.integration
def test_post_train_and_job_status_end_to_end(live_mlflow_uri: str, client):
    payload = {
        "alpha": 0.0005,
        "max_iter": 25,
        "penalty": "l2",
        "loss": "log_loss",
        "random_state": 42,
        "train_sample_size": 800,
        "test_sample_size": 200,
        "experiment_name": f"integration-api-train-{uuid.uuid4().hex[:8]}",
    }
    response = client.post("/train", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["run_id"]
    assert body["experiment_id"]
    assert body["job_id"]

    job_resp = client.get(f"/jobs/{body['job_id']}")
    assert job_resp.status_code == 200
    job_body = job_resp.json()
    assert job_body["status"] == "COMPLETED"
    assert job_body["metrics"]["val_accuracy"] > 0.4
