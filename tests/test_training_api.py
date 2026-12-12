"""Unit tests for POST /train, GET /jobs/{job_id}, GET /health, and GET /."""

from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import MlflowException

from api.services.job_service import job_service


@pytest.mark.unit
def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert "service" in body
    assert body["docs"] == "/docs"
    assert body["health"] == "/health"


@pytest.mark.unit
@patch("api.routes.health.check_mlflow_connection", return_value=True)
def test_health_endpoint_healthy(mock_check, client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["mlflow_connected"] is True
    mock_check.assert_called_once()


@pytest.mark.unit
@patch("api.routes.health.check_mlflow_connection", return_value=False)
def test_health_endpoint_degraded(mock_check, client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["mlflow_connected"] is False


@pytest.mark.unit
@patch("api.services.training_service.train_and_log")
@patch("api.services.training_service.get_mlflow_client")
@patch("api.services.training_service.configure_mlflow")
def test_post_train_initiates_background_job(
    mock_configure, mock_get_client, mock_train, client
):
    mock_configure.return_value = ("http://localhost:5000", "42")
    created_run = MagicMock()
    created_run.info.run_id = "mlflow-run-001"
    mock_client = MagicMock()
    mock_client.create_run.return_value = created_run
    mock_get_client.return_value = mock_client
    mock_train.return_value = ("mlflow-run-001", "42", {"val_accuracy": 0.91})

    payload = {
        "alpha": 0.0001,
        "max_iter": 50,
        "penalty": "l2",
        "loss": "log_loss",
        "random_state": 42,
        "train_sample_size": 500,
        "test_sample_size": 100,
    }
    response = client.post("/train", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Training initiated"
    assert body["run_id"] == "mlflow-run-001"
    assert body["experiment_id"] == "42"
    assert body["job_id"]

    # FastAPI TestClient executes BackgroundTasks synchronously before returning
    job_resp = client.get(f"/jobs/{body['job_id']}")
    assert job_resp.status_code == 200
    job_body = job_resp.json()
    assert job_body["status"] == "COMPLETED"
    assert job_body["metrics"]["val_accuracy"] == 0.91


@pytest.mark.unit
def test_post_train_validation_errors(client):
    invalid_payload = {
        "alpha": -0.5,
        "max_iter": 0,
        "penalty": "invalid_penalty",
    }
    response = client.post("/train", json=invalid_payload)
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


@pytest.mark.unit
def test_post_train_adaptive_requires_positive_eta0(client):
    response = client.post(
        "/train",
        json={"learning_rate": "adaptive", "eta0": 0.0},
    )
    assert response.status_code == 422


@pytest.mark.unit
@patch("api.services.training_service.configure_mlflow")
def test_post_train_mlflow_unavailable_returns_503(mock_configure, client):
    mock_configure.side_effect = MlflowException("Connection refused")
    response = client.post("/train", json={"alpha": 0.0001, "max_iter": 50})
    assert response.status_code == 503
    assert response.json()["error"] == "mlflow_unavailable"


@pytest.mark.unit
@patch("api.services.training_service.train_and_log")
@patch("api.services.training_service.get_mlflow_client")
@patch("api.services.training_service.configure_mlflow")
def test_post_train_background_failure_records_failed_job(
    mock_configure, mock_get_client, mock_train, client
):
    mock_configure.return_value = ("http://localhost:5000", "7")
    created_run = MagicMock()
    created_run.info.run_id = "run-fail-99"
    mock_client = MagicMock()
    mock_client.create_run.return_value = created_run
    mock_get_client.return_value = mock_client
    mock_train.side_effect = RuntimeError("Disk full")

    response = client.post("/train", json={"alpha": 0.001, "max_iter": 20})
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    job_resp = client.get(f"/jobs/{job_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "FAILED"
    assert "Disk full" in job_resp.json()["error"]
    mock_client.set_terminated.assert_called_once_with("run-fail-99", status="FAILED")


@pytest.mark.unit
def test_get_unknown_job_returns_404(client):
    response = client.get("/jobs/nonexistent-job-id")
    assert response.status_code == 404
    assert response.json()["error"] == "job_not_found"


@pytest.mark.unit
def test_job_service_lifecycle():
    record = job_service.create_job(run_id="r1", experiment_id="e1")
    assert record.status == "RUNNING"
    job_service.mark_running(record.job_id)
    job_service.mark_completed(record.job_id, {"val_accuracy": 0.95})
    fetched = job_service.get_job(record.job_id)
    assert fetched.status == "COMPLETED"
    assert fetched.metrics == {"val_accuracy": 0.95}
