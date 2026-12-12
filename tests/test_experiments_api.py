"""Unit tests for GET /experiments endpoint."""

from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import MlflowException


@pytest.mark.unit
@patch("api.services.experiment_service.get_mlflow_client")
def test_get_experiments_selects_best_run(mock_get_client, client):
    exp = MagicMock()
    exp.experiment_id = "1"
    exp.name = "mnist-classification"
    exp.lifecycle_stage = "active"

    run_low = MagicMock()
    run_low.info.run_id = "run-low"
    run_low.info.status = "FINISHED"
    run_low.info.start_time = 100
    run_low.data.metrics = {"val_accuracy": 0.85, "accuracy": 0.84}
    run_low.data.params = {"alpha": "0.01"}

    run_best = MagicMock()
    run_best.info.run_id = "run-best"
    run_best.info.status = "FINISHED"
    run_best.info.start_time = 200
    run_best.data.metrics = {"val_accuracy": 0.93, "accuracy": 0.92}
    run_best.data.params = {"alpha": "0.0001"}

    run_failed = MagicMock()
    run_failed.info.run_id = "run-failed"
    run_failed.info.status = "FAILED"
    run_failed.info.start_time = 300
    run_failed.data.metrics = {"val_accuracy": 0.99}
    run_failed.data.params = {}

    mock_client = MagicMock()
    mock_client.search_experiments.return_value = [exp]
    mock_client.search_runs.return_value = [run_low, run_best, run_failed]
    mock_get_client.return_value = mock_client

    response = client.get("/experiments")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 1
    summary = body["experiments"][0]
    assert summary["experiment_id"] == "1"
    assert summary["name"] == "mnist-classification"
    assert summary["run_count"] == 3
    assert summary["best_run"]["run_id"] == "run-best"
    assert summary["best_run"]["metrics"]["val_accuracy"] == 0.93


@pytest.mark.unit
@patch("api.services.experiment_service.get_mlflow_client")
def test_get_experiments_with_no_runs(mock_get_client, client):
    exp = MagicMock()
    exp.experiment_id = "2"
    exp.name = "empty-exp"
    exp.lifecycle_stage = "active"

    mock_client = MagicMock()
    mock_client.search_experiments.return_value = [exp]
    mock_client.search_runs.return_value = []
    mock_get_client.return_value = mock_client

    response = client.get("/experiments")
    assert response.status_code == 200
    body = response.json()
    assert body["experiments"][0]["run_count"] == 0
    assert body["experiments"][0]["best_run"] is None


@pytest.mark.unit
@patch("api.services.experiment_service.get_mlflow_client")
def test_get_experiments_mlflow_error_returns_503(mock_get_client, client):
    mock_client = MagicMock()
    mock_client.search_experiments.side_effect = MlflowException("MLflow down")
    mock_get_client.return_value = mock_client

    response = client.get("/experiments")
    assert response.status_code == 503
    assert response.json()["error"] == "mlflow_unavailable"
