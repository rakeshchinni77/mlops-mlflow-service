"""Unit tests for GET /models and POST /models/promote endpoints."""

from unittest.mock import MagicMock, patch

import pytest
from mlflow.exceptions import MlflowException

from ml_core.register_model import RegistrationResult


@pytest.mark.unit
@patch("api.services.registry_service.get_mlflow_client")
def test_get_models_returns_registered_models(mock_get_client, client):
    mv1 = MagicMock()
    mv1.name = "MNISTClassifier"
    mv1.version = "1"
    mv1.current_stage = "Staging"
    mv1.status = "READY"
    mv1.run_id = "run-123"
    mv1.source = "runs:/run-123/model"
    mv1.creation_timestamp = 1700000000000
    mv1.last_updated_timestamp = 1700000001000
    mv1.aliases = ["challenger"]

    rm = MagicMock()
    rm.name = "MNISTClassifier"
    rm.description = "Digit classifier"
    rm.latest_versions = [mv1]

    mock_client = MagicMock()
    mock_client.search_registered_models.return_value = [rm]
    mock_client.search_model_versions.return_value = [mv1]
    mock_get_client.return_value = mock_client

    response = client.get("/models")
    assert response.status_code == 200
    body = response.json()
    assert body["total_models"] == 1
    assert body["total_versions"] == 1
    assert body["models"][0]["name"] == "MNISTClassifier"
    assert body["versions"][0]["current_stage"] == "Staging"
    assert body["versions"][0]["aliases"] == ["challenger"]


@pytest.mark.unit
@patch("api.services.registry_service.get_mlflow_client")
def test_get_models_mlflow_failure_returns_503(mock_get_client, client):
    mock_client = MagicMock()
    mock_client.search_registered_models.side_effect = MlflowException("Timeout")
    mock_get_client.return_value = mock_client

    response = client.get("/models")
    assert response.status_code == 503
    assert response.json()["error"] == "mlflow_unavailable"


@pytest.mark.unit
@patch("api.services.registry_service.promote_model_version")
def test_promote_model_success(mock_promote, client):
    mock_promote.return_value = RegistrationResult(
        model_name="MNISTClassifier",
        version="2",
        stage="Production",
        run_id="run-best-2",
        source="runs:/run-best-2/model",
    )

    response = client.post(
        "/models/promote",
        json={"model_name": "MNISTClassifier", "version": "2"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "MNISTClassifier"
    assert body["version"] == "2"
    assert body["stage"] == "Production"


@pytest.mark.unit
@patch("api.services.registry_service.promote_model_version")
def test_promote_missing_model_returns_404(mock_promote, client):
    mock_promote.side_effect = ValueError("Model 'MNISTClassifier' version '99' does not exist")
    response = client.post("/models/promote", json={"model_name": "MNISTClassifier", "version": "99"})
    assert response.status_code == 404
    assert response.json()["error"] == "model_not_found"


@pytest.mark.unit
@patch("api.services.registry_service.promote_model_version")
def test_promote_without_staging_returns_400(mock_promote, client):
    mock_promote.side_effect = ValueError("No 'Staging' version found for model 'MNISTClassifier'")
    response = client.post("/models/promote", json={"model_name": "MNISTClassifier"})
    assert response.status_code == 400
    assert response.json()["error"] == "model_promotion_failed"
