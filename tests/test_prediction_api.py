"""Unit tests for POST /predict endpoint."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from mlflow.exceptions import MlflowException


@pytest.mark.unit
@patch("mlflow.pyfunc.load_model")
@patch("api.services.prediction_service.get_mlflow_client")
def test_predict_success_with_probabilities(
    mock_get_client, mock_load_model, client, sample_mnist_image
):
    mv = MagicMock()
    mv.version = "3"
    mv.current_stage = "Production"
    mock_client = MagicMock()
    mock_client.search_model_versions.return_value = [mv]
    mock_get_client.return_value = mock_client

    probs = np.array([[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.02, 0.72, 0.03, 0.02]])
    mock_model = MagicMock()
    mock_model.predict.return_value = probs
    mock_load_model.return_value = mock_model

    response = client.post("/predict", json={"image_data": sample_mnist_image})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == 7
    assert len(body["probabilities"]) == 10
    assert pytest.approx(sum(body["probabilities"]), abs=1e-4) == 1.0
    assert body["model_name"] == "MNISTClassifier"
    assert body["model_version"] == "3"
    assert body["model_stage"] == "Production"


@pytest.mark.unit
@patch("mlflow.pyfunc.load_model")
@patch("api.services.prediction_service.get_mlflow_client")
def test_predict_success_with_class_label_output(
    mock_get_client, mock_load_model, client, sample_mnist_image
):
    mv = MagicMock()
    mv.version = "1"
    mv.current_stage = "Production"
    mock_client = MagicMock()
    mock_client.search_model_versions.return_value = [mv]
    mock_get_client.return_value = mock_client

    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([4])
    mock_load_model.return_value = mock_model

    response = client.post("/predict", json={"image_data": sample_mnist_image})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == 4
    assert body["probabilities"][4] == 1.0


@pytest.mark.unit
@patch("api.services.prediction_service.get_mlflow_client")
def test_predict_missing_production_model_returns_404(
    mock_get_client, client, sample_mnist_image
):
    mv = MagicMock()
    mv.version = "1"
    mv.current_stage = "Staging"
    mock_client = MagicMock()
    mock_client.search_model_versions.return_value = [mv]
    mock_get_client.return_value = mock_client

    response = client.post("/predict", json={"image_data": sample_mnist_image})
    assert response.status_code == 404
    assert response.json()["error"] == "production_model_missing"


@pytest.mark.unit
def test_predict_invalid_image_length_returns_422(client):
    response = client.post("/predict", json={"image_data": [0, 128, 255]})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


@pytest.mark.unit
def test_predict_pixel_out_of_range_returns_422(client, sample_mnist_image):
    bad_image = list(sample_mnist_image)
    bad_image[10] = 300
    response = client.post("/predict", json={"image_data": bad_image})
    assert response.status_code == 422


@pytest.mark.unit
@patch("api.services.prediction_service.get_mlflow_client")
def test_predict_mlflow_error_returns_503(
    mock_get_client, client, sample_mnist_image
):
    mock_client = MagicMock()
    mock_client.search_model_versions.side_effect = MlflowException("Server down")
    mock_get_client.return_value = mock_client

    response = client.post("/predict", json={"image_data": sample_mnist_image})
    assert response.status_code == 503
    assert response.json()["error"] == "mlflow_unavailable"
