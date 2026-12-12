"""Service layer for Production model inference via MLflow Model Registry."""

import threading
from typing import Any

import mlflow
import mlflow.pyfunc
import numpy as np
from mlflow.exceptions import MlflowException

from api.core.config import settings
from api.core.exceptions import (
    MLflowConnectionError,
    ProductionModelMissingError,
)
from api.core.logging import get_logger
from api.schemas.prediction import PredictionRequest, PredictionResponse
from api.utils.image_processing import prepare_inference_input
from ml_core.model_config import get_mlflow_client

logger = get_logger(__name__)

_model_cache_lock = threading.Lock()
_cached_model: dict[str, Any] = {
    "model_name": None,
    "version": None,
    "model": None,
}


def clear_model_cache() -> None:
    """Clear the cached Production model (primarily for tests)."""
    with _model_cache_lock:
        _cached_model["model_name"] = None
        _cached_model["version"] = None
        _cached_model["model"] = None


def _get_production_model_version(model_name: str) -> str:
    """Look up the active Production model version in MLflow Model Registry."""
    try:
        client = get_mlflow_client(settings.MLFLOW_TRACKING_URI)
        versions = client.search_model_versions(f"name='{model_name}'")
    except MlflowException as exc:
        raise MLflowConnectionError(
            "Failed to query MLflow Model Registry for Production model",
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise MLflowConnectionError(
            "Unable to reach MLflow tracking server", detail=str(exc)
        ) from exc

    prod_versions = [mv for mv in versions if mv.current_stage == "Production"]
    if not prod_versions:
        raise ProductionModelMissingError(
            f"No Production model version found for '{model_name}'. "
            "Promote a Staging model version to Production before running inference."
        )

    latest_prod = max(
        prod_versions,
        key=lambda mv: int(mv.version) if str(mv.version).isdigit() else 0,
    )
    return str(latest_prod.version)


def _load_production_model(model_name: str, version: str) -> Any:
    """Load and cache the Production model from MLflow Model Registry."""
    with _model_cache_lock:
        if (
            _cached_model["model"] is not None
            and _cached_model["model_name"] == model_name
            and _cached_model["version"] == version
        ):
            return _cached_model["model"]

    mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
    model_uri = f"models:/{model_name}/Production"
    try:
        loaded = mlflow.pyfunc.load_model(model_uri)
    except MlflowException as exc:
        raise MLflowConnectionError(
            f"Failed to load model '{model_uri}' from MLflow", detail=str(exc)
        ) from exc

    with _model_cache_lock:
        _cached_model["model_name"] = model_name
        _cached_model["version"] = version
        _cached_model["model"] = loaded
    return loaded


def predict_digit(request: PredictionRequest) -> PredictionResponse:
    """Run digit classification using the Production staged MNISTClassifier model."""
    features = prepare_inference_input(request.image_data)
    model_name = settings.MLFLOW_REGISTERED_MODEL_NAME
    prod_version = _get_production_model_version(model_name)
    model = _load_production_model(model_name, prod_version)

    raw_output = np.asarray(model.predict(features))

    if raw_output.ndim == 2 and raw_output.shape[1] == 10:
        probs_vec = raw_output[0].astype(float)
        prob_sum = float(np.sum(probs_vec))
        if prob_sum > 0:
            probs_vec = probs_vec / prob_sum
        predicted_class = int(np.argmax(probs_vec))
        probabilities = [round(float(p), 6) for p in probs_vec]
    elif raw_output.ndim == 1 and raw_output.shape[0] == 10 and np.all((raw_output >= 0) & (raw_output <= 1)):
        probs_vec = raw_output.astype(float)
        predicted_class = int(np.argmax(probs_vec))
        probabilities = [round(float(p), 6) for p in probs_vec]
    else:
        predicted_class = int(np.ravel(raw_output)[0])
        probabilities = [1.0 if idx == predicted_class else 0.0 for idx in range(10)]

    return PredictionResponse(
        predicted_class=predicted_class,
        probabilities=probabilities,
        model_name=model_name,
        model_version=prod_version,
        model_stage="Production",
    )
