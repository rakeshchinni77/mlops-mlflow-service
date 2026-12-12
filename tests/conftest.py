"""Shared pytest fixtures for unit and integration tests."""

import os
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.services.job_service import job_service
from api.services.prediction_service import clear_model_cache


@pytest.fixture(autouse=True)
def reset_in_memory_state():
    """Ensure job store and model cache are clean before and after each test."""
    job_service.clear()
    clear_model_cache()
    yield
    job_service.clear()
    clear_model_cache()


@pytest.fixture
def client() -> TestClient:
    """Return a FastAPI TestClient bound to the application."""
    return TestClient(app)


@pytest.fixture
def sample_mnist_image() -> list[int]:
    """Return a valid deterministic 784-pixel grayscale image in [0, 255]."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=784, dtype=np.int32).tolist()


@pytest.fixture
def synthetic_mnist_cache(tmp_path: Path) -> Path:
    """Create a fast synthetic MNIST-shaped NPZ cache file for offline unit tests."""
    rng = np.random.default_rng(42)
    X_train = rng.integers(0, 256, size=(600, 784)).astype(np.float32)
    y_train = np.tile(np.arange(10), 60).astype(np.int64)
    X_test = rng.integers(0, 256, size=(200, 784)).astype(np.float32)
    y_test = np.tile(np.arange(10), 20).astype(np.int64)

    cache_file = tmp_path / "mnist_784_cached.npz"
    np.savez_compressed(
        cache_file,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    return tmp_path


@pytest.fixture
def mock_mlflow_run() -> MagicMock:
    """Build a realistic mocked MLflow Run object."""
    run = MagicMock()
    run.info.run_id = "run-abc-123"
    run.info.experiment_id = "1"
    run.info.status = "FINISHED"
    run.info.start_time = 1700000000000
    run.data.metrics = {"val_accuracy": 0.912, "test_accuracy": 0.908, "accuracy": 0.908}
    run.data.params = {"alpha": "0.0001", "penalty": "l2", "max_iter": "100"}
    return run


def get_live_tracking_uri() -> str:
    """Resolve tracking URI for integration tests."""
    return os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
