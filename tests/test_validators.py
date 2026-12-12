"""Unit tests for input validators, image processing, and settings validation."""

import numpy as np
import pytest

from api.core.config import Settings
from api.core.exceptions import InvalidImageInputError, MLOpsBaseError
from api.utils.image_processing import prepare_inference_input
from api.utils.validators import validate_non_empty_identifier, validate_stage
from ml_core.data.preprocessing import normalize_images, validate_pixel_array


@pytest.mark.unit
def test_validate_stage_valid_and_invalid():
    assert validate_stage("Staging") == "Staging"
    assert validate_stage(" Production ") == "Production"
    with pytest.raises(MLOpsBaseError):
        validate_stage("QA")


@pytest.mark.unit
def test_validate_non_empty_identifier():
    assert validate_non_empty_identifier(" run-1 ", "run_id") == "run-1"
    with pytest.raises(ValueError):
        validate_non_empty_identifier("   ", "run_id")


@pytest.mark.unit
def test_prepare_inference_input_valid():
    pixels = [0] * 392 + [255] * 392
    arr = prepare_inference_input(pixels)
    assert arr.shape == (1, 784)
    assert arr.dtype == np.float32
    assert float(arr.min()) == 0.0
    assert float(arr.max()) == 1.0


@pytest.mark.unit
def test_prepare_inference_input_invalid_cases():
    with pytest.raises(InvalidImageInputError):
        prepare_inference_input("not-a-list")  # type: ignore[arg-type]

    with pytest.raises(InvalidImageInputError):
        prepare_inference_input([0, 255])

    bad = [0] * 784
    bad[0] = -1
    with pytest.raises(InvalidImageInputError):
        prepare_inference_input(bad)


@pytest.mark.unit
def test_validate_pixel_array_and_normalize_images():
    batch = np.array([[0, 255] * 392, [128] * 784], dtype=np.float32)
    norm = normalize_images(batch)
    assert norm.shape == (2, 784)
    assert float(norm.max()) <= 1.0

    with pytest.raises(ValueError):
        validate_pixel_array(np.zeros((1, 28, 28)))

    with pytest.raises(ValueError):
        validate_pixel_array(np.array([np.nan] * 784))


@pytest.mark.unit
def test_settings_validation():
    cfg = Settings(
        MLFLOW_TRACKING_URI="http://localhost:5000",
        LOG_LEVEL="debug",
        MLFLOW_BACKEND_STORE_URI=None,
    )
    assert cfg.LOG_LEVEL == "DEBUG"
    assert cfg.database_url.startswith("postgresql://")

    with pytest.raises(ValueError):
        Settings(MLFLOW_TRACKING_URI="   ")

    with pytest.raises(ValueError):
        Settings(LOG_LEVEL="INVALID")
