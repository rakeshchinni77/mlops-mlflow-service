"""Deterministic MNIST image validation and normalization utilities."""

import numpy as np

from ml_core.data.dataset import MNISTDatasetSplits

PIXEL_MIN = 0.0
PIXEL_MAX = 255.0
IMAGE_FLAT_SIZE = 784


def validate_pixel_array(
    pixels: list[float] | list[int] | np.ndarray,
    expected_length: int = IMAGE_FLAT_SIZE,
) -> np.ndarray:
    """Validate a single flattened MNIST image or batch of images in [0, 255]."""
    arr = np.asarray(pixels, dtype=np.float32)
    if arr.ndim == 1:
        if arr.shape[0] != expected_length:
            raise ValueError(
                f"Expected flattened image of length {expected_length}, got {arr.shape[0]}"
            )
    elif arr.ndim == 2:
        if arr.shape[1] != expected_length:
            raise ValueError(
                f"Expected images with {expected_length} features, got {arr.shape[1]}"
            )
    else:
        raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Image pixel values must be finite (no NaN or Inf)")

    if float(np.min(arr)) < PIXEL_MIN or float(np.max(arr)) > PIXEL_MAX:
        raise ValueError(
            f"Pixel values must be within [{PIXEL_MIN}, {PIXEL_MAX}], "
            f"got [{float(np.min(arr))}, {float(np.max(arr))}]"
        )
    return arr


def normalize_images(images: np.ndarray) -> np.ndarray:
    """Scale pixel intensities deterministically from [0, 255] to [0.0, 1.0]."""
    validated = validate_pixel_array(images)
    normalized = (validated / PIXEL_MAX).astype(np.float32)
    if normalized.ndim == 1:
        return normalized.reshape(1, IMAGE_FLAT_SIZE)
    return normalized


def preprocess_splits(splits: MNISTDatasetSplits) -> MNISTDatasetSplits:
    """Apply identical stateless normalization to train, validation, and test splits."""
    return MNISTDatasetSplits(
        X_train=normalize_images(splits.X_train),
        X_val=normalize_images(splits.X_val),
        X_test=normalize_images(splits.X_test),
        y_train=np.asarray(splits.y_train, dtype=np.int64),
        y_val=np.asarray(splits.y_val, dtype=np.int64),
        y_test=np.asarray(splits.y_test, dtype=np.int64),
        metadata=splits.metadata,
    )
