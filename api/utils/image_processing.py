"""Image validation and preprocessing helpers for inference requests."""

import numpy as np

from api.core.exceptions import InvalidImageInputError
from ml_core.data.preprocessing import IMAGE_FLAT_SIZE, normalize_images


def prepare_inference_input(image_data: list[float] | list[int]) -> np.ndarray:
    """Validate a 784-element MNIST pixel vector and normalize it for inference."""
    if not isinstance(image_data, list):
        raise InvalidImageInputError("image_data must be a JSON array of 784 numbers")

    if len(image_data) != IMAGE_FLAT_SIZE:
        raise InvalidImageInputError(
            f"image_data must contain exactly {IMAGE_FLAT_SIZE} pixel values, got {len(image_data)}"
        )

    try:
        normalized = normalize_images(np.asarray(image_data, dtype=np.float32))
    except ValueError as exc:
        raise InvalidImageInputError(str(exc)) from exc

    return normalized
