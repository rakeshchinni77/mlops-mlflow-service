"""Pydantic schemas for MNIST digit inference requests and responses."""

import math

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    """Flattened 28x28 MNIST image payload containing 784 pixel intensities (0-255)."""

    image_data: list[float] = Field(
        ...,
        min_length=784,
        max_length=784,
        description="Flattened 784-element array of pixel values in [0, 255].",
    )

    @field_validator("image_data")
    @classmethod
    def validate_pixel_values(cls, values: list[float]) -> list[float]:
        """Ensure all pixel intensities are finite numbers in [0, 255]."""
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                raise ValueError(f"Pixel at index {idx} must be finite, got {val}")
            if val < 0.0 or val > 255.0:
                raise ValueError(
                    f"Pixel at index {idx} must be between 0 and 255, got {val}"
                )
        return values


class PredictionResponse(BaseModel):
    """Predicted digit label, class probabilities, and Production model metadata."""

    predicted_class: int
    probabilities: list[float]
    model_name: str
    model_version: str
    model_stage: str
