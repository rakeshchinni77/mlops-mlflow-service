"""Reusable validation helpers for API inputs and MLflow identifiers."""

from api.core.exceptions import MLOpsBaseError

VALID_STAGES = {"None", "Staging", "Production", "Archived"}


def validate_stage(stage: str) -> str:
    """Validate that a model registry stage name is supported by MLflow."""
    cleaned = stage.strip()
    if cleaned not in VALID_STAGES:
        raise MLOpsBaseError(
            f"Unsupported model stage '{stage}'. Valid stages: {sorted(VALID_STAGES)}"
        )
    return cleaned


def validate_non_empty_identifier(value: str, field_name: str) -> str:
    """Validate that a string identifier is non-empty after stripping whitespace."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    return cleaned
