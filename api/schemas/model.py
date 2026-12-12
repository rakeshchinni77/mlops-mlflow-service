"""Pydantic schemas for MLflow Model Registry inspection and promotion."""

from typing import Optional

from pydantic import BaseModel, Field


class ModelVersionInfo(BaseModel):
    """Metadata for a single registered model version."""

    name: str
    version: str
    current_stage: str
    status: str
    run_id: Optional[str] = None
    source: Optional[str] = None
    creation_timestamp: Optional[int] = None
    last_updated_timestamp: Optional[int] = None
    aliases: list[str] = Field(default_factory=list)


class RegisteredModelSummary(BaseModel):
    """Summary of a registered model and its latest/all versions."""

    name: str
    description: Optional[str] = None
    latest_versions: list[ModelVersionInfo] = Field(default_factory=list)
    versions: list[ModelVersionInfo] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    """Response wrapper for GET /models."""

    models: list[RegisteredModelSummary]
    versions: list[ModelVersionInfo]
    total_models: int
    total_versions: int


class PromoteModelRequest(BaseModel):
    """Request payload for promoting a registered model version to Production."""

    model_name: str = Field(default="MNISTClassifier", min_length=1)
    version: Optional[str] = Field(
        default=None,
        description="Specific version to promote; defaults to latest Staging version.",
    )
    archive_existing_production: bool = Field(
        default=True,
        description="Archive any existing Production versions when promoting.",
    )


class PromoteModelResponse(BaseModel):
    """Response returned after promoting a model version to Production."""

    message: str
    model_name: str
    version: str
    stage: str
    run_id: str
