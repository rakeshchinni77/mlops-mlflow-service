"""Pydantic schemas for MLflow experiment tracking queries."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class BestRunInfo(BaseModel):
    """Summary of the best-performing run within an experiment."""

    run_id: str
    status: str
    metrics: dict[str, float] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)
    start_time: Optional[int] = None


class ExperimentSummary(BaseModel):
    """Summary of an MLflow experiment and its top run."""

    experiment_id: str
    name: str
    lifecycle_stage: str
    run_count: int
    best_run: Optional[BestRunInfo] = None


class ExperimentsResponse(BaseModel):
    """Response wrapper for GET /experiments."""

    experiments: list[ExperimentSummary]
    total: int
