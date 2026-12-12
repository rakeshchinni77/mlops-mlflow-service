"""Pydantic schemas for background training job status tracking."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class JobStatusResponse(BaseModel):
    """Detailed status for an asynchronous background training job."""

    job_id: str
    run_id: str
    experiment_id: str
    status: str
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    metrics: Optional[dict[str, float]] = None
