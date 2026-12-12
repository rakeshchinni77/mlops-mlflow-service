"""In-process background job tracking service for asynchronous training runs.

Note: Job metadata is stored in process memory for fast status polling via
GET /jobs/{job_id}. If the API container restarts, active in-memory job records
are cleared, while the underlying MLflow runs remain persisted in PostgreSQL.
"""

import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from api.core.exceptions import JobNotFoundError
from api.schemas.job import JobStatusResponse


@dataclass
class JobRecord:
    """Internal representation of a background training job."""

    job_id: str
    run_id: str
    experiment_id: str
    status: str = "PENDING"
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    metrics: Optional[dict[str, float]] = None

    def to_schema(self) -> JobStatusResponse:
        """Convert to Pydantic response schema."""
        return JobStatusResponse(
            job_id=self.job_id,
            run_id=self.run_id,
            experiment_id=self.experiment_id,
            status=self.status,
            started_at=self.started_at,
            completed_at=self.completed_at,
            error=self.error,
            metrics=self.metrics,
        )


class JobService:
    """Thread-safe manager for background training job state."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create_job(self, run_id: str, experiment_id: str) -> JobRecord:
        """Create and register a new training job in RUNNING state."""
        job_id = str(uuid.uuid4())
        record = JobRecord(
            job_id=job_id,
            run_id=run_id,
            experiment_id=experiment_id,
            status="RUNNING",
            started_at=datetime.now(timezone.utc),
        )
        with self._lock:
            self._jobs[job_id] = record
        return record

    def mark_running(self, job_id: str) -> None:
        """Mark an existing job as RUNNING."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                record.status = "RUNNING"
                if record.started_at is None:
                    record.started_at = datetime.now(timezone.utc)

    def mark_completed(self, job_id: str, metrics: dict[str, float]) -> None:
        """Mark a job as COMPLETED and attach logged evaluation metrics."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                record.status = "COMPLETED"
                record.completed_at = datetime.now(timezone.utc)
                record.metrics = metrics
                record.error = None

    def mark_failed(self, job_id: str, error: str) -> None:
        """Mark a job as FAILED and record error details."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is not None:
                record.status = "FAILED"
                record.completed_at = datetime.now(timezone.utc)
                record.error = error

    def get_job(self, job_id: str) -> JobStatusResponse:
        """Retrieve a job status record or raise JobNotFoundError."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise JobNotFoundError(f"Training job '{job_id}' was not found")
            return record.to_schema()

    def clear(self) -> None:
        """Clear all stored jobs (primarily for test isolation)."""
        with self._lock:
            self._jobs.clear()


job_service = JobService()
