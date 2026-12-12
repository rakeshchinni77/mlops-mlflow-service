"""Training initiation and background job status API routes."""

from fastapi import APIRouter, BackgroundTasks, status

from api.schemas.job import JobStatusResponse
from api.schemas.training import TrainRequest, TrainResponse
from api.services.job_service import job_service
from api.services.training_service import initiate_training

router = APIRouter(tags=["Training"])


@router.post(
    "/train",
    response_model=TrainResponse,
    status_code=status.HTTP_200_OK,
    summary="Trigger asynchronous MNIST training run",
)
def start_training(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
) -> TrainResponse:
    """Create an MLflow run and launch MNIST training in the background."""
    return initiate_training(request=request, background_tasks=background_tasks)


@router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get background training job status",
)
def get_training_job_status(job_id: str) -> JobStatusResponse:
    """Return execution status, timestamps, and metrics for a background training job."""
    return job_service.get_job(job_id)
