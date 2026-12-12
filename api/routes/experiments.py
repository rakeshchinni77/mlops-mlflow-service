"""Experiment tracking query routes."""

from fastapi import APIRouter, Query, status

from api.schemas.experiment import ExperimentsResponse
from api.services.experiment_service import list_experiments

router = APIRouter(tags=["Experiments"])


@router.get(
    "/experiments",
    response_model=ExperimentsResponse,
    status_code=status.HTTP_200_OK,
    summary="List MLflow experiments and best runs",
)
def get_experiments(
    metric: str = Query(
        default="val_accuracy",
        description="Metric name used to rank and select each experiment's best run.",
    ),
) -> ExperimentsResponse:
    """Query MLflow Tracking Server for all active experiments and best runs."""
    return list_experiments(primary_metric=metric)
