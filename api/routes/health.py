"""Health check endpoint reporting API and MLflow dependency readiness."""

from datetime import datetime, timezone

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.core.config import settings
from ml_core.model_config import check_mlflow_connection

router = APIRouter(tags=["Health"])


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    service: str
    version: str
    environment: str
    mlflow_connected: bool
    mlflow_tracking_uri: str
    timestamp: datetime


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check service and MLflow health",
)
def health_check() -> JSONResponse:
    """Return overall API health and MLflow Tracking Server connectivity."""
    mlflow_ok = check_mlflow_connection(
        tracking_uri=settings.MLFLOW_TRACKING_URI,
        timeout=3,
    )
    overall_status = "healthy" if mlflow_ok else "degraded"
    payload = HealthResponse(
        status=overall_status,
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        mlflow_connected=mlflow_ok,
        mlflow_tracking_uri=settings.MLFLOW_TRACKING_URI,
        timestamp=datetime.now(timezone.utc),
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content=payload.model_dump(mode="json"),
    )
