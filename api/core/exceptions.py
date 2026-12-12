"""Custom domain exceptions and FastAPI HTTP exception handlers."""

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.core.logging import get_logger

logger = get_logger(__name__)


class MLOpsBaseError(Exception):
    """Base exception for all MLOps service domain errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code: str = "internal_error"

    def __init__(self, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or message


class MLflowConnectionError(MLOpsBaseError):
    """Raised when the MLflow Tracking Server is unreachable or returns an error."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "mlflow_unavailable"


class ExperimentNotFoundError(MLOpsBaseError):
    """Raised when a requested MLflow experiment cannot be found."""

    status_code = status.HTTP_404_NOT_FOUND
    error_code = "experiment_not_found"


class ModelNotFoundError(MLOpsBaseError):
    """Raised when a registered model or model version does not exist."""

    status_code = status.HTTP_404_NOT_FOUND
    error_code = "model_not_found"


class ProductionModelMissingError(MLOpsBaseError):
    """Raised when no model version is currently assigned to the Production stage."""

    status_code = status.HTTP_404_NOT_FOUND
    error_code = "production_model_missing"


class ModelPromotionError(MLOpsBaseError):
    """Raised when promoting a model version to another stage fails."""

    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "model_promotion_failed"


class InvalidImageInputError(MLOpsBaseError):
    """Raised when image input fails shape or pixel value validation."""

    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    error_code = "invalid_image_input"


class TrainingJobError(MLOpsBaseError):
    """Raised when initiating or executing a training job fails."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code = "training_job_error"


class JobNotFoundError(MLOpsBaseError):
    """Raised when a requested background job ID does not exist."""

    status_code = status.HTTP_404_NOT_FOUND
    error_code = "job_not_found"


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized exception handlers on the FastAPI application."""

    @app.exception_handler(MLOpsBaseError)
    async def mlops_error_handler(request: Request, exc: MLOpsBaseError) -> JSONResponse:
        logger.error(
            "Domain error on %s %s: [%s] %s",
            request.method,
            request.url.path,
            exc.error_code,
            exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.error_code,
                "message": exc.message,
                "detail": exc.detail,
                "status_code": exc.status_code,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning(
            "Request validation error on %s %s: %s",
            request.method,
            request.url.path,
            exc.errors(),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "validation_error",
                "message": "Request validation failed",
                "detail": jsonable_encoder(exc.errors()),
                "status_code": status.HTTP_422_UNPROCESSABLE_ENTITY,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server error on %s %s: %s",
            request.method,
            request.url.path,
            exc,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "message": "An unexpected internal server error occurred",
                "detail": str(exc),
                "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
            },
        )
