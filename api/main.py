"""FastAPI application entrypoint for the MLOps Experiment Tracking & Model Registry Service."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.core.config import settings
from api.core.exceptions import register_exception_handlers
from api.core.logging import get_logger, setup_logging
from api.routes import experiments, health, models, prediction, training
from ml_core.model_config import check_mlflow_connection

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize logging and verify MLflow connectivity on startup."""
    connected = check_mlflow_connection(settings.MLFLOW_TRACKING_URI, timeout=5)
    if connected:
        logger.info("Connected to MLflow Tracking Server at %s", settings.MLFLOW_TRACKING_URI)
    else:
        logger.warning(
            "MLflow Tracking Server not yet reachable at %s; service will retry on demand.",
            settings.MLFLOW_TRACKING_URI,
        )
    yield
    logger.info("Shutting down %s", settings.APP_NAME)


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=(
            "REST API for triggering MLflow-tracked MNIST experiments, inspecting "
            "experiment runs, managing MLflow Model Registry versions/stages, and "
            "serving Production predictions."
        ),
        lifespan=lifespan,
    )

    register_exception_handlers(application)

    application.include_router(health.router)
    application.include_router(training.router)
    application.include_router(experiments.router)
    application.include_router(models.router)
    application.include_router(prediction.router)

    @application.get("/", tags=["Root"], summary="API Root")
    def root() -> dict[str, str]:
        return {
            "service": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "docs": "/docs",
            "health": "/health",
        }

    return application


app = create_app()
