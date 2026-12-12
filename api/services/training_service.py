"""Service layer for initiating and executing asynchronous MLflow training runs."""

from fastapi import BackgroundTasks
from mlflow.exceptions import MlflowException

from api.core.config import settings
from api.core.exceptions import MLflowConnectionError, TrainingJobError
from api.core.logging import get_logger
from api.schemas.training import TrainRequest, TrainResponse
from api.services.job_service import job_service
from ml_core.model_config import Hyperparameters, configure_mlflow, get_mlflow_client
from ml_core.train import train_and_log

logger = get_logger(__name__)


def _run_training_background(
    job_id: str,
    run_id: str,
    experiment_name: str,
    params: Hyperparameters,
) -> None:
    """Execute MNIST model training inside FastAPI BackgroundTasks."""
    job_service.mark_running(job_id)
    try:
        _, _, metrics = train_and_log(
            params=params,
            experiment_name=experiment_name,
            tracking_uri=settings.MLFLOW_TRACKING_URI,
            run_id=run_id,
            data_dir=settings.DATA_DIR,
            artifacts_dir=settings.ARTIFACTS_DIR,
        )
        job_service.mark_completed(job_id, metrics=metrics)
        logger.info("Background training job %s (run_id=%s) completed", job_id, run_id)
    except Exception as exc:
        logger.exception("Background training job %s (run_id=%s) failed: %s", job_id, run_id, exc)
        job_service.mark_failed(job_id, error=str(exc))
        try:
            client = get_mlflow_client(settings.MLFLOW_TRACKING_URI)
            client.set_terminated(run_id, status="FAILED")
        except Exception:
            pass


def initiate_training(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
) -> TrainResponse:
    """Validate hyperparameters, create an MLflow run, and queue training."""
    try:
        params = Hyperparameters(
            alpha=request.alpha,
            max_iter=request.max_iter,
            penalty=request.penalty,
            loss=request.loss,
            tol=request.tol,
            learning_rate=request.learning_rate,
            eta0=request.eta0,
            random_state=request.random_state,
            train_sample_size=request.train_sample_size,
            test_sample_size=request.test_sample_size,
            validation_split=request.validation_split,
        )
    except ValueError as exc:
        raise TrainingJobError(f"Invalid training hyperparameters: {exc}") from exc

    experiment_name = request.experiment_name or settings.MLFLOW_EXPERIMENT_NAME
    run_name = (
        request.run_name
        or f"api-sgd-{params.penalty}-a{params.alpha}-iter{params.max_iter}"
    )

    try:
        _, experiment_id = configure_mlflow(
            tracking_uri=settings.MLFLOW_TRACKING_URI,
            experiment_name=experiment_name,
        )
        client = get_mlflow_client(settings.MLFLOW_TRACKING_URI)
        created_run = client.create_run(
            experiment_id=experiment_id,
            run_name=run_name,
            tags={"triggered_by": "fastapi"},
        )
        run_id = created_run.info.run_id
    except MlflowException as exc:
        raise MLflowConnectionError(
            "Failed to create MLflow run on tracking server", detail=str(exc)
        ) from exc
    except Exception as exc:
        raise MLflowConnectionError(
            "Unable to connect to MLflow tracking server", detail=str(exc)
        ) from exc

    job = job_service.create_job(run_id=run_id, experiment_id=experiment_id)
    background_tasks.add_task(
        _run_training_background,
        job_id=job.job_id,
        run_id=run_id,
        experiment_name=experiment_name,
        params=params,
    )

    logger.info(
        "Queued training job_id=%s run_id=%s experiment_id=%s",
        job.job_id,
        run_id,
        experiment_id,
    )
    return TrainResponse(
        message="Training initiated",
        run_id=run_id,
        experiment_id=experiment_id,
        job_id=job.job_id,
        status=job.status,
    )
