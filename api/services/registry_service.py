"""Service layer for MLflow Model Registry queries and version promotions."""

from mlflow.exceptions import MlflowException

from api.core.config import settings
from api.core.exceptions import (
    MLflowConnectionError,
    ModelNotFoundError,
    ModelPromotionError,
)
from api.core.logging import get_logger
from api.schemas.model import (
    ModelsResponse,
    ModelVersionInfo,
    PromoteModelRequest,
    PromoteModelResponse,
    RegisteredModelSummary,
)
from ml_core.model_config import get_mlflow_client
from ml_core.register_model import promote_model_version

logger = get_logger(__name__)


def _to_version_info(mv) -> ModelVersionInfo:
    """Convert an MLflow ModelVersion object into a Pydantic schema."""
    aliases = list(getattr(mv, "aliases", []) or [])
    return ModelVersionInfo(
        name=str(mv.name),
        version=str(mv.version),
        current_stage=str(mv.current_stage),
        status=str(mv.status),
        run_id=mv.run_id,
        source=mv.source,
        creation_timestamp=mv.creation_timestamp,
        last_updated_timestamp=mv.last_updated_timestamp,
        aliases=aliases,
    )


def list_registered_models() -> ModelsResponse:
    """List all registered models and their versions from MLflow Model Registry."""
    try:
        client = get_mlflow_client(settings.MLFLOW_TRACKING_URI)
        registered_models = client.search_registered_models()
        all_versions = client.search_model_versions("")
    except MlflowException as exc:
        raise MLflowConnectionError(
            "Failed to query MLflow Model Registry", detail=str(exc)
        ) from exc
    except Exception as exc:
        raise MLflowConnectionError(
            "Unable to connect to MLflow tracking server", detail=str(exc)
        ) from exc

    versions_by_model: dict[str, list[ModelVersionInfo]] = {}
    flat_versions: list[ModelVersionInfo] = []
    for mv in all_versions:
        info = _to_version_info(mv)
        flat_versions.append(info)
        versions_by_model.setdefault(info.name, []).append(info)

    model_summaries: list[RegisteredModelSummary] = []
    for rm in registered_models:
        latest = [_to_version_info(lv) for lv in (rm.latest_versions or [])]
        model_versions = sorted(
            versions_by_model.get(rm.name, []),
            key=lambda item: int(item.version) if item.version.isdigit() else 0,
            reverse=True,
        )
        model_summaries.append(
            RegisteredModelSummary(
                name=rm.name,
                description=rm.description,
                latest_versions=latest,
                versions=model_versions,
            )
        )

    return ModelsResponse(
        models=model_summaries,
        versions=flat_versions,
        total_models=len(model_summaries),
        total_versions=len(flat_versions),
    )


def promote_model(request: PromoteModelRequest) -> PromoteModelResponse:
    """Promote a Staging (or specified) model version safely to Production."""
    try:
        result = promote_model_version(
            model_name=request.model_name,
            version=request.version,
            archive_existing_production=request.archive_existing_production,
            tracking_uri=settings.MLFLOW_TRACKING_URI,
        )
    except ValueError as exc:
        msg = str(exc)
        if "does not exist" in msg or "no versions" in msg.lower():
            raise ModelNotFoundError(msg) from exc
        raise ModelPromotionError(msg) from exc
    except MlflowException as exc:
        raise MLflowConnectionError(
            "MLflow error during model promotion", detail=str(exc)
        ) from exc
    except Exception as exc:
        raise MLflowConnectionError(
            "Unable to promote model on MLflow server", detail=str(exc)
        ) from exc

    logger.info(
        "Promoted model %s v%s (run_id=%s) to %s",
        result.model_name,
        result.version,
        result.run_id,
        result.stage,
    )
    return PromoteModelResponse(
        message=f"Promoted {result.model_name} version {result.version} to Production",
        model_name=result.model_name,
        version=result.version,
        stage=result.stage,
        run_id=result.run_id,
    )
