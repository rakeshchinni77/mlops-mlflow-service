"""Model Registry listing and promotion routes."""

from fastapi import APIRouter, status

from api.schemas.model import (
    ModelsResponse,
    PromoteModelRequest,
    PromoteModelResponse,
)
from api.services.registry_service import list_registered_models, promote_model

router = APIRouter(tags=["Models"])


@router.get(
    "/models",
    response_model=ModelsResponse,
    status_code=status.HTTP_200_OK,
    summary="List registered models and versions",
)
def get_models() -> ModelsResponse:
    """Query MLflow Model Registry for all registered models, versions, and stages."""
    return list_registered_models()


@router.post(
    "/models/promote",
    response_model=PromoteModelResponse,
    status_code=status.HTTP_200_OK,
    summary="Promote a Staging model version to Production",
)
def promote_registered_model(request: PromoteModelRequest) -> PromoteModelResponse:
    """Promote a specified or latest Staging model version safely to Production."""
    return promote_model(request)
