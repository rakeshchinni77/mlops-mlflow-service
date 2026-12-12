"""Production digit inference route."""

from fastapi import APIRouter, status

from api.schemas.prediction import PredictionRequest, PredictionResponse
from api.services.prediction_service import predict_digit

router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict MNIST digit using Production model",
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Predict the digit (0-9) for a 784-pixel image using the Production model."""
    return predict_digit(request)
