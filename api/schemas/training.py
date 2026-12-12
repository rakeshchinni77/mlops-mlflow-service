"""Pydantic schemas for model training initiation requests and responses."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class TrainRequest(BaseModel):
    """Hyperparameter payload to initiate an asynchronous MNIST training run."""

    alpha: float = Field(default=0.0001, gt=0.0, le=10.0, description="L2/L1 regularization alpha.")
    max_iter: int = Field(default=100, ge=1, le=5000, description="Maximum SGD iterations.")
    penalty: Literal["l2", "l1", "elasticnet"] = Field(
        default="l2", description="Regularization penalty type."
    )
    loss: Literal["log_loss", "modified_huber"] = Field(
        default="log_loss", description="Loss function supporting probability estimates."
    )
    tol: float = Field(default=0.001, gt=0.0, le=1.0, description="Stopping criterion tolerance.")
    learning_rate: Literal["optimal", "constant", "invscaling", "adaptive"] = Field(
        default="optimal", description="Learning rate schedule."
    )
    eta0: float = Field(default=0.0, ge=0.0, le=10.0, description="Initial learning rate.")
    random_state: int = Field(default=42, ge=0, description="Deterministic random seed.")
    train_sample_size: int = Field(
        default=10000, ge=100, le=60000, description="Number of MNIST training samples."
    )
    test_sample_size: int = Field(
        default=2000, ge=50, le=10000, description="Number of MNIST test samples."
    )
    validation_split: float = Field(
        default=0.2, ge=0.05, le=0.5, description="Validation fraction from train pool."
    )
    experiment_name: Optional[str] = Field(
        default=None, description="Optional MLflow experiment name override."
    )
    run_name: Optional[str] = Field(default=None, description="Optional MLflow run name.")

    @model_validator(mode="after")
    def validate_learning_rate_schedule(self) -> "TrainRequest":
        """Require eta0 > 0 whenever learning_rate is not 'optimal'."""
        if self.learning_rate != "optimal" and self.eta0 <= 0.0:
            raise ValueError("eta0 must be greater than 0 when learning_rate is not 'optimal'")
        return self


class TrainResponse(BaseModel):
    """Response returned immediately after queueing a training run."""

    message: str
    run_id: str
    experiment_id: str
    job_id: str
    status: str
