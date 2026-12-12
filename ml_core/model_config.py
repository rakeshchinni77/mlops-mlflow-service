"""Shared MLflow configuration, tracking helpers, and hyperparameter definitions."""

import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXPERIMENT_CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.yaml"

VALID_PENALTIES = ("l2", "l1", "elasticnet")
VALID_LOSSES = ("log_loss", "modified_huber")
VALID_LEARNING_RATES = ("optimal", "constant", "invscaling", "adaptive")


@dataclass
class Hyperparameters:
    """Hyperparameters for MNIST SGDClassifier training."""

    alpha: float = 0.0001
    max_iter: int = 100
    penalty: str = "l2"
    loss: str = "log_loss"
    tol: float = 0.001
    learning_rate: str = "optimal"
    eta0: float = 0.0
    random_state: int = 42
    train_sample_size: int = 10000
    test_sample_size: int = 2000
    validation_split: float = 0.2

    def __post_init__(self) -> None:
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}")
        if self.penalty not in VALID_PENALTIES:
            raise ValueError(f"penalty must be one of {VALID_PENALTIES}, got {self.penalty}")
        if self.loss not in VALID_LOSSES:
            raise ValueError(f"loss must be one of {VALID_LOSSES}, got {self.loss}")
        if self.learning_rate not in VALID_LEARNING_RATES:
            raise ValueError(
                f"learning_rate must be one of {VALID_LEARNING_RATES}, got {self.learning_rate}"
            )
        if self.learning_rate != "optimal" and self.eta0 <= 0:
            raise ValueError("eta0 must be > 0 when learning_rate is not 'optimal'")
        if not (0.05 <= self.validation_split <= 0.5):
            raise ValueError(
                f"validation_split must be between 0.05 and 0.5, got {self.validation_split}"
            )

    def to_params_dict(self) -> dict[str, Any]:
        """Return hyperparameters formatted for MLflow parameter logging."""
        return asdict(self)


@dataclass
class ExperimentConfig:
    """Loaded YAML configuration for experiments and hyperparameter tuning."""

    experiment_name: str = "mnist-classification"
    registered_model_name: str = "MNISTClassifier"
    primary_metric: str = "val_accuracy"
    default_stage: str = "Staging"
    production_stage: str = "Production"
    search_space: list[dict[str, Any]] = field(default_factory=list)
    defaults: dict[str, Any] = field(default_factory=dict)


def load_experiment_config(config_path: Path | None = None) -> ExperimentConfig:
    """Load experiment and tuning configuration from YAML."""
    path = config_path or DEFAULT_EXPERIMENT_CONFIG_PATH
    if not path.exists():
        return ExperimentConfig()

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    exp = raw.get("experiment", {})
    dataset = raw.get("dataset", {})
    training = raw.get("training", {}).get("default_hyperparameters", {})
    tuning = raw.get("tuning", {})

    defaults = {
        **training,
        "train_sample_size": dataset.get("train_sample_size", 10000),
        "test_sample_size": dataset.get("test_sample_size", 2000),
        "validation_split": dataset.get("validation_split", 0.2),
    }

    return ExperimentConfig(
        experiment_name=os.getenv(
            "MLFLOW_EXPERIMENT_NAME", exp.get("name", "mnist-classification")
        ),
        registered_model_name=os.getenv(
            "MLFLOW_REGISTERED_MODEL_NAME",
            exp.get("registered_model_name", "MNISTClassifier"),
        ),
        primary_metric=exp.get("primary_metric", "val_accuracy"),
        default_stage=exp.get("default_stage", "Staging"),
        production_stage=exp.get("production_stage", "Production"),
        search_space=tuning.get("search_space", []),
        defaults=defaults,
    )


def get_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resolve the MLflow tracking URI from argument or environment."""
    uri = (tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")).strip()
    if not uri:
        raise ValueError("MLFLOW_TRACKING_URI cannot be empty")
    return uri


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> tuple[str, str]:
    """Configure MLflow tracking URI and active experiment, returning (uri, experiment_id)."""
    uri = get_tracking_uri(tracking_uri)
    mlflow.set_tracking_uri(uri)

    exp_name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME", "mnist-classification")
    experiment_id = get_or_create_experiment(exp_name, tracking_uri=uri)
    mlflow.set_experiment(experiment_name=exp_name)
    return uri, experiment_id


def get_mlflow_client(tracking_uri: str | None = None) -> MlflowClient:
    """Return an MlflowClient bound to the configured tracking URI."""
    uri = get_tracking_uri(tracking_uri)
    return MlflowClient(tracking_uri=uri)


def check_mlflow_connection(tracking_uri: str | None = None, timeout: int = 5) -> bool:
    """Check whether the MLflow Tracking Server is reachable."""
    uri = get_tracking_uri(tracking_uri)
    if uri.startswith(("http://", "https://")):
        health_url = f"{uri.rstrip('/')}/health"
        try:
            with urllib.request.urlopen(health_url, timeout=timeout) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    try:
        client = MlflowClient(tracking_uri=uri)
        client.search_experiments(max_results=1)
        return True
    except Exception:
        return False


def get_or_create_experiment(
    experiment_name: str,
    tracking_uri: str | None = None,
) -> str:
    """Retrieve an existing active MLflow experiment or create a new one."""
    client = get_mlflow_client(tracking_uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        if existing.lifecycle_stage == "deleted":
            client.restore_experiment(existing.experiment_id)
        return existing.experiment_id
    return client.create_experiment(name=experiment_name)


def log_run_metadata(
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    artifacts: list[Path] | None = None,
) -> None:
    """Log parameters, metrics, tags, and local file artifacts to the active MLflow run."""
    if params:
        mlflow.log_params(params)
    if metrics:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    if tags:
        mlflow.set_tags(tags)
    if artifacts:
        for artifact_path in artifacts:
            path_obj = Path(artifact_path)
            if path_obj.exists():
                mlflow.log_artifact(str(path_obj))
