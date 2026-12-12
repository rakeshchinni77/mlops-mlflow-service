"""End-to-end integration tests for MLflow Tracking Server and run_experiments."""

import os
import uuid

import mlflow
import pytest

from ml_core.model_config import (
    Hyperparameters,
    check_mlflow_connection,
    get_mlflow_client,
)
from ml_core.run_experiments import run_experiments
from ml_core.train import train_and_log
from tests.conftest import get_live_tracking_uri


@pytest.fixture
def live_mlflow_uri() -> str:
    uri = get_live_tracking_uri()
    if not check_mlflow_connection(uri, timeout=3):
        pytest.skip(f"Live MLflow Tracking Server not reachable at {uri}")
    return uri


@pytest.mark.integration
def test_live_training_logs_params_metrics_and_artifacts(live_mlflow_uri: str):
    exp_name = f"integration-tracking-{uuid.uuid4().hex[:8]}"
    hp = Hyperparameters(
        alpha=0.0005,
        max_iter=30,
        penalty="l2",
        loss="log_loss",
        random_state=42,
        train_sample_size=1200,
        test_sample_size=300,
    )
    run_id, exp_id, metrics = train_and_log(
        params=hp,
        experiment_name=exp_name,
        tracking_uri=live_mlflow_uri,
        data_dir=os.getenv("DATA_DIR", "./data"),
    )
    assert metrics["val_accuracy"] > 0.5

    client = get_mlflow_client(live_mlflow_uri)
    run = client.get_run(run_id)
    assert run.info.experiment_id == exp_id
    assert run.info.status == "FINISHED"
    assert run.data.params["penalty"] == "l2"
    assert "val_accuracy" in run.data.metrics
    assert "test_accuracy" in run.data.metrics

    artifacts = client.list_artifacts(run_id)
    artifact_names = {item.path for item in artifacts}
    assert "model" in artifact_names
    assert any(name.startswith("confusion_matrix_") for name in artifact_names)
    assert any(name.startswith("classification_report_") for name in artifact_names)

    # Verify artifact download works via MLflow artifact proxy
    downloaded_dir = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="model",
        tracking_uri=live_mlflow_uri,
    )
    assert os.path.isdir(downloaded_dir)


@pytest.mark.integration
def test_run_experiments_orchestrates_at_least_10_runs_and_selects_best(
    live_mlflow_uri: str,
):
    exp_name = f"integration-tuning-{uuid.uuid4().hex[:8]}"
    summary = run_experiments(
        experiment_name=exp_name,
        model_name="MNISTClassifier",
        tracking_uri=live_mlflow_uri,
        min_runs=10,
        train_sample_size=1000,
        test_sample_size=250,
        register_best=True,
    )
    assert summary.total_configs >= 10
    assert summary.successful_runs >= 10
    assert summary.failed_runs == 0
    assert summary.best_run_id
    assert summary.registration.model_name == "MNISTClassifier"
    assert summary.registration.stage == "Staging"

    client = get_mlflow_client(live_mlflow_uri)
    runs = client.search_runs(experiment_ids=[summary.experiment_id])
    assert len(runs) >= 10
