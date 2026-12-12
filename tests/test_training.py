"""Unit tests for ML Core data loading, preprocessing, evaluation, and training."""

from pathlib import Path

import pytest

from ml_core.data.dataset import load_mnist_splits
from ml_core.data.preprocessing import preprocess_splits
from ml_core.evaluate import compute_classification_metrics, evaluate_model
from ml_core.model_config import Hyperparameters, load_experiment_config
from ml_core.run_experiments import _build_train_command
from ml_core.train import build_classifier, train_and_log


@pytest.mark.unit
def test_hyperparameters_validation():
    hp = Hyperparameters(alpha=0.001, max_iter=50, penalty="l2", loss="log_loss")
    params_dict = hp.to_params_dict()
    assert params_dict["alpha"] == 0.001

    with pytest.raises(ValueError):
        Hyperparameters(alpha=-0.1)

    with pytest.raises(ValueError):
        Hyperparameters(penalty="invalid")

    with pytest.raises(ValueError):
        Hyperparameters(learning_rate="adaptive", eta0=0.0)


@pytest.mark.unit
def test_load_experiment_config_has_at_least_10_configs():
    cfg = load_experiment_config()
    assert cfg.experiment_name
    assert cfg.registered_model_name == "MNISTClassifier"
    assert len(cfg.search_space) >= 10


@pytest.mark.unit
def test_load_mnist_splits_and_preprocess(synthetic_mnist_cache: Path):
    splits = load_mnist_splits(
        data_dir=synthetic_mnist_cache,
        train_sample_size=500,
        test_sample_size=100,
        validation_split=0.2,
        random_state=42,
    )
    assert splits.X_train.shape == (400, 784)
    assert splits.X_val.shape == (100, 784)
    assert splits.X_test.shape == (100, 784)

    processed = preprocess_splits(splits)
    assert float(processed.X_train.max()) <= 1.0
    assert float(processed.X_train.min()) >= 0.0


@pytest.mark.unit
def test_evaluate_model_generates_metrics_and_artifacts(
    synthetic_mnist_cache: Path, tmp_path: Path
):
    splits = preprocess_splits(
        load_mnist_splits(
            data_dir=synthetic_mnist_cache,
            train_sample_size=400,
            test_sample_size=100,
            validation_split=0.2,
            random_state=42,
        )
    )
    hp = Hyperparameters(
        alpha=0.001,
        max_iter=10,
        train_sample_size=400,
        test_sample_size=100,
    )
    model = build_classifier(hp)
    model.fit(splits.X_train, splits.y_train)

    metrics = compute_classification_metrics(splits.y_test, model.predict(splits.X_test))
    assert 0.0 <= metrics["accuracy"] <= 1.0

    result = evaluate_model(
        model=model,
        X_val=splits.X_val,
        y_val=splits.y_val,
        X_test=splits.X_test,
        y_test=splits.y_test,
        artifacts_dir=tmp_path / "artifacts",
        run_tag="unittest",
    )
    assert "val_accuracy" in result.metrics
    assert "test_accuracy" in result.metrics
    assert len(result.artifact_paths) == 3
    for path in result.artifact_paths:
        assert path.exists()


@pytest.mark.unit
def test_train_and_log_local_tracking(synthetic_mnist_cache: Path, tmp_path: Path):
    tracking_uri = (tmp_path / "mlruns").resolve().as_uri()
    hp = Hyperparameters(
        alpha=0.001,
        max_iter=15,
        train_sample_size=400,
        test_sample_size=100,
        random_state=42,
    )
    run_id, exp_id, metrics = train_and_log(
        params=hp,
        experiment_name="unit-test-mnist",
        tracking_uri=tracking_uri,
        data_dir=synthetic_mnist_cache,
        artifacts_dir=tmp_path / "artifacts",
    )
    assert run_id
    assert exp_id
    assert "val_accuracy" in metrics
    assert "test_accuracy" in metrics


@pytest.mark.unit
def test_build_train_command():
    cmd = _build_train_command(
        config_item={"alpha": 0.0005, "max_iter": 120, "penalty": "l1"},
        defaults={"random_state": 42},
        experiment_name="mnist-classification",
        tracking_uri="http://localhost:5000",
        run_name="tuning-01",
        train_sample_size=1000,
        test_sample_size=200,
    )
    assert "ml_core.train" in cmd
    assert "0.0005" in cmd
    assert "l1" in cmd
