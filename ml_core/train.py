"""Standalone MNIST model training script with MLflow experiment tracking."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.linear_model import SGDClassifier

from ml_core.data.dataset import load_mnist_splits
from ml_core.data.preprocessing import preprocess_splits
from ml_core.evaluate import evaluate_model
from ml_core.model_config import (
    Hyperparameters,
    configure_mlflow,
    log_run_metadata,
)

load_dotenv()


def build_classifier(params: Hyperparameters) -> SGDClassifier:
    """Instantiate a reproducible SGDClassifier from validated hyperparameters."""
    return SGDClassifier(
        loss=params.loss,
        penalty=params.penalty,
        alpha=params.alpha,
        max_iter=params.max_iter,
        tol=params.tol,
        learning_rate=params.learning_rate,
        eta0=params.eta0,
        random_state=params.random_state,
    )


def train_and_log(
    params: Hyperparameters,
    experiment_name: str | None = None,
    tracking_uri: str | None = None,
    run_id: str | None = None,
    run_name: str | None = None,
    data_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> tuple[str, str, dict[str, float]]:
    """Train SGDClassifier on MNIST and log parameters, metrics, model, and artifacts."""
    resolved_uri, experiment_id = configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )

    resolved_artifacts_base = Path(
        artifacts_dir or os.getenv("ARTIFACTS_DIR", "./artifacts")
    ).resolve()
    resolved_artifacts_base.mkdir(parents=True, exist_ok=True)

    run_context = (
        mlflow.start_run(run_id=run_id)
        if run_id
        else mlflow.start_run(
            experiment_id=experiment_id,
            run_name=run_name
            or f"sgd-{params.penalty}-alpha{params.alpha}-iter{params.max_iter}",
        )
    )

    with run_context as active_run:
        active_run_id = active_run.info.run_id
        active_exp_id = active_run.info.experiment_id
        try:
            raw_splits = load_mnist_splits(
                data_dir=data_dir,
                train_sample_size=params.train_sample_size,
                test_sample_size=params.test_sample_size,
                validation_split=params.validation_split,
                random_state=params.random_state,
            )
            splits = preprocess_splits(raw_splits)

            model = build_classifier(params)
            model.fit(splits.X_train, splits.y_train)

            with tempfile.TemporaryDirectory(dir=resolved_artifacts_base) as tmp_dir:
                eval_result = evaluate_model(
                    model=model,
                    X_val=splits.X_val,
                    y_val=splits.y_val,
                    X_test=splits.X_test,
                    y_test=splits.y_test,
                    artifacts_dir=Path(tmp_dir),
                    run_tag=active_run_id[:8],
                )

                tags = {
                    "dataset": "mnist_784",
                    "algorithm": "SGDClassifier",
                    "framework": "scikit-learn",
                    "tracking_uri": resolved_uri,
                    "train_samples": str(splits.metadata["train_samples"]),
                    "val_samples": str(splits.metadata["val_samples"]),
                    "test_samples": str(splits.metadata["test_samples"]),
                }

                log_run_metadata(
                    params=params.to_params_dict(),
                    metrics=eval_result.metrics,
                    tags=tags,
                    artifacts=eval_result.artifact_paths,
                )

            input_example = splits.X_test[:2]
            signature = infer_signature(input_example, model.predict_proba(input_example))
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                pyfunc_predict_fn="predict_proba",
            )

            print(
                f"Training completed | run_id={active_run_id} | "
                f"experiment_id={active_exp_id} | "
                f"val_accuracy={eval_result.metrics['val_accuracy']:.4f} | "
                f"test_accuracy={eval_result.metrics['test_accuracy']:.4f}"
            )
            return active_run_id, active_exp_id, eval_result.metrics

        except Exception as exc:
            mlflow.set_tag("training_error", str(exc)[:250])
            mlflow.end_run(status="FAILED")
            raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line hyperparameters and execution arguments."""
    parser = argparse.ArgumentParser(description="Train MNIST classifier with MLflow tracking.")
    parser.add_argument("--alpha", type=float, default=0.0001)
    parser.add_argument("--max-iter", "--max_iter", dest="max_iter", type=int, default=100)
    parser.add_argument("--penalty", type=str, default="l2", choices=["l2", "l1", "elasticnet"])
    parser.add_argument(
        "--loss", type=str, default="log_loss", choices=["log_loss", "modified_huber"]
    )
    parser.add_argument("--tol", type=float, default=0.001)
    parser.add_argument(
        "--learning-rate",
        "--learning_rate",
        dest="learning_rate",
        type=str,
        default="optimal",
        choices=["optimal", "constant", "invscaling", "adaptive"],
    )
    parser.add_argument("--eta0", type=float, default=0.0)
    parser.add_argument("--random-state", "--random_state", dest="random_state", type=int, default=42)
    parser.add_argument(
        "--train-sample-size",
        "--train_sample_size",
        dest="train_sample_size",
        type=int,
        default=int(os.getenv("DEFAULT_TRAIN_SAMPLE_SIZE", "10000")),
    )
    parser.add_argument(
        "--test-sample-size",
        "--test_sample_size",
        dest="test_sample_size",
        type=int,
        default=int(os.getenv("DEFAULT_TEST_SAMPLE_SIZE", "2000")),
    )
    parser.add_argument(
        "--validation-split",
        "--validation_split",
        dest="validation_split",
        type=float,
        default=0.2,
    )
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    params = Hyperparameters(
        alpha=args.alpha,
        max_iter=args.max_iter,
        penalty=args.penalty,
        loss=args.loss,
        tol=args.tol,
        learning_rate=args.learning_rate,
        eta0=args.eta0,
        random_state=args.random_state,
        train_sample_size=args.train_sample_size,
        test_sample_size=args.test_sample_size,
        validation_split=args.validation_split,
    )
    train_and_log(
        params=params,
        experiment_name=args.experiment_name,
        tracking_uri=args.tracking_uri,
        run_id=args.run_id,
        run_name=args.run_name,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
