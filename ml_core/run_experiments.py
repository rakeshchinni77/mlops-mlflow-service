"""Hyperparameter experiment orchestration, best-run selection, and registration."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from ml_core.model_config import (
    configure_mlflow,
    load_experiment_config,
)
from ml_core.register_model import RegistrationResult, register_best_model

load_dotenv()


@dataclass
class ExperimentRunSummary:
    """Summary of hyperparameter orchestration and best model registration."""

    experiment_id: str
    experiment_name: str
    total_configs: int
    successful_runs: int
    failed_runs: int
    best_run_id: str
    best_metric_name: str
    best_metric_value: float
    registration: RegistrationResult


def _build_train_command(
    config_item: dict,
    defaults: dict,
    experiment_name: str,
    tracking_uri: str,
    run_name: str,
    train_sample_size: int | None,
    test_sample_size: int | None,
) -> list[str]:
    """Build subprocess CLI command for ml_core.train."""
    merged = {**defaults, **config_item}
    cmd = [
        sys.executable,
        "-m",
        "ml_core.train",
        "--alpha",
        str(merged.get("alpha", 0.0001)),
        "--max-iter",
        str(merged.get("max_iter", 100)),
        "--penalty",
        str(merged.get("penalty", "l2")),
        "--loss",
        str(merged.get("loss", "log_loss")),
        "--tol",
        str(merged.get("tol", 0.001)),
        "--learning-rate",
        str(merged.get("learning_rate", "optimal")),
        "--eta0",
        str(merged.get("eta0", 0.0)),
        "--random-state",
        str(merged.get("random_state", 42)),
        "--train-sample-size",
        str(train_sample_size or merged.get("train_sample_size", 10000)),
        "--test-sample-size",
        str(test_sample_size or merged.get("test_sample_size", 2000)),
        "--validation-split",
        str(merged.get("validation_split", 0.2)),
        "--experiment-name",
        experiment_name,
        "--tracking-uri",
        tracking_uri,
        "--run-name",
        run_name,
    ]
    return cmd


def run_experiments(
    experiment_name: str | None = None,
    model_name: str | None = None,
    tracking_uri: str | None = None,
    min_runs: int = 10,
    train_sample_size: int | None = None,
    test_sample_size: int | None = None,
    register_best: bool = True,
) -> ExperimentRunSummary:
    """Execute hyperparameter tuning runs, select best run, and register to Staging."""
    cfg = load_experiment_config()
    resolved_exp_name = experiment_name or cfg.experiment_name
    resolved_model_name = model_name or cfg.registered_model_name
    resolved_uri, experiment_id = configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=resolved_exp_name,
    )

    search_space = list(cfg.search_space)
    if len(search_space) < min_runs:
        raise ValueError(
            f"Search space must have at least {min_runs} configurations, found {len(search_space)}"
        )

    successful = 0
    failed = 0
    failure_messages: list[str] = []

    for idx, hp_config in enumerate(search_space, start=1):
        run_name = (
            f"tuning-{idx:02d}-{hp_config.get('penalty', 'l2')}"
            f"-a{hp_config.get('alpha', 0.0001)}"
        )
        cmd = _build_train_command(
            config_item=hp_config,
            defaults=cfg.defaults,
            experiment_name=resolved_exp_name,
            tracking_uri=resolved_uri,
            run_name=run_name,
            train_sample_size=train_sample_size,
            test_sample_size=test_sample_size,
        )
        print(f"[{idx}/{len(search_space)}] Launching: {run_name}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            successful += 1
            if proc.stdout.strip():
                print(f"  -> {proc.stdout.strip().splitlines()[-1]}")
        else:
            failed += 1
            err_msg = (proc.stderr or proc.stdout or "Unknown error").strip()
            failure_messages.append(f"{run_name}: {err_msg}")
            print(f"  -> FAILED (code={proc.returncode}): {err_msg}", file=sys.stderr)

    if successful == 0:
        raise RuntimeError(
            "All hyperparameter training runs failed:\n" + "\n".join(failure_messages)
        )

    primary_metric = cfg.primary_metric
    runs_df = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string="status = 'FINISHED'",
        order_by=[f"metrics.{primary_metric} DESC"],
    )

    metric_col = f"metrics.{primary_metric}"
    if runs_df.empty or metric_col not in runs_df.columns:
        raise RuntimeError(
            f"No finished runs found with metric '{primary_metric}' in experiment '{resolved_exp_name}'"
        )

    valid_runs = runs_df.dropna(subset=[metric_col])
    if valid_runs.empty:
        raise RuntimeError(f"All finished runs are missing metric '{primary_metric}'")

    best_row = valid_runs.iloc[0]
    best_run_id = str(best_row["run_id"])
    best_metric_value = float(best_row[metric_col])

    print(
        f"\nBest run selected: run_id={best_run_id}, "
        f"{primary_metric}={best_metric_value:.4f}"
    )

    if register_best:
        registration = register_best_model(
            run_id=best_run_id,
            model_name=resolved_model_name,
            stage=cfg.default_stage,
            alias="challenger",
            tracking_uri=resolved_uri,
            description=(
                f"Best MNIST classifier from tuning ({primary_metric}={best_metric_value:.4f})"
            ),
        )
        print(
            f"Registered {registration.model_name} v{registration.version} "
            f"and transitioned to {registration.stage}"
        )
    else:
        registration = RegistrationResult(
            model_name=resolved_model_name,
            version="0",
            stage="None",
            run_id=best_run_id,
            source=f"runs:/{best_run_id}/model",
        )

    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "./artifacts")).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / "experiment_summary.json"
    summary_payload = {
        "experiment_id": experiment_id,
        "experiment_name": resolved_exp_name,
        "total_configs": len(search_space),
        "successful_runs": successful,
        "failed_runs": failed,
        "best_run_id": best_run_id,
        "best_metric_name": primary_metric,
        "best_metric_value": best_metric_value,
        "registered_model_name": registration.model_name,
        "registered_model_version": registration.version,
        "registered_model_stage": registration.stage,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return ExperimentRunSummary(
        experiment_id=experiment_id,
        experiment_name=resolved_exp_name,
        total_configs=len(search_space),
        successful_runs=successful,
        failed_runs=failed,
        best_run_id=best_run_id,
        best_metric_name=primary_metric,
        best_metric_value=best_metric_value,
        registration=registration,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run MNIST hyperparameter search and register best model."
    )
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--min-runs", type=int, default=10)
    parser.add_argument("--train-sample-size", type=int, default=None)
    parser.add_argument("--test-sample-size", type=int, default=None)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args(argv)

    run_experiments(
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        tracking_uri=args.tracking_uri,
        min_runs=args.min_runs,
        train_sample_size=args.train_sample_size,
        test_sample_size=args.test_sample_size,
        register_best=not args.no_register,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
