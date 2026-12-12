"""MLflow Model Registry registration and stage promotion utilities."""

import argparse
import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from mlflow.exceptions import MlflowException

from ml_core.model_config import get_mlflow_client

load_dotenv()


@dataclass
class RegistrationResult:
    """Result returned after registering or promoting a model version."""

    model_name: str
    version: str
    stage: str
    run_id: str
    source: str


def _ensure_registered_model(client, model_name: str, description: str) -> None:
    """Create the registered model entry if it does not already exist."""
    try:
        client.get_registered_model(model_name)
    except MlflowException:
        try:
            client.create_registered_model(name=model_name, description=description)
        except MlflowException:
            # Handle race condition if another process created it concurrently
            client.get_registered_model(model_name)


def register_best_model(
    run_id: str,
    model_name: str | None = None,
    stage: str = "Staging",
    alias: str | None = "challenger",
    tracking_uri: str | None = None,
    description: str | None = None,
) -> RegistrationResult:
    """Register a model from an MLflow run and transition it to the target stage."""
    resolved_name = model_name or os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "MNISTClassifier")
    client = get_mlflow_client(tracking_uri)

    _ensure_registered_model(
        client,
        resolved_name,
        description="MNIST digit classifier managed by MLOps service.",
    )

    model_source = f"runs:/{run_id}/model"
    mv = client.create_model_version(
        name=resolved_name,
        source=model_source,
        run_id=run_id,
        description=description or f"Registered from run {run_id}",
    )

    client.transition_model_version_stage(
        name=resolved_name,
        version=mv.version,
        stage=stage,
        archive_existing_versions=False,
    )

    if alias:
        try:
            client.set_registered_model_alias(resolved_name, alias, mv.version)
        except MlflowException:
            pass

    return RegistrationResult(
        model_name=resolved_name,
        version=str(mv.version),
        stage=stage,
        run_id=run_id,
        source=model_source,
    )


def promote_model_version(
    model_name: str | None = None,
    version: str | None = None,
    archive_existing_production: bool = True,
    tracking_uri: str | None = None,
) -> RegistrationResult:
    """Promote a Staging (or specified) model version safely to Production."""
    resolved_name = model_name or os.getenv("MLFLOW_REGISTERED_MODEL_NAME", "MNISTClassifier")
    client = get_mlflow_client(tracking_uri)

    versions = client.search_model_versions(f"name='{resolved_name}'")
    if not versions:
        raise ValueError(f"Registered model '{resolved_name}' has no versions to promote")

    target = None
    if version is not None:
        for mv in versions:
            if str(mv.version) == str(version):
                target = mv
                break
        if target is None:
            raise ValueError(
                f"Model '{resolved_name}' version '{version}' does not exist"
            )
    else:
        staging_versions = [mv for mv in versions if mv.current_stage == "Staging"]
        if not staging_versions:
            raise ValueError(
                f"No 'Staging' version found for model '{resolved_name}'. "
                "Specify --version explicitly or stage a version first."
            )
        target = max(staging_versions, key=lambda mv: int(mv.version))

    client.transition_model_version_stage(
        name=resolved_name,
        version=str(target.version),
        stage="Production",
        archive_existing_versions=archive_existing_production,
    )

    try:
        client.set_registered_model_alias(resolved_name, "champion", str(target.version))
    except MlflowException:
        pass

    return RegistrationResult(
        model_name=resolved_name,
        version=str(target.version),
        stage="Production",
        run_id=target.run_id or "",
        source=target.source or "",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register or promote MLflow model versions.")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None, help="Run ID to register into Staging.")
    parser.add_argument("--stage", type=str, default="Staging")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Promote a Staging (or --version) model version to Production.",
    )
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args(argv)

    if args.promote:
        res = promote_model_version(
            model_name=args.model_name,
            version=args.version,
            tracking_uri=args.tracking_uri,
        )
        print(
            f"Promoted {res.model_name} v{res.version} (run_id={res.run_id}) to {res.stage}"
        )
        return 0

    if args.run_id:
        res = register_best_model(
            run_id=args.run_id,
            model_name=args.model_name,
            stage=args.stage,
            tracking_uri=args.tracking_uri,
        )
        print(
            f"Registered {res.model_name} v{res.version} (run_id={res.run_id}) in {res.stage}"
        )
        return 0

    parser.error("Specify either --run-id to register or --promote to promote to Production.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
