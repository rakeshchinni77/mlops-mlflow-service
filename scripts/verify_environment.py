"""Configuration and dependency validation script for local/CI environments."""

import importlib
import sys
from pathlib import Path

import yaml

REQUIRED_MODULES = [
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic_settings",
    "mlflow",
    "sklearn",
    "numpy",
    "pandas",
    "matplotlib",
    "psycopg2",
    "dotenv",
    "yaml",
    "requests",
    "httpx",
    "pytest",
]

REQUIRED_DIRECTORIES = [
    "api",
    "api/routes",
    "api/schemas",
    "api/services",
    "api/core",
    "api/utils",
    "ml_core",
    "ml_core/data",
    "mlflow_server",
    "config",
    "tests",
    "scripts",
]


def verify_environment() -> int:
    """Validate Python version, imports, directories, and configuration files."""
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    errors: list[str] = []

    if sys.version_info < (3, 10):
        errors.append(f"Python >= 3.10 required, found {sys.version}")

    for module_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            errors.append(f"Missing required dependency '{module_name}': {exc}")

    for rel_dir in REQUIRED_DIRECTORIES:
        if not (project_root / rel_dir).is_dir():
            errors.append(f"Missing required directory: {rel_dir}")

    exp_config = project_root / "config" / "experiment_config.yaml"
    if not exp_config.exists():
        errors.append("Missing config/experiment_config.yaml")
    else:
        with exp_config.open("r", encoding="utf-8") as f:
            parsed = yaml.safe_load(f)
        if not parsed or "tuning" not in parsed:
            errors.append("Invalid config/experiment_config.yaml: missing 'tuning' section")

    try:
        from api.core.config import get_settings

        cfg = get_settings()
        if not cfg.MLFLOW_TRACKING_URI:
            errors.append("MLFLOW_TRACKING_URI is empty")
    except Exception as exc:
        errors.append(f"Settings validation failed: {exc}")

    if errors:
        print("Environment verification FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"Environment verification PASSED (Python {sys.version.split()[0]}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(verify_environment())
