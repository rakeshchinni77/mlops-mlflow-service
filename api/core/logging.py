"""Structured logging configuration for the FastAPI and ML Core services."""

import logging
import logging.config

import yaml

from api.core.config import settings


def setup_logging(log_level: str | None = None) -> None:
    """Configure application-wide logging from YAML config with safe fallback."""
    resolved_level = (log_level or settings.LOG_LEVEL).upper()
    config_path = settings.project_root / "config" / "logging_config.yaml"

    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if isinstance(config, dict):
            config.setdefault("root", {})["level"] = resolved_level
            if "handlers" in config and "console" in config["handlers"]:
                config["handlers"]["console"]["level"] = resolved_level
            logging.config.dictConfig(config)
            return

    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    """Return a logger instance configured with application defaults."""
    if not logging.getLogger().handlers:
        setup_logging()
    return logging.getLogger(name)
