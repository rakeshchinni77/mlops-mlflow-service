"""Centralized application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings sourced from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application
    APP_NAME: str = Field(default="MLOps Experiment Tracking and Model Registry Service")
    APP_VERSION: str = Field(default="1.0.0")
    ENVIRONMENT: str = Field(default="development")
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    LOG_LEVEL: str = Field(default="INFO")

    # PostgreSQL
    POSTGRES_DB: str = Field(default="mlflow_db")
    POSTGRES_USER: str = Field(default="mlflow_user")
    POSTGRES_PASSWORD: str = Field(default="mlflow_password")
    POSTGRES_HOST: str = Field(default="postgres")
    POSTGRES_PORT: int = Field(default=5432, ge=1, le=65535)

    # MLflow
    MLFLOW_TRACKING_URI: str = Field(default="http://localhost:5000")
    MLFLOW_BACKEND_STORE_URI: Optional[str] = Field(default=None)
    MLFLOW_ARTIFACT_ROOT: str = Field(default="/mlflow/artifacts")
    MLFLOW_EXPERIMENT_NAME: str = Field(default="mnist-classification")
    MLFLOW_REGISTERED_MODEL_NAME: str = Field(default="MNISTClassifier")
    MLFLOW_REQUEST_TIMEOUT: int = Field(default=30, ge=1, le=300)

    # Paths & Training Defaults
    DATA_DIR: str = Field(default="./data")
    ARTIFACTS_DIR: str = Field(default="./artifacts")
    LOGS_DIR: str = Field(default="./logs")
    DEFAULT_TRAIN_SAMPLE_SIZE: int = Field(default=10000, ge=100, le=60000)
    DEFAULT_TEST_SAMPLE_SIZE: int = Field(default=2000, ge=50, le=10000)
    DEFAULT_RANDOM_STATE: int = Field(default=42, ge=0)

    @field_validator("MLFLOW_TRACKING_URI")
    @classmethod
    def validate_tracking_uri(cls, value: str) -> str:
        """Ensure MLflow tracking URI is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MLFLOW_TRACKING_URI must not be empty")
        return cleaned

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate the log level."""
        level = value.strip().upper()
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if level not in valid_levels:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(valid_levels)}")
        return level

    @property
    def database_url(self) -> str:
        """Return PostgreSQL connection URL derived from environment settings."""
        if self.MLFLOW_BACKEND_STORE_URI:
            return self.MLFLOW_BACKEND_STORE_URI
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def project_root(self) -> Path:
        """Return the repository root directory."""
        return Path(__file__).resolve().parent.parent.parent


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
