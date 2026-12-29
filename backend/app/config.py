from pathlib import Path
from typing import Annotated, Any
from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


def normalize_database_url(raw_url: str) -> str:
    """Normalize postgres:// / postgresql:// URLs to use psycopg3 driver."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://") and "+psycopg" not in url and "+psycopg2" not in url:
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FRAUD_")

    app_name: str = "Context-Aware Financial Fraud Detection System"
    app_version: str = "1.0.0"
    environment: str = "development"  # "development" | "production"

    database_url: str = f"sqlite:///{(BASE_DIR / 'fraud_detection.db').as_posix()}"
    datasets_dir: Path = BASE_DIR / "datasets"
    trained_models_dir: Path = BASE_DIR / "trained_models"

    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    # Auth & RBAC configuration (override via environment variables in production)
    auth_secret: str = "dev-only-insecure-secret-change-in-prod"
    admin_username: str = "admin"
    admin_password: str = "SentinexAdmin!2026"
    analyst_username: str = "analyst"
    analyst_password: str = "SentinexAnalyst!2026"
    token_ttl_seconds: int = 8 * 3600

    # Rate limiting (requests per minute per client IP)
    rate_limit_per_minute: int = 120
    sensitive_rate_limit_per_minute: int = 20

    min_history_for_profile: int = 5
    recent_window_count: int = 5
    medium_window_count: int = 25
    long_window_count: int = 120

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_db_url(cls, value: Any) -> str:
        return normalize_database_url(str(value))

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                import json

                return [str(v).strip() for v in json.loads(stripped) if str(v).strip()]
            return [item.strip().rstrip("/") for item in stripped.split(",") if item.strip()]
        return [str(v).strip().rstrip("/") for v in value]

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"


settings = Settings()
settings.datasets_dir.mkdir(parents=True, exist_ok=True)
settings.trained_models_dir.mkdir(parents=True, exist_ok=True)
