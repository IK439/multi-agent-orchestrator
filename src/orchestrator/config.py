from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Define validated operational limits for the orchestration engine."""

    # Namespace environment variables to avoid configuration collisions.
    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_", frozen=True, extra="forbid", validate_default=True
    )

    max_tasks: int = Field(default=20, ge=1, le=100)
    max_concurrency: int = Field(default=4, ge=1, le=20)
    max_revisions: int = Field(default=2, ge=0, le=5)

    task_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    execution_timeout_seconds: float = Field(default=120.0, gt=0, le=600)

    max_retries: int = Field(default=2, ge=0, le=5)
    max_provider_calls: int = Field(default=30, ge=1, le=200)
    max_total_tokens: int = Field(default=50_000, ge=1, le=500_000)
