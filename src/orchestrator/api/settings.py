from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class APISettings(BaseSettings):
    """Define validated configuration for the http interface."""

    model_config = SettingsConfigDict(
        env_prefix="ORCHESTRATOR_API_",
        frozen=True,
        extra="forbid",
        validate_default=True,
        hide_input_in_errors=True,
        str_strip_whitespace=True,
    )

    api_key: SecretStr = Field(
        min_length=32,
        max_length=128,
    )

    provider: Literal["openai", "anthropic"]

    model: str = Field(min_length=1, max_length=200)

    max_request_bytes: int = Field(
        default=256_000,
        ge=1024,
        le=1_000_000,
    )

    max_concurrent_executions: int = Field(
        default=2,
        ge=1,
        le=20,
    )

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        """Ensure the API key contains permitted characters."""

        secret = value.get_secret_value()

        if not all(
            character.isascii() and (character.isalnum() or character in "-_")
            for character in secret
        ):
            raise ValueError("API key contains unsupported characters.")

        return value
