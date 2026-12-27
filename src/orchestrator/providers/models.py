from pydantic import BaseModel, ConfigDict, Field

from orchestrator.results import TokenUsage


class ProviderRequest(BaseModel):
    """Represent a provider-independent AI generation request."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    model: str = Field(min_length=1, max_length=200)
    system_prompt: str = Field(min_length=1, max_length=50_000)
    user_prompt: str = Field(min_length=1, max_length=100_000)
    max_output_tokens: int = Field(ge=1, le=32_768)


class ProviderResponse(BaseModel):
    """Represent a normalised AI provider response."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    provider: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=100_000)
    usage: TokenUsage
