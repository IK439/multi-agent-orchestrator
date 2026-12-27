from pydantic import BaseModel, ConfigDict, Field

from orchestrator.models import AgentRole


class AgentDefinition(BaseModel):
    """Define the configuration of a specialised AI agent."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    role: AgentRole

    instructions: str = Field(min_length=1, max_length=20_000)

    provider: str = Field(
        min_length=1,
        max_length=100,
    )

    model: str = Field(
        min_length=1,
        max_length=200,
    )

    max_output_tokens: int = Field(
        ge=1,
        le=32_768,
    )
