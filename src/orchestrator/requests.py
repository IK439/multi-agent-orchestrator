from pydantic import BaseModel, ConfigDict, Field


class OrchestrationRequest(BaseModel):
    """Represent a validated request for orchestration."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    objective: str = Field(min_length=1, max_length=10_000)

    evidence: tuple[str, ...] = Field(default=(), max_length=20)
