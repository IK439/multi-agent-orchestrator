from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from orchestrator.context import validate_context
from orchestrator.models import TaskDefinition
from orchestrator.results import TokenUsage


class AgentRequest(BaseModel):
    """Represent the information supplied to an agent."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    task: TaskDefinition

    objective: str = Field(min_length=1, max_length=10_000)

    evidence: tuple[str, ...] = Field(
        default=(),
        max_length=20,
    )

    dependency_outputs: tuple[str, ...] = Field(
        default=(),
        max_length=50,
    )

    @model_validator(mode="after")
    def enforce_context_limits(self) -> Self:
        """Validate the combined request context."""

        validate_context(
            objective=self.objective,
            description=self.task.description,
            evidence=self.evidence,
            dependency_outputs=self.dependency_outputs,
        )

        return self


class AgentResponse(BaseModel):
    """Represent the normalised output produced by an agent."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
    )

    content: str = Field(
        min_length=1,
        max_length=100_000,
    )

    usage: TokenUsage

    provider: str = Field(
        min_length=1,
        max_length=100,
    )

    model: str = Field(
        min_length=1,
        max_length=200,
    )
