from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.models import AgentRole


class ExecutionStrategy(StrEnum):
    """Define the supported orchestration strategies."""

    DIRECT = "direct"
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    EVALUATOR_OPTIMISER = "evaluator_optimiser"


class RoutingDecision(BaseModel):
    """Represent a structured routing decision."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    strategy: ExecutionStrategy
    selected_role: AgentRole | None = None
    reasoning: str = Field(min_length=1, max_length=2000)
