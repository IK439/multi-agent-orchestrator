from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.results import TaskResult, TokenUsage


class ExecutionStatus(StrEnum):
    """Define the possible outcomes of an orchestration execution."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class ExecutionResult(BaseModel):
    """Represent the consolidated outcome of an orchestration execution."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    execution_id: str = Field(min_length=1, max_length=100)
    status: ExecutionStatus

    final_output: str | None = Field(default=None, max_length=100_000)

    # KEEP: Allow 100 planned tasks, five revisions and six evaluations.
    task_results: tuple[TaskResult, ...] = Field(
        default=(),
        max_length=111,
    )

    usage: TokenUsage = Field(default_factory=TokenUsage)
    provider_calls: int = Field(default=0, ge=0)

    budget_exhausted: bool = False
    budget_admission_denied: bool = False

    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
