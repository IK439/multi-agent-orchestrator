from pydantic import BaseModel, ConfigDict, Field

from orchestrator.models import AgentRole, TaskStatus


class TokenUsage(BaseModel):
    """Represent token consumption reported by an AI provider."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """Calculate combined input and output token consumption."""
        return self.input_tokens + self.output_tokens


class TaskResult(BaseModel):
    """Represent the outcome of an orchestration task."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    task_id: str = Field(min_length=1, max_length=100)
    role: AgentRole
    status: TaskStatus

    output: str | None = Field(default=None, max_length=100_000)
    error: str | None = Field(default=None, max_length=1_000)

    usage: TokenUsage = Field(default_factory=TokenUsage)

    duration_seconds: float = Field(ge=0, allow_inf_nan=False)
    attempts: int = Field(default=0, ge=0)
