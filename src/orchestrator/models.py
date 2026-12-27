from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AgentRole(StrEnum):
    """Define the supported agent responsibilities."""

    ROUTER = "router"
    PLANNER = "planner"
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    WRITER = "writer"
    CRITIC = "critic"


class TaskStatus(StrEnum):
    """Define the possible states of an orchestration task."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"


class TaskDefinition(BaseModel):
    """Represent an immutable unit of work assigned to an agent"""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    task_id: str = Field(min_length=1, max_length=100)

    role: AgentRole

    description: str = Field(min_length=1, max_length=10_000)

    dependencies: tuple[str, ...] = Field(default=(), max_length=50)
