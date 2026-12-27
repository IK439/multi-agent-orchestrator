import pytest
from pydantic import ValidationError

from orchestrator.models import AgentRole, TaskDefinition, TaskStatus
from orchestrator.plans import ExecutionPlan
from orchestrator.requests import OrchestrationRequest


def test_agent_roles() -> None:
    assert {role.value for role in AgentRole} == {
        "router",
        "planner",
        "researcher",
        "analyst",
        "writer",
        "critic",
    }


def test_task_statuses() -> None:
    assert {status.value for status in TaskStatus} == {
        "pending",
        "running",
        "completed",
        "failed",
        "cancelled",
        "blocked",
    }


def test_valid_task_definition() -> None:
    task = TaskDefinition(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        description="Analyse supplied evidence.",
    )

    assert task.task_id == "task-1"
    assert task.role == AgentRole.RESEARCHER
    assert task.dependencies == ()


def test_task_with_dependencies() -> None:
    task = TaskDefinition(
        task_id="task-2",
        role=AgentRole.ANALYST,
        description="Evaluate research findings.",
        dependencies=("task-1",),
    )

    assert task.dependencies == ("task-1",)


@pytest.mark.parametrize("task_id", ["", " ", "a" * 101])
def test_invalid_task_id(task_id: str) -> None:
    with pytest.raises(ValidationError):
        TaskDefinition(
            task_id=task_id,
            role=AgentRole.RESEARCHER,
            description="Research evidence.",
        )


@pytest.mark.parametrize("description", ["", " ", "a" * 10_001])
def test_invalid_task_description(description: str) -> None:
    with pytest.raises(ValidationError):
        TaskDefinition(
            task_id="task-1",
            role=AgentRole.RESEARCHER,
            description=description,
        )


def test_excessive_task_dependencies() -> None:
    with pytest.raises(ValidationError):
        TaskDefinition(
            task_id="task-1",
            role=AgentRole.RESEARCHER,
            description="Research evidence.",
            dependencies=tuple(str(index) for index in range(51)),
        )


def test_task_definition_is_immutable() -> None:
    task = TaskDefinition(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        description="Research evidence.",
    )

    with pytest.raises(ValidationError):
        task.task_id = "modified"


def test_task_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TaskDefinition.model_validate(
            {
                "task_id": "task-1",
                "role": AgentRole.RESEARCHER,
                "description": "Research evidence.",
                "unexpected": True,
            }
        )


def test_valid_orchestration_request() -> None:
    request = OrchestrationRequest(
        objective="Compare AI providers.",
        evidence=("Provider A has lower latency.",),
    )

    assert request.objective == "Compare AI providers."
    assert len(request.evidence) == 1


def test_request_without_evidence() -> None:
    request = OrchestrationRequest(objective="Explain orchestration.")

    assert request.evidence == ()


@pytest.mark.parametrize("objective", ["", " ", "a" * 10_001])
def test_invalid_request_objective(objective: str) -> None:
    with pytest.raises(ValidationError):
        OrchestrationRequest(objective=objective)


def test_excessive_evidence_entries() -> None:
    with pytest.raises(ValidationError):
        OrchestrationRequest(
            objective="Analyse evidence.",
            evidence=("Evidence",) * 21,
        )


def test_request_is_immutable() -> None:
    request = OrchestrationRequest(objective="Analyse evidence.")

    with pytest.raises(ValidationError):
        request.objective = "Modified objective."


def test_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        OrchestrationRequest.model_validate(
            {
                "objective": "Analyse evidence.",
                "unexpected": True,
            }
        )


def test_valid_execution_plan() -> None:
    task = TaskDefinition(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        description="Research evidence.",
    )

    plan = ExecutionPlan(
        objective="Analyse evidence.",
        tasks=(task,),
    )

    assert plan.tasks == (task,)


def test_empty_execution_plan() -> None:
    with pytest.raises(ValidationError):
        ExecutionPlan(
            objective="Analyse evidence.",
            tasks=(),
        )


def test_excessive_execution_plan_tasks() -> None:
    task = TaskDefinition(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        description="Research evidence.",
    )

    with pytest.raises(ValidationError):
        ExecutionPlan(
            objective="Analyse evidence.",
            tasks=(task,) * 101,
        )


def test_execution_plan_is_immutable() -> None:
    task = TaskDefinition(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        description="Research evidence.",
    )

    plan = ExecutionPlan(
        objective="Analyse evidence.",
        tasks=(task,),
    )

    with pytest.raises(ValidationError):
        plan.tasks = ()
