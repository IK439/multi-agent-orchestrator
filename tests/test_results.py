import pytest
from pydantic import ValidationError

from orchestrator.execution import ExecutionResult, ExecutionStatus
from orchestrator.models import AgentRole, TaskStatus
from orchestrator.results import TaskResult, TokenUsage


def test_default_token_usage() -> None:
    usage = TokenUsage()

    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 0


def test_total_token_calculation() -> None:
    usage = TokenUsage(input_tokens=100, output_tokens=50)

    assert usage.total_tokens == 150


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_negative_token_usage(field: str) -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate({field: -1})


def test_token_usage_is_immutable() -> None:
    usage = TokenUsage(input_tokens=100)

    with pytest.raises(ValidationError):
        usage.input_tokens = 200


def test_token_usage_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate({"unexpected": True})


def test_token_usage_rejects_string_values() -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate({"input_tokens": "100"})


def test_successful_task_result() -> None:
    result = TaskResult(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.COMPLETED,
        output="Research completed.",
        usage=TokenUsage(input_tokens=100, output_tokens=50),
        duration_seconds=1.5,
        attempts=1,
    )

    assert result.status == TaskStatus.COMPLETED
    assert result.output == "Research completed."
    assert result.error is None
    assert result.usage.total_tokens == 150
    assert result.duration_seconds == 1.5
    assert result.attempts == 1


def test_failed_task_result() -> None:
    result = TaskResult(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.FAILED,
        error="Provider unavailable.",
        duration_seconds=2.0,
        attempts=3,
    )

    assert result.status == TaskStatus.FAILED
    assert result.output is None
    assert result.error == "Provider unavailable."
    assert result.attempts == 3


def test_task_result_defaults() -> None:
    result = TaskResult(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.PENDING,
        duration_seconds=0.0,
    )

    assert result.output is None
    assert result.error is None
    assert result.usage.total_tokens == 0
    assert result.attempts == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task_id", ""),
        ("task_id", "a" * 101),
        ("output", "a" * 100_001),
        ("error", "a" * 1_001),
        ("duration_seconds", -1.0),
        ("duration_seconds", float("inf")),
        ("duration_seconds", float("-inf")),
        ("duration_seconds", float("nan")),
        ("attempts", -1),
    ],
)
def test_invalid_task_result(field: str, value: object) -> None:
    data: dict[str, object] = {
        "task_id": "task-1",
        "role": AgentRole.RESEARCHER,
        "status": TaskStatus.COMPLETED,
        "duration_seconds": 1.0,
    }

    data[field] = value

    with pytest.raises(ValidationError):
        TaskResult.model_validate(data)


def test_task_result_is_immutable() -> None:
    result = TaskResult(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.COMPLETED,
        duration_seconds=1.0,
    )

    with pytest.raises(ValidationError):
        result.status = TaskStatus.FAILED


def test_execution_statuses() -> None:
    assert {status.value for status in ExecutionStatus} == {
        "completed",
        "partial",
        "failed",
        "cancelled",
        "timed_out",
    }


def test_successful_execution_result() -> None:
    task = TaskResult(
        task_id="task-1",
        role=AgentRole.WRITER,
        status=TaskStatus.COMPLETED,
        output="Final answer.",
        duration_seconds=1.0,
    )

    result = ExecutionResult(
        execution_id="execution-1",
        status=ExecutionStatus.COMPLETED,
        final_output="Final answer.",
        task_results=(task,),
        usage=TokenUsage(input_tokens=200, output_tokens=100),
        provider_calls=2,
        duration_seconds=3.0,
    )

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final answer."
    assert result.task_results == (task,)
    assert result.usage.total_tokens == 300
    assert result.provider_calls == 2
    assert result.duration_seconds == 3.0


def test_execution_result_defaults() -> None:
    result = ExecutionResult(
        execution_id="execution-1",
        status=ExecutionStatus.FAILED,
        duration_seconds=0.0,
    )

    assert result.final_output is None
    assert result.task_results == ()
    assert result.usage.total_tokens == 0
    assert result.provider_calls == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("execution_id", ""),
        ("execution_id", "a" * 101),
        ("final_output", "a" * 100_001),
        ("provider_calls", -1),
        ("duration_seconds", -1.0),
        ("duration_seconds", float("inf")),
        ("duration_seconds", float("-inf")),
        ("duration_seconds", float("nan")),
    ],
)
def test_invalid_execution_result(field: str, value: object) -> None:
    data: dict[str, object] = {
        "execution_id": "execution-1",
        "status": ExecutionStatus.COMPLETED,
        "duration_seconds": 1.0,
    }

    data[field] = value

    with pytest.raises(ValidationError):
        ExecutionResult.model_validate(data)


def test_execution_result_is_immutable() -> None:
    result = ExecutionResult(
        execution_id="execution-1",
        status=ExecutionStatus.COMPLETED,
        duration_seconds=1.0,
    )

    with pytest.raises(ValidationError):
        result.status = ExecutionStatus.FAILED


def test_excessive_execution_task_results() -> None:
    task = TaskResult(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.COMPLETED,
        duration_seconds=1.0,
    )

    with pytest.raises(ValidationError):
        ExecutionResult(
            execution_id="execution-1",
            status=ExecutionStatus.COMPLETED,
            task_results=(task,) * 112,
            duration_seconds=1.0,
        )


def test_maximum_execution_task_results() -> None:
    task = TaskResult(
        task_id="task-1",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.COMPLETED,
        duration_seconds=1.0,
    )

    result = ExecutionResult(
        execution_id="execution-1",
        status=ExecutionStatus.COMPLETED,
        task_results=(task,) * 111,
        duration_seconds=1.0,
    )

    assert len(result.task_results) == 111
