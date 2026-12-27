import asyncio
from typing import cast
from unittest.mock import AsyncMock, patch

import pytest

from orchestrator.agents.base import Agent
from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.agents.registry import AgentRegistry
from orchestrator.config import Settings
from orchestrator.exceptions import (
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole, TaskDefinition, TaskStatus
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TokenUsage


class StubAgent(Agent):
    """Provide a controllable specialist agent."""

    def __init__(self) -> None:
        self.execution_mock = AsyncMock(
            return_value=AgentResponse(
                content="Research completed.",
                usage=TokenUsage(
                    input_tokens=100,
                    output_tokens=50,
                ),
                provider="test",
                model="test-model",
            )
        )

    @property
    def role(self) -> AgentRole:
        return AgentRole.RESEARCHER

    async def execute(
        self,
        request: AgentRequest,
    ) -> AgentResponse:
        return cast(
            AgentResponse,
            await self.execution_mock(request),
        )


def make_executor(
    max_retries: int = 2,
    timeout: float = 30.0,
) -> tuple[TaskExecutor, StubAgent]:
    agent = StubAgent()
    registry = AgentRegistry()
    registry.register(agent)

    settings = Settings(
        max_retries=max_retries,
        task_timeout_seconds=timeout,
    )

    return TaskExecutor(registry, settings), agent


def make_task() -> TaskDefinition:
    return TaskDefinition(
        task_id="research",
        role=AgentRole.RESEARCHER,
        description="Research supplied evidence.",
    )


def make_request() -> OrchestrationRequest:
    return OrchestrationRequest(
        objective="Analyse supplied evidence.",
        evidence=("Evidence one.", "Evidence two."),
    )


@pytest.mark.asyncio
async def test_successful_task_execution() -> None:
    executor, agent = make_executor()

    result = await executor.execute(make_task(), make_request())

    assert result.task_id == "research"
    assert result.role == AgentRole.RESEARCHER
    assert result.status == TaskStatus.COMPLETED
    assert result.output == "Research completed."
    assert result.error is None
    assert result.attempts == 1

    agent.execution_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_token_usage_preserved() -> None:
    executor, _ = make_executor()

    result = await executor.execute(make_task(), make_request())

    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50
    assert result.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_execution_duration_recorded() -> None:
    executor, _ = make_executor()

    result = await executor.execute(make_task(), make_request())

    assert result.duration_seconds >= 0


@pytest.mark.asyncio
async def test_agent_receives_original_request() -> None:
    executor, agent = make_executor()
    task = make_task()
    request = make_request()

    await executor.execute(task, request)

    agent.execution_mock.assert_awaited_once_with(
        AgentRequest(
            task=task,
            objective=request.objective,
            evidence=request.evidence,
            dependency_outputs=(),
        )
    )


@pytest.mark.asyncio
async def test_dependency_outputs_forwarded() -> None:
    executor, agent = make_executor()
    task = make_task()
    request = make_request()
    outputs = ("First output.", "Second output.")

    await executor.execute(
        task,
        request,
        dependency_outputs=outputs,
    )

    agent.execution_mock.assert_awaited_once_with(
        AgentRequest(
            task=task,
            objective=request.objective,
            evidence=request.evidence,
            dependency_outputs=outputs,
        )
    )


@pytest.mark.asyncio
async def test_missing_agent_returns_failed_result() -> None:
    executor = TaskExecutor(AgentRegistry(), Settings())

    result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.FAILED
    assert result.attempts == 0
    assert result.output is None
    assert result.error == "Task execution failed."


@pytest.mark.asyncio
async def test_permanent_provider_failure_is_not_retried() -> None:
    executor, agent = make_executor()

    agent.execution_mock.side_effect = PermanentProviderError(
        "Confidential provider details.",
        usage=TokenUsage(input_tokens=20, output_tokens=5),
    )

    result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.FAILED
    assert result.error == "Task execution failed."
    assert result.attempts == 1
    assert result.usage.total_tokens == 25

    agent.execution_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_oversized_evidence_prevents_agent_execution() -> None:
    executor, agent = make_executor()

    request = OrchestrationRequest(
        objective="Research.",
        evidence=("x" * 20_001,),
    )

    result = await executor.execute(make_task(), request)

    assert result.status == TaskStatus.FAILED
    assert result.attempts == 0

    agent.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_oversized_dependency_prevents_agent_execution() -> None:
    executor, agent = make_executor()

    result = await executor.execute(
        make_task(),
        make_request(),
        dependency_outputs=("x" * 80_000,),
    )

    assert result.status == TaskStatus.FAILED
    assert result.attempts == 0

    agent.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_transient_failure_recovers() -> None:
    executor, agent = make_executor()

    agent.execution_mock.side_effect = [
        TransientProviderError(
            "Temporary failure.",
            usage=TokenUsage(input_tokens=20, output_tokens=5),
        ),
        agent.execution_mock.return_value,
    ]

    with patch(
        "orchestrator.executor.calculate_retry_delay",
        return_value=0.0,
    ) as delay:
        result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.COMPLETED
    assert result.attempts == 2
    assert result.usage.input_tokens == 120
    assert result.usage.output_tokens == 55

    delay.assert_called_once_with(1)


@pytest.mark.parametrize("limit", [0, 1, 2, 5])
@pytest.mark.asyncio
async def test_retry_limit_enforced(limit: int) -> None:
    executor, agent = make_executor(max_retries=limit)

    agent.execution_mock.side_effect = TransientProviderError("Provider unavailable.")

    with patch(
        "orchestrator.executor.calculate_retry_delay",
        return_value=0.0,
    ) as delay:
        result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.FAILED
    assert result.attempts == limit + 1
    assert agent.execution_mock.await_count == limit + 1
    assert delay.call_count == limit


@pytest.mark.asyncio
async def test_failed_attempt_usage_accumulates() -> None:
    executor, agent = make_executor(max_retries=2)

    agent.execution_mock.side_effect = TransientProviderError(
        "Provider unavailable.",
        usage=TokenUsage(input_tokens=10, output_tokens=5),
    )

    with patch(
        "orchestrator.executor.calculate_retry_delay",
        return_value=0.0,
    ):
        result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.FAILED
    assert result.attempts == 3
    assert result.usage.input_tokens == 30
    assert result.usage.output_tokens == 15


@pytest.mark.asyncio
async def test_task_timeout() -> None:
    executor, agent = make_executor(timeout=0.01)
    cancelled = asyncio.Event()

    async def slow_agent(request: AgentRequest) -> AgentResponse:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

        raise AssertionError("Timed-out agent continued executing.")

    agent.execution_mock.side_effect = slow_agent

    result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.FAILED
    assert result.error == "Task execution timed out."
    assert result.attempts == 1
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_timeout_includes_retry_delay() -> None:
    executor, agent = make_executor(timeout=0.01)

    agent.execution_mock.side_effect = TransientProviderError(
        "Temporary failure.",
        usage=TokenUsage(input_tokens=10),
    )

    with patch(
        "orchestrator.executor.calculate_retry_delay",
        return_value=10.0,
    ):
        result = await executor.execute(make_task(), make_request())

    assert result.status == TaskStatus.FAILED
    assert result.error == "Task execution timed out."
    assert result.attempts == 1
    assert result.usage.input_tokens == 10


@pytest.mark.asyncio
async def test_external_cancellation_propagates() -> None:
    executor, agent = make_executor()

    started = asyncio.Event()
    stopped = asyncio.Event()

    async def slow_agent(request: AgentRequest) -> AgentResponse:
        started.set()

        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

        raise AssertionError("Cancelled agent continued executing.")

    agent.execution_mock.side_effect = slow_agent

    execution = asyncio.create_task(executor.execute(make_task(), make_request()))

    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)
    finally:
        execution.cancel()

        with pytest.raises(asyncio.CancelledError):
            await execution

    assert stopped.is_set()


@pytest.mark.asyncio
async def test_unexpected_exception_propagates() -> None:
    executor, agent = make_executor()

    agent.execution_mock.side_effect = RuntimeError("Programming defect.")

    with pytest.raises(RuntimeError, match=r"Programming defect\."):
        await executor.execute(make_task(), make_request())

    agent.execution_mock.assert_awaited_once()
