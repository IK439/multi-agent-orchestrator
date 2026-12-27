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
from orchestrator.tracking import track_execution


class StubAgent(Agent):
    """Provide controlled agent behaviour for budget tests."""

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

    async def execute(self, request: AgentRequest) -> AgentResponse:
        return cast(
            AgentResponse,
            await self.execution_mock(request),
        )


def make_executor(
    settings: Settings,
) -> tuple[TaskExecutor, StubAgent]:
    agent = StubAgent()
    registry = AgentRegistry()
    registry.register(agent)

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
    )


@pytest.mark.asyncio
async def test_successful_execution_records_budget_usage() -> None:
    settings = Settings()
    executor, _ = make_executor(settings)

    with track_execution(settings) as budget:
        result = await executor.execute(make_task(), make_request())

        assert result.status == TaskStatus.COMPLETED
        assert budget.provider_calls == 1
        assert budget.usage == result.usage
        assert budget.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_exhausted_budget_prevents_execution() -> None:
    settings = Settings(max_provider_calls=1)
    executor, agent = make_executor(settings)

    with track_execution(settings) as budget:
        budget.reserve_call()

        result = await executor.execute(make_task(), make_request())

        assert result.status == TaskStatus.FAILED
        assert result.error == "Execution budget exhausted."
        assert result.attempts == 0
        assert budget.provider_calls == 1
        assert budget.admission_denied is True

    agent.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_retry_consumes_additional_budget() -> None:
    settings = Settings(max_provider_calls=2)
    executor, agent = make_executor(settings)

    agent.execution_mock.side_effect = [
        TransientProviderError(
            "Temporary failure.",
            usage=TokenUsage(input_tokens=20, output_tokens=5),
        ),
        agent.execution_mock.return_value,
    ]

    with (
        track_execution(settings) as budget,
        patch(
            "orchestrator.executor.calculate_retry_delay",
            return_value=0.0,
        ),
    ):
        result = await executor.execute(make_task(), make_request())

        assert result.status == TaskStatus.COMPLETED
        assert result.attempts == 2
        assert budget.provider_calls == 2
        assert budget.usage.total_tokens == 175
        assert budget.usage == result.usage
        assert budget.exhausted is True
        assert budget.admission_denied is False


@pytest.mark.asyncio
async def test_retry_cannot_exceed_call_budget() -> None:
    settings = Settings(max_provider_calls=1)
    executor, agent = make_executor(settings)

    agent.execution_mock.side_effect = TransientProviderError(
        "Temporary failure.",
        usage=TokenUsage(input_tokens=20),
    )

    with (
        track_execution(settings) as budget,
        patch(
            "orchestrator.executor.calculate_retry_delay",
            return_value=0.0,
        ),
    ):
        result = await executor.execute(make_task(), make_request())

        assert result.status == TaskStatus.FAILED
        assert result.error == "Execution budget exhausted."
        assert result.attempts == 1
        assert budget.provider_calls == 1
        assert budget.usage.total_tokens == 20
        assert budget.admission_denied is True

    agent.execution_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_provider_usage_is_recorded() -> None:
    settings = Settings()
    executor, agent = make_executor(settings)

    agent.execution_mock.side_effect = PermanentProviderError(
        "Provider failure.",
        usage=TokenUsage(input_tokens=30, output_tokens=10),
    )

    with track_execution(settings) as budget:
        result = await executor.execute(make_task(), make_request())

        assert result.status == TaskStatus.FAILED
        assert budget.provider_calls == 1
        assert budget.usage.total_tokens == 40
        assert budget.usage == result.usage


@pytest.mark.asyncio
async def test_unreported_usage_remains_unknown() -> None:
    settings = Settings()
    executor, agent = make_executor(settings)

    agent.execution_mock.side_effect = PermanentProviderError("Provider failure.")

    with track_execution(settings) as budget:
        result = await executor.execute(make_task(), make_request())

        assert result.status == TaskStatus.FAILED
        assert budget.provider_calls == 1
        assert budget.usage.total_tokens == 0


@pytest.mark.asyncio
async def test_token_exhaustion_prevents_next_task() -> None:
    settings = Settings(max_total_tokens=100)
    executor, agent = make_executor(settings)

    with track_execution(settings) as budget:
        first = await executor.execute(make_task(), make_request())
        second = await executor.execute(make_task(), make_request())

        assert first.status == TaskStatus.COMPLETED
        assert second.status == TaskStatus.FAILED
        assert second.attempts == 0
        assert budget.provider_calls == 1
        assert budget.usage.total_tokens == 150
        assert budget.admission_denied is True

    agent.execution_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_attempts_respect_shared_budget() -> None:
    settings = Settings(max_provider_calls=1)
    executor, agent = make_executor(settings)

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_agent(request: AgentRequest) -> AgentResponse:
        started.set()
        await release.wait()

        return AgentResponse(
            content="Research completed.",
            usage=TokenUsage(input_tokens=100, output_tokens=50),
            provider="test",
            model="test-model",
        )

    agent.execution_mock.side_effect = slow_agent

    with track_execution(settings) as budget:
        first = asyncio.create_task(executor.execute(make_task(), make_request()))

        try:
            await asyncio.wait_for(started.wait(), timeout=1.0)

            second = await executor.execute(
                make_task(),
                make_request(),
            )

            assert second.status == TaskStatus.FAILED
            assert second.attempts == 0
            assert budget.provider_calls == 1
            assert budget.admission_denied is True

        finally:
            release.set()
            completed = await asyncio.wait_for(first, timeout=1.0)

        assert completed.status == TaskStatus.COMPLETED
        assert budget.usage.total_tokens == 150

    agent.execution_mock.assert_awaited_once()
