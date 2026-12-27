import asyncio
import json
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest

from orchestrator.agents.base import Agent
from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.agents.registry import AgentRegistry
from orchestrator.config import Settings
from orchestrator.engine import OrchestrationEngine
from orchestrator.exceptions import (
    OrchestrationError,
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.execution import ExecutionStatus
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole, TaskStatus
from orchestrator.planning import PlanningService
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult, TokenUsage
from orchestrator.revision import RevisionService
from orchestrator.routing import ExecutionStrategy
from orchestrator.scheduler import TaskScheduler


class StubAgent(Agent):
    """Simulate an agent without external provider calls."""

    def __init__(
        self,
        role: AgentRole,
        content: str,
    ) -> None:
        self._role = role
        self._content = content
        self.requests: list[AgentRequest] = []

    @property
    def role(self) -> AgentRole:
        return self._role

    async def execute(
        self,
        request: AgentRequest,
    ) -> AgentResponse:
        self.requests.append(request)

        await asyncio.sleep(0)

        return AgentResponse(
            content=self._content,
            usage=TokenUsage(
                input_tokens=100,
                output_tokens=50,
            ),
            provider="test",
            model="test-model",
        )


def make_engine(
    strategy: ExecutionStrategy = ExecutionStrategy.DIRECT,
    router_content: str | None = None,
    planner_content: str | None = None,
    critic_content: str | None = None,
    max_revisions: int = 2,
    execution_timeout: float = 120.0,
    max_provider_calls: int = 30,
    max_total_tokens: int = 50_000,
) -> tuple[
    OrchestrationEngine,
    dict[AgentRole, StubAgent],
]:
    if router_content is None:
        router_content = json.dumps(
            {
                "strategy": strategy.value,
                "selected_role": ("writer" if strategy == ExecutionStrategy.DIRECT else None),
                "reasoning": "Suitable execution strategy.",
            }
        )

    if planner_content is None:
        planner_content = json.dumps(
            {
                "tasks": [
                    {
                        "task_id": "research",
                        "role": "researcher",
                        "description": "Research evidence.",
                        "dependencies": [],
                    },
                    {
                        "task_id": "analyse",
                        "role": "analyst",
                        "description": "Analyse evidence.",
                        "dependencies": (
                            [] if strategy == ExecutionStrategy.PARALLEL else ["research"]
                        ),
                    },
                    {
                        "task_id": "write",
                        "role": "writer",
                        "description": "Produce final response.",
                        "dependencies": (
                            ["research", "analyse"]
                            if strategy == ExecutionStrategy.PARALLEL
                            else ["analyse"]
                        ),
                    },
                ]
            }
        )

    if critic_content is None:
        critic_content = json.dumps(
            {
                "approved": True,
                "score": 95,
                "feedback": "Output satisfies the objective.",
            }
        )

    agents = {
        AgentRole.ROUTER: StubAgent(
            AgentRole.ROUTER,
            router_content,
        ),
        AgentRole.PLANNER: StubAgent(
            AgentRole.PLANNER,
            planner_content,
        ),
        AgentRole.RESEARCHER: StubAgent(
            AgentRole.RESEARCHER,
            "Research output.",
        ),
        AgentRole.ANALYST: StubAgent(
            AgentRole.ANALYST,
            "Analysis output.",
        ),
        AgentRole.WRITER: StubAgent(
            AgentRole.WRITER,
            "Final response.",
        ),
        AgentRole.CRITIC: StubAgent(
            AgentRole.CRITIC,
            critic_content,
        ),
    }

    registry = AgentRegistry()

    for agent in agents.values():
        registry.register(agent)

    settings = Settings(
        max_revisions=max_revisions,
        execution_timeout_seconds=execution_timeout,
        max_provider_calls=max_provider_calls,
        max_total_tokens=max_total_tokens,
    )

    planning = PlanningService(registry, settings)
    executor = TaskExecutor(registry, settings)
    scheduler = TaskScheduler(executor, settings)

    revision = RevisionService(executor, settings)

    return OrchestrationEngine(
        planning,
        scheduler,
        revision,
        settings,
    ), agents


def make_request() -> OrchestrationRequest:
    return OrchestrationRequest(
        objective="Analyse supplied evidence.",
        evidence=("Evidence one.", "Evidence two."),
    )


@pytest.mark.asyncio
async def test_direct_execution() -> None:
    engine, agents = make_engine()

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final response."
    assert len(result.task_results) == 1
    assert result.task_results[0].role == AgentRole.WRITER
    assert result.task_results[0].status == TaskStatus.COMPLETED

    assert len(agents[AgentRole.ROUTER].requests) == 1
    assert len(agents[AgentRole.WRITER].requests) == 1
    assert agents[AgentRole.PLANNER].requests == []
    assert agents[AgentRole.RESEARCHER].requests == []
    assert agents[AgentRole.ANALYST].requests == []


@pytest.mark.asyncio
async def test_sequential_execution() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final response."

    assert tuple(task.task_id for task in result.task_results) == (
        "research",
        "analyse",
        "write",
    )

    for role, agent in agents.items():
        expected = 0 if role == AgentRole.CRITIC else 1
        assert len(agent.requests) == expected


@pytest.mark.asyncio
async def test_parallel_execution() -> None:
    planner_content = json.dumps(
        {
            "tasks": [
                {
                    "task_id": "research",
                    "role": "researcher",
                    "description": "Extract facts.",
                    "dependencies": [],
                },
                {
                    "task_id": "analyse",
                    "role": "analyst",
                    "description": "Identify risks.",
                    "dependencies": [],
                },
                {
                    "task_id": "write",
                    "role": "writer",
                    "description": "Combine findings.",
                    "dependencies": ["research", "analyse"],
                },
            ]
        }
    )

    engine, agents = make_engine(
        ExecutionStrategy.PARALLEL,
        planner_content=planner_content,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final response."
    assert len(result.task_results) == 3

    writer_request = agents[AgentRole.WRITER].requests[0]

    assert writer_request.dependency_outputs == (
        "Research output.",
        "Analysis output.",
    )


@pytest.mark.asyncio
async def test_sequential_dependency_outputs() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
    )

    await engine.execute(make_request())

    assert agents[AgentRole.RESEARCHER].requests[0].dependency_outputs == ()

    assert agents[AgentRole.ANALYST].requests[0].dependency_outputs == ("Research output.",)

    assert agents[AgentRole.WRITER].requests[0].dependency_outputs == ("Analysis output.",)


@pytest.mark.asyncio
async def test_original_objective_and_evidence_preserved() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
    )

    request = make_request()

    await engine.execute(request)

    for agent in agents.values():
        for supplied in agent.requests:
            assert supplied.objective == request.objective
            assert supplied.evidence == request.evidence


@pytest.mark.asyncio
async def test_direct_task_usage_aggregation() -> None:
    engine, _ = make_engine()

    result = await engine.execute(make_request())

    assert result.usage.input_tokens == 200
    assert result.usage.output_tokens == 100
    assert result.usage.total_tokens == 300


@pytest.mark.asyncio
async def test_multiple_task_usage_aggregation() -> None:
    engine, _ = make_engine(
        ExecutionStrategy.SEQUENTIAL,
    )

    result = await engine.execute(make_request())

    assert result.usage.input_tokens == 500
    assert result.usage.output_tokens == 250
    assert result.usage.total_tokens == 750


@pytest.mark.asyncio
async def test_direct_provider_call_count() -> None:
    engine, _ = make_engine()

    result = await engine.execute(make_request())

    assert result.provider_calls == 2


@pytest.mark.asyncio
async def test_planned_provider_call_count() -> None:
    engine, _ = make_engine(
        ExecutionStrategy.SEQUENTIAL,
    )

    result = await engine.execute(make_request())

    assert result.provider_calls == 5


@pytest.mark.asyncio
async def test_execution_identifier_format() -> None:
    engine, _ = make_engine()

    result = await engine.execute(make_request())

    identifier = UUID(result.execution_id)

    assert identifier.version == 4


@pytest.mark.asyncio
async def test_execution_duration_recorded() -> None:
    engine, _ = make_engine()

    result = await engine.execute(make_request())

    assert result.duration_seconds >= 0


@pytest.mark.asyncio
async def test_unique_execution_identifiers() -> None:
    engine, _ = make_engine()

    first = await engine.execute(make_request())
    second = await engine.execute(make_request())

    assert first.execution_id != second.execution_id


@pytest.mark.asyncio
async def test_invalid_routing_stops_execution() -> None:
    engine, agents = make_engine(
        router_content="Invalid JSON",
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.final_output is None
    assert result.task_results == ()

    assert len(agents[AgentRole.ROUTER].requests) == 1
    assert agents[AgentRole.PLANNER].requests == []
    assert agents[AgentRole.WRITER].requests == []


@pytest.mark.asyncio
async def test_invalid_plan_stops_execution() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
        planner_content="Invalid JSON",
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.final_output is None
    assert result.task_results == ()

    assert len(agents[AgentRole.ROUTER].requests) == 1
    assert len(agents[AgentRole.PLANNER].requests) == 1
    assert agents[AgentRole.RESEARCHER].requests == []
    assert agents[AgentRole.ANALYST].requests == []
    assert agents[AgentRole.WRITER].requests == []


@pytest.mark.asyncio
async def test_concurrent_orchestration_requests() -> None:
    engine, agents = make_engine(max_provider_calls=2)

    first_request = OrchestrationRequest(
        objective="First objective.",
        evidence=("First evidence.",),
    )

    second_request = OrchestrationRequest(
        objective="Second objective.",
        evidence=("Second evidence.",),
    )

    first, second = await asyncio.gather(
        engine.execute(first_request),
        engine.execute(second_request),
    )

    assert first.provider_calls == second.provider_calls == 2
    assert first.usage.total_tokens == second.usage.total_tokens == 300
    assert first.budget_exhausted is True
    assert second.budget_exhausted is True
    assert not first.budget_admission_denied
    assert not second.budget_admission_denied
    assert first.execution_id != second.execution_id
    assert first.status == ExecutionStatus.COMPLETED
    assert second.status == ExecutionStatus.COMPLETED

    writer_requests = agents[AgentRole.WRITER].requests

    assert len(writer_requests) == 2

    received = {request.objective: request.evidence for request in writer_requests}

    assert received == {
        "First objective.": ("First evidence.",),
        "Second objective.": ("Second evidence.",),
    }


@pytest.mark.asyncio
async def test_evaluator_optimiser_immediate_approval() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final response."
    assert len(result.task_results) == 4

    assert result.task_results[-1].role == AgentRole.CRITIC
    assert len(agents[AgentRole.CRITIC].requests) == 1
    assert len(agents[AgentRole.WRITER].requests) == 1

    assert result.usage.total_tokens == 900
    assert result.provider_calls == 6


@pytest.mark.asyncio
async def test_evaluator_optimiser_exhausts_revisions() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
        critic_content=json.dumps(
            {
                "approved": False,
                "score": 40,
                "feedback": "Improve accuracy.",
            }
        ),
        max_revisions=2,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.PARTIAL
    assert result.final_output == "Final response."

    assert len(agents[AgentRole.CRITIC].requests) == 3
    assert len(agents[AgentRole.WRITER].requests) == 3

    assert tuple(task.task_id for task in result.task_results) == (
        "research",
        "analyse",
        "write",
        "evaluation-0",
        "revision-1",
        "evaluation-1",
        "revision-2",
        "evaluation-2",
    )

    assert result.usage.total_tokens == 1500
    assert result.provider_calls == 10


@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.DIRECT,
        ExecutionStrategy.SEQUENTIAL,
        ExecutionStrategy.PARALLEL,
    ],
)
@pytest.mark.asyncio
async def test_other_strategies_bypass_critic(
    strategy: ExecutionStrategy,
) -> None:
    engine, agents = make_engine(strategy)

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED

    assert agents[AgentRole.CRITIC].requests == []


@pytest.mark.asyncio
async def test_invalid_critic_output() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
        critic_content="Invalid JSON",
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.PARTIAL
    assert result.final_output == "Final response."
    assert len(result.task_results) == 4
    assert result.task_results[-1].role == AgentRole.CRITIC

    assert len(agents[AgentRole.CRITIC].requests) == 1
    assert len(agents[AgentRole.WRITER].requests) == 1


@pytest.mark.asyncio
async def test_missing_output_prevents_evaluation() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    )

    task_result = TaskResult(
        task_id="write",
        role=AgentRole.WRITER,
        status=TaskStatus.COMPLETED,
        output=None,
        duration_seconds=0.1,
    )

    with patch.object(
        TaskScheduler,
        "execute",
        new_callable=AsyncMock,
    ) as execution:
        execution.return_value = (task_result,)

        result = await engine.execute(make_request())

        assert result.final_output is None

    assert agents[AgentRole.CRITIC].requests == []


@pytest.mark.asyncio
async def test_all_tasks_failed() -> None:
    engine, _ = make_engine()

    failed = TaskResult(
        task_id="direct",
        role=AgentRole.WRITER,
        status=TaskStatus.FAILED,
        error="Task execution failed.",
        duration_seconds=0.1,
        attempts=1,
    )

    with patch.object(
        TaskScheduler,
        "execute",
        new_callable=AsyncMock,
    ) as execution:
        execution.return_value = (failed,)

        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.final_output is None
    assert result.task_results == (failed,)


@pytest.mark.asyncio
async def test_partial_execution_preserves_successful_tasks() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    )

    successful = TaskResult(
        task_id="research",
        role=AgentRole.RESEARCHER,
        status=TaskStatus.COMPLETED,
        output="Research output.",
        duration_seconds=0.1,
        attempts=1,
    )

    blocked = TaskResult(
        task_id="write",
        role=AgentRole.WRITER,
        status=TaskStatus.BLOCKED,
        error="A prerequisite task did not complete.",
        duration_seconds=0.0,
    )

    with patch.object(
        TaskScheduler,
        "execute",
        new_callable=AsyncMock,
    ) as execution:
        execution.return_value = (successful, blocked)

        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.PARTIAL
    assert result.final_output is None
    assert result.task_results == (successful, blocked)
    assert agents[AgentRole.CRITIC].requests == []


@pytest.mark.asyncio
async def test_execution_timeout_during_routing() -> None:
    engine, _ = make_engine(execution_timeout=0.01)

    async def slow_routing(request: OrchestrationRequest) -> None:
        await asyncio.Event().wait()

    with patch.object(
        PlanningService,
        "route",
        new_callable=AsyncMock,
    ) as routing:
        routing.side_effect = slow_routing

        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.TIMED_OUT
    assert result.final_output is None
    assert result.task_results == ()


@pytest.mark.asyncio
async def test_execution_timeout_preserves_completed_tasks() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
        execution_timeout=0.1,
    )

    async def slow_analyst(request: AgentRequest) -> None:
        await asyncio.Event().wait()

    with patch.object(
        agents[AgentRole.ANALYST],
        "execute",
        side_effect=slow_analyst,
    ) as execution:
        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.TIMED_OUT
    assert len(result.task_results) == 1
    assert result.task_results[0].task_id == "research"
    assert result.task_results[0].status == TaskStatus.COMPLETED
    assert result.usage.total_tokens == 450
    assert result.provider_calls == 4
    assert result.final_output is None
    execution.assert_awaited_once()


@pytest.mark.asyncio
async def test_revision_error_preserves_existing_results() -> None:
    engine, _ = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    )

    with patch.object(
        RevisionService,
        "improve",
        new_callable=AsyncMock,
    ) as revision:
        revision.side_effect = OrchestrationError("Revision failed.")

        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.PARTIAL
    assert result.final_output == "Final response."
    assert len(result.task_results) == 3


@pytest.mark.asyncio
async def test_external_cancellation_propagates() -> None:
    engine, _ = make_engine()
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def slow_routing(request: OrchestrationRequest) -> None:
        started.set()

        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    with patch.object(
        PlanningService,
        "route",
        new_callable=AsyncMock,
    ) as routing:
        routing.side_effect = slow_routing

        execution = asyncio.create_task(engine.execute(make_request()))

        try:
            await asyncio.wait_for(started.wait(), timeout=1.0)
        finally:
            execution.cancel()

            with pytest.raises(asyncio.CancelledError):
                await execution

    assert stopped.is_set()


@pytest.mark.asyncio
async def test_budget_exhaustion_can_coincide_with_success() -> None:
    engine, _ = make_engine(max_provider_calls=2)

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final response."
    assert result.provider_calls == 2
    assert result.usage.total_tokens == 300
    assert result.budget_exhausted is True
    assert result.budget_admission_denied is False


@pytest.mark.asyncio
async def test_direct_execution_respects_call_budget() -> None:
    engine, agents = make_engine(max_provider_calls=1)

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.provider_calls == 1
    assert result.usage.total_tokens == 150
    assert result.budget_exhausted is True
    assert result.budget_admission_denied is True
    assert result.task_results[0].attempts == 0
    assert agents[AgentRole.WRITER].requests == []


@pytest.mark.asyncio
async def test_planning_respects_call_budget() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
        max_provider_calls=1,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.task_results == ()
    assert result.provider_calls == 1
    assert result.usage.total_tokens == 150
    assert result.budget_admission_denied is True
    assert agents[AgentRole.PLANNER].requests == []


@pytest.mark.asyncio
async def test_call_budget_preserves_partial_execution() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.SEQUENTIAL,
        max_provider_calls=3,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.PARTIAL
    assert result.final_output is None
    assert result.provider_calls == 3
    assert result.usage.total_tokens == 450
    assert result.budget_admission_denied is True
    assert tuple(task.status for task in result.task_results) == (
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.BLOCKED,
    )
    assert agents[AgentRole.ANALYST].requests == []
    assert agents[AgentRole.WRITER].requests == []


@pytest.mark.asyncio
async def test_evaluation_respects_call_budget() -> None:
    engine, agents = make_engine(
        ExecutionStrategy.EVALUATOR_OPTIMISER,
        max_provider_calls=5,
    )

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.PARTIAL
    assert result.final_output == "Final response."
    assert result.provider_calls == 5
    assert result.usage.total_tokens == 750
    assert result.budget_admission_denied is True
    assert result.task_results[-1].role == AgentRole.CRITIC
    assert result.task_results[-1].status == TaskStatus.FAILED
    assert agents[AgentRole.CRITIC].requests == []


@pytest.mark.asyncio
async def test_token_budget_prevents_next_provider_attempt() -> None:
    engine, agents = make_engine(max_total_tokens=100)

    result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.provider_calls == 1
    assert result.usage.total_tokens == 150
    assert result.budget_exhausted is True
    assert result.budget_admission_denied is True
    assert agents[AgentRole.WRITER].requests == []


@pytest.mark.asyncio
async def test_routing_retry_usage_is_included() -> None:
    engine, agents = make_engine()
    response = AgentResponse(
        content=json.dumps(
            {
                "strategy": "direct",
                "selected_role": "writer",
                "reasoning": "One specialist is sufficient.",
            }
        ),
        usage=TokenUsage(input_tokens=100, output_tokens=50),
        provider="test",
        model="test-model",
    )

    with (
        patch.object(
            agents[AgentRole.ROUTER],
            "execute",
            side_effect=[
                TransientProviderError(
                    "Temporary failure.",
                    usage=TokenUsage(input_tokens=20, output_tokens=5),
                ),
                response,
            ],
        ),
        patch("orchestrator.executor.calculate_retry_delay", return_value=0.0),
    ):
        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.COMPLETED
    assert result.provider_calls == 3
    assert result.usage.input_tokens == 220
    assert result.usage.output_tokens == 105
    assert result.budget_exhausted is False
    assert result.budget_admission_denied is False


@pytest.mark.asyncio
async def test_failed_routing_usage_is_preserved() -> None:
    engine, agents = make_engine()

    with patch.object(
        agents[AgentRole.ROUTER],
        "execute",
        side_effect=PermanentProviderError(
            "Provider failure.",
            usage=TokenUsage(input_tokens=30, output_tokens=10),
        ),
    ):
        result = await engine.execute(make_request())

    assert result.status == ExecutionStatus.FAILED
    assert result.provider_calls == 1
    assert result.usage.total_tokens == 40
    assert result.task_results == ()
    assert result.budget_admission_denied is False
