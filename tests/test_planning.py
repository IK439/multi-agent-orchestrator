import json
from typing import TypedDict, cast
from unittest.mock import AsyncMock

import pytest

from orchestrator.agents.base import Agent
from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.agents.registry import AgentRegistry
from orchestrator.config import Settings
from orchestrator.exceptions import (
    InvalidAgentOutputError,
    PermanentProviderError,
    PlanValidationError,
)
from orchestrator.models import AgentRole
from orchestrator.planning import PlanningService
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TokenUsage
from orchestrator.routing import ExecutionStrategy, RoutingDecision


class TaskPayload(TypedDict):
    task_id: str
    role: str
    description: str
    dependencies: list[str]


class StubAgent(Agent):
    """Provide a controllable agent for planning tests."""

    def __init__(self, role: AgentRole, content: str) -> None:
        self._role = role
        self.execution_mock = AsyncMock(
            return_value=AgentResponse(
                content=content,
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
        return self._role

    async def execute(self, request: AgentRequest) -> AgentResponse:
        return cast(
            AgentResponse,
            await self.execution_mock(request),
        )


def make_service(
    router_content: str,
    planner_content: str,
    max_tasks: int = 20,
) -> tuple[PlanningService, StubAgent, StubAgent]:
    router = StubAgent(AgentRole.ROUTER, router_content)
    planner = StubAgent(AgentRole.PLANNER, planner_content)

    registry = AgentRegistry()
    registry.register(router)
    registry.register(planner)

    service = PlanningService(
        registry,
        Settings(max_tasks=max_tasks),
    )

    return service, router, planner


def make_request() -> OrchestrationRequest:
    return OrchestrationRequest(
        objective="Analyse supplied evidence.",
        evidence=("Evidence one.", "Evidence two."),
    )


def make_decision(
    strategy: ExecutionStrategy,
    role: AgentRole | None = None,
) -> RoutingDecision:
    return RoutingDecision(
        strategy=strategy,
        selected_role=role,
        reasoning="Suitable execution strategy.",
    )


def make_task(
    task_id: str = "task-1",
    role: str = "researcher",
    dependencies: list[str] | None = None,
) -> TaskPayload:
    return {
        "task_id": task_id,
        "role": role,
        "description": "Process supplied evidence.",
        "dependencies": dependencies if dependencies is not None else [],
    }


def get_supplied_request(agent: StubAgent) -> AgentRequest:
    call = agent.execution_mock.call_args

    assert call is not None

    return cast(AgentRequest, call.args[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        AgentRole.RESEARCHER,
        AgentRole.ANALYST,
        AgentRole.WRITER,
    ],
)
async def test_valid_direct_routing(role: AgentRole) -> None:
    service, router, planner = make_service(
        json.dumps(
            {
                "strategy": "direct",
                "selected_role": role.value,
                "reasoning": "One specialist is sufficient.",
            }
        ),
        "{}",
    )

    request = make_request()
    decision = await service.route(request)

    assert decision.strategy == ExecutionStrategy.DIRECT
    assert decision.selected_role == role

    router.execution_mock.assert_awaited_once()
    planner.execution_mock.assert_not_awaited()

    supplied_request = get_supplied_request(router)

    assert supplied_request.objective == request.objective
    assert supplied_request.evidence == request.evidence
    assert supplied_request.task.role == AgentRole.ROUTER
    assert supplied_request.task.task_id == "routing"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.SEQUENTIAL,
        ExecutionStrategy.PARALLEL,
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    ],
)
async def test_valid_non_direct_routing(
    strategy: ExecutionStrategy,
) -> None:
    service, _, _ = make_service(
        json.dumps(
            {
                "strategy": strategy.value,
                "selected_role": None,
                "reasoning": "Multiple stages required.",
            }
        ),
        "{}",
    )

    decision = await service.route(make_request())

    assert decision.strategy == strategy
    assert decision.selected_role is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        "Invalid JSON",
        "{}",
        '{"strategy": "unknown", "reasoning": "Reason"}',
        '{"strategy": "direct", "reasoning": ""}',
    ],
)
async def test_invalid_router_response(content: str) -> None:
    service, _, planner = make_service(content, "{}")

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Router returned an invalid routing decision\.",
    ):
        await service.route(make_request())

    planner.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        None,
        AgentRole.ROUTER,
        AgentRole.PLANNER,
        AgentRole.CRITIC,
    ],
)
async def test_prohibited_direct_routing_role(
    role: AgentRole | None,
) -> None:
    service, _, _ = make_service(
        json.dumps(
            {
                "strategy": "direct",
                "selected_role": role,
                "reasoning": "Reason",
            }
        ),
        "{}",
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Direct execution requires an allowed specialist role\.",
    ):
        await service.route(make_request())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.SEQUENTIAL,
        ExecutionStrategy.PARALLEL,
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    ],
)
async def test_non_direct_routing_rejects_selected_role(
    strategy: ExecutionStrategy,
) -> None:
    service, _, _ = make_service(
        json.dumps(
            {
                "strategy": strategy.value,
                "selected_role": "writer",
                "reasoning": "Reason",
            }
        ),
        "{}",
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Non-direct execution cannot specify a specialist role\.",
    ):
        await service.route(make_request())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [
        AgentRole.RESEARCHER,
        AgentRole.ANALYST,
        AgentRole.WRITER,
    ],
)
async def test_direct_plan_bypasses_agents(role: AgentRole) -> None:
    service, router, planner = make_service("{}", "{}")
    request = make_request()

    plan = await service.create_plan(
        request,
        make_decision(ExecutionStrategy.DIRECT, role),
    )

    assert plan.objective == request.objective
    assert len(plan.tasks) == 1

    task = plan.tasks[0]

    assert task.task_id == "direct"
    assert task.role == role
    assert task.description == request.objective
    assert task.dependencies == ()

    router.execution_mock.assert_not_awaited()
    planner.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.SEQUENTIAL,
        ExecutionStrategy.PARALLEL,
        ExecutionStrategy.EVALUATOR_OPTIMISER,
    ],
)
async def test_planner_constructs_execution_plan(
    strategy: ExecutionStrategy,
) -> None:
    tasks = [
        make_task("research", "researcher"),
        make_task("analyse", "analyst", ["research"]),
    ]

    if strategy == ExecutionStrategy.PARALLEL:
        tasks = [
            make_task("research", "researcher"),
            make_task("analyse", "analyst"),
            make_task("write", "writer", ["research", "analyse"]),
        ]

    service, router, planner = make_service(
        "{}",
        json.dumps({"tasks": tasks}),
    )

    request = make_request()

    plan = await service.create_plan(
        request,
        make_decision(strategy),
    )

    assert plan.objective == request.objective
    assert len(plan.tasks) == len(tasks)
    assert plan.tasks[0].role == AgentRole.RESEARCHER
    assert plan.tasks[1].role == AgentRole.ANALYST

    for actual, expected in zip(plan.tasks, tasks, strict=True):
        assert actual.task_id == expected["task_id"]
        assert actual.dependencies == tuple(expected["dependencies"])

    router.execution_mock.assert_not_awaited()
    planner.execution_mock.assert_awaited_once()

    supplied_request = get_supplied_request(planner)

    assert supplied_request.objective == request.objective
    assert supplied_request.evidence == request.evidence
    assert supplied_request.task.role == AgentRole.PLANNER
    assert supplied_request.task.task_id == "planning"
    assert strategy.value in supplied_request.task.description


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        "Invalid JSON",
        "{}",
        '{"tasks": []}',
        '{"tasks": "invalid"}',
        '{"tasks": [{}]}',
        '{"tasks": [{"role": "unknown"}]}',
        json.dumps({"tasks": [make_task()] * 101}),
        json.dumps(
            {
                "objective": "Replacement objective.",
                "tasks": [make_task()],
            }
        ),
    ],
)
async def test_invalid_planner_response(content: str) -> None:
    service, _, _ = make_service("{}", content)

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Planner returned an invalid plan proposal\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )


@pytest.mark.asyncio
async def test_plan_exceeds_configured_task_limit() -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps(
            {
                "tasks": [
                    make_task("first"),
                    make_task("second"),
                ]
            }
        ),
        max_tasks=1,
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Proposed plan exceeds the permitted task count\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )


@pytest.mark.asyncio
async def test_plan_at_configured_task_limit() -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps(
            {
                "tasks": [
                    make_task("first"),
                    make_task("second", dependencies=["first"]),
                ]
            }
        ),
        max_tasks=2,
    )

    plan = await service.create_plan(
        make_request(),
        make_decision(ExecutionStrategy.SEQUENTIAL),
    )

    assert len(plan.tasks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["router", "planner", "critic"])
async def test_plan_rejects_prohibited_agent_roles(role: str) -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps({"tasks": [make_task(role=role)]}),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Proposed plan contains a prohibited agent role\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy,role",
    [
        (ExecutionStrategy.DIRECT, None),
        (ExecutionStrategy.DIRECT, AgentRole.ROUTER),
        (ExecutionStrategy.DIRECT, AgentRole.PLANNER),
        (ExecutionStrategy.DIRECT, AgentRole.CRITIC),
        (ExecutionStrategy.SEQUENTIAL, AgentRole.WRITER),
        (ExecutionStrategy.PARALLEL, AgentRole.ANALYST),
        (ExecutionStrategy.EVALUATOR_OPTIMISER, AgentRole.RESEARCHER),
    ],
)
async def test_create_plan_revalidates_routing_decision(
    strategy: ExecutionStrategy,
    role: AgentRole | None,
) -> None:
    service, router, planner = make_service("{}", "{}")

    with pytest.raises(InvalidAgentOutputError):
        await service.create_plan(
            make_request(),
            make_decision(strategy, role),
        )

    router.execution_mock.assert_not_awaited()
    planner.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_router_provider_failure_normalised() -> None:
    service, router, planner = make_service("{}", "{}")

    router.execution_mock.side_effect = PermanentProviderError("Provider unavailable.")

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Routing task failed\.",
    ):
        await service.route(make_request())

    router.execution_mock.assert_awaited_once()
    planner.execution_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_planner_provider_failure_normalised() -> None:
    service, _, planner = make_service("{}", "{}")

    planner.execution_mock.side_effect = PermanentProviderError("Provider unavailable.")

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Planning task failed\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )

    planner.execution_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_router() -> None:
    service = PlanningService(
        AgentRegistry(),
        Settings(),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Routing task failed\.",
    ):
        await service.route(make_request())


@pytest.mark.asyncio
async def test_missing_planner() -> None:
    service = PlanningService(
        AgentRegistry(),
        Settings(),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Planning task failed\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )


@pytest.mark.asyncio
async def test_direct_plan_does_not_require_registered_agents() -> None:
    service = PlanningService(
        AgentRegistry(),
        Settings(),
    )

    plan = await service.create_plan(
        make_request(),
        make_decision(
            ExecutionStrategy.DIRECT,
            AgentRole.WRITER,
        ),
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].role == AgentRole.WRITER


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tasks,error_message",
    [
        (
            [
                make_task("a"),
                make_task("a"),
            ],
            r"Plan contains duplicate task identifiers\.",
        ),
        (
            [
                make_task("a", dependencies=["missing"]),
            ],
            r"Task references an unknown dependency\.",
        ),
        (
            [
                make_task("a", dependencies=["a"]),
            ],
            r"Task cannot depend on itself\.",
        ),
        (
            [
                make_task("a"),
                make_task("b", dependencies=["a", "a"]),
            ],
            r"Task contains duplicate dependencies\.",
        ),
        (
            [
                make_task("a", dependencies=["b"]),
                make_task("b", dependencies=["a"]),
            ],
            r"Plan contains circular dependencies\.",
        ),
    ],
)
async def test_planner_rejects_invalid_dependency_graph(
    tasks: list[TaskPayload],
    error_message: str,
) -> None:
    service, router, planner = make_service(
        "{}",
        json.dumps({"tasks": tasks}),
    )

    with pytest.raises(
        PlanValidationError,
        match=error_message,
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )

    router.execution_mock.assert_not_awaited()
    planner.execution_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_planner_accepts_valid_dependency_graph() -> None:
    tasks = [
        make_task("write", "writer", ["analyse"]),
        make_task("analyse", "analyst", ["research"]),
        make_task("research", "researcher"),
    ]

    service, router, planner = make_service(
        "{}",
        json.dumps({"tasks": tasks}),
    )

    request = make_request()

    plan = await service.create_plan(
        request,
        make_decision(ExecutionStrategy.SEQUENTIAL),
    )

    assert plan.objective == request.objective
    assert len(plan.tasks) == 3

    assert plan.tasks[0].task_id == "write"
    assert plan.tasks[0].dependencies == ("analyse",)

    assert plan.tasks[1].task_id == "analyse"
    assert plan.tasks[1].dependencies == ("research",)

    assert plan.tasks[2].task_id == "research"
    assert plan.tasks[2].dependencies == ()

    router.execution_mock.assert_not_awaited()
    planner.execution_mock.assert_awaited_once()


@pytest.mark.parametrize("task_id", ["evaluation-0", "revision-1"])
@pytest.mark.asyncio
async def test_reserved_task_identifier_rejected(task_id: str) -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps({"tasks": [make_task(task_id)]}),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Proposed plan uses a reserved task identifier\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )


@pytest.mark.asyncio
async def test_multiple_terminal_tasks_rejected() -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps({"tasks": [make_task("a"), make_task("b")]}),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Execution plan must contain exactly one terminal task\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.PARALLEL),
        )


@pytest.mark.asyncio
async def test_sequential_strategy_rejects_parallel_graph() -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps(
            {
                "tasks": [
                    make_task("a"),
                    make_task("b"),
                    make_task("c", dependencies=["a", "b"]),
                ]
            }
        ),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Sequential execution requires an ordered dependency chain\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.SEQUENTIAL),
        )


@pytest.mark.asyncio
async def test_parallel_strategy_rejects_sequential_graph() -> None:
    service, _, _ = make_service(
        "{}",
        json.dumps(
            {
                "tasks": [
                    make_task("a"),
                    make_task("b", dependencies=["a"]),
                ]
            }
        ),
    )

    with pytest.raises(
        InvalidAgentOutputError,
        match=r"Parallel execution requires independent tasks\.",
    ):
        await service.create_plan(
            make_request(),
            make_decision(ExecutionStrategy.PARALLEL),
        )
