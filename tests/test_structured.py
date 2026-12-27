import json

import pytest

from orchestrator.agents.base import Agent
from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.agents.registry import AgentRegistry
from orchestrator.config import Settings
from orchestrator.exceptions import InvalidAgentOutputError
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole
from orchestrator.planning import PlanningService
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TokenUsage
from orchestrator.revision import RevisionService
from orchestrator.routing import ExecutionStrategy, RoutingDecision
from orchestrator.structured import normalise_json_output


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"approved": true}', '{"approved": true}'),
        (
            '```json\n{"approved": true}\n```',
            '{"approved": true}',
        ),
        (
            '```\n{"approved": true}\n```',
            '{"approved": true}',
        ),
        (
            '  ```JSON\n{"approved": true}\n```  ',
            '{"approved": true}',
        ),
    ],
)
def test_normalise_json_output(
    content: str,
    expected: str,
) -> None:
    assert normalise_json_output(content) == expected


@pytest.mark.parametrize(
    "content",
    [
        "Invalid JSON",
        "```json",
        '```json\n{"approved": true}',
        '```python\n{"approved": true}\n```',
        'Explanation\n```json\n{"approved": true}\n```',
        '```json\n{"approved": true}\n```\nExplanation',
    ],
)
def test_unrecognised_output_remains_unchanged(content: str) -> None:
    assert normalise_json_output(content) == content


def test_multiple_json_documents_remain_invalid() -> None:
    content = '```json\n{"first": true}\n{"second": true}\n```'

    with pytest.raises(json.JSONDecodeError):
        json.loads(normalise_json_output(content))


class StubAgent(Agent):
    """Provide a controlled structured AI response."""

    def __init__(self, role: AgentRole, content: str) -> None:
        self._role = role
        self._content = content

    @property
    def role(self) -> AgentRole:
        return self._role

    async def execute(self, request: AgentRequest) -> AgentResponse:
        return AgentResponse(
            content=self._content,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            provider="test",
            model="test-model",
        )


def wrap_json(data: dict[str, object]) -> str:
    return f"```json\n{json.dumps(data)}\n```"


def make_request() -> OrchestrationRequest:
    return OrchestrationRequest(
        objective="Analyse supplied evidence.",
    )


@pytest.mark.asyncio
async def test_router_accepts_wrapped_json() -> None:
    agents = AgentRegistry()

    agents.register(
        StubAgent(
            AgentRole.ROUTER,
            wrap_json(
                {
                    "strategy": "direct",
                    "selected_role": "writer",
                    "reasoning": "One specialist is sufficient.",
                }
            ),
        )
    )

    service = PlanningService(agents, Settings())

    decision = await service.route(make_request())

    assert decision.strategy == ExecutionStrategy.DIRECT
    assert decision.selected_role == AgentRole.WRITER


@pytest.mark.asyncio
async def test_router_rejects_wrapped_invalid_schema() -> None:
    agents = AgentRegistry()

    agents.register(
        StubAgent(
            AgentRole.ROUTER,
            wrap_json({"strategy": "unsupported"}),
        )
    )

    service = PlanningService(agents, Settings())

    with pytest.raises(InvalidAgentOutputError):
        await service.route(make_request())


@pytest.mark.asyncio
async def test_planner_accepts_wrapped_json() -> None:
    agents = AgentRegistry()

    agents.register(
        StubAgent(
            AgentRole.PLANNER,
            wrap_json(
                {
                    "tasks": [
                        {
                            "task_id": "research",
                            "role": "researcher",
                            "description": "Analyse evidence.",
                            "dependencies": [],
                        }
                    ]
                }
            ),
        )
    )

    service = PlanningService(agents, Settings())

    plan = await service.create_plan(
        make_request(),
        RoutingDecision(
            strategy=ExecutionStrategy.SEQUENTIAL,
            reasoning="Use an ordered plan.",
        ),
    )

    assert len(plan.tasks) == 1
    assert plan.tasks[0].role == AgentRole.RESEARCHER


@pytest.mark.asyncio
async def test_planner_rejects_wrapped_invalid_schema() -> None:
    agents = AgentRegistry()

    agents.register(
        StubAgent(
            AgentRole.PLANNER,
            wrap_json({"tasks": [{}]}),
        )
    )

    service = PlanningService(agents, Settings())

    with pytest.raises(InvalidAgentOutputError):
        await service.create_plan(
            make_request(),
            RoutingDecision(
                strategy=ExecutionStrategy.SEQUENTIAL,
                reasoning="Use an ordered plan.",
            ),
        )


@pytest.mark.asyncio
async def test_critic_accepts_wrapped_json() -> None:
    agents = AgentRegistry()

    agents.register(
        StubAgent(
            AgentRole.CRITIC,
            wrap_json(
                {
                    "approved": True,
                    "score": 90,
                    "feedback": "Output satisfies the objective.",
                }
            ),
        )
    )

    settings = Settings()

    service = RevisionService(
        TaskExecutor(agents, settings),
        settings,
    )

    evaluation, _ = await service.evaluate(
        make_request(),
        "Original answer.",
        0,
    )

    assert evaluation is not None
    assert evaluation.approved is True
    assert evaluation.score == 90


@pytest.mark.asyncio
async def test_critic_rejects_wrapped_invalid_schema() -> None:
    agents = AgentRegistry()

    agents.register(
        StubAgent(
            AgentRole.CRITIC,
            wrap_json(
                {
                    "approved": True,
                    "score": 101,
                    "feedback": "Invalid score.",
                }
            ),
        )
    )

    settings = Settings()

    service = RevisionService(
        TaskExecutor(agents, settings),
        settings,
    )

    evaluation, _ = await service.evaluate(
        make_request(),
        "Original answer.",
        0,
    )

    assert evaluation is None
