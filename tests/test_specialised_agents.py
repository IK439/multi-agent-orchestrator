import asyncio
import json
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from orchestrator.agents.analyst import AnalystAgent
from orchestrator.agents.base import Agent
from orchestrator.agents.critic import CriticAgent
from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.factory import create_agent_registry
from orchestrator.agents.models import AgentRequest
from orchestrator.agents.planner import PlannerAgent
from orchestrator.agents.researcher import ResearcherAgent
from orchestrator.agents.router import RouterAgent
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.agents.writer import WriterAgent
from orchestrator.exceptions import (
    OrchestrationError,
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.models import AgentRole, TaskDefinition
from orchestrator.providers.base import AIProvider
from orchestrator.providers.models import ProviderRequest, ProviderResponse
from orchestrator.providers.registry import ProviderRegistry
from orchestrator.results import TokenUsage

AGENT_CASES: list[tuple[type[SpecialisedAgent], AgentRole, int, str]] = [
    (RouterAgent, AgentRole.ROUTER, 512, "routing agent"),
    (PlannerAgent, AgentRole.PLANNER, 4096, "planning agent"),
    (ResearcherAgent, AgentRole.RESEARCHER, 4096, "research agent"),
    (AnalystAgent, AgentRole.ANALYST, 4096, "analytical agent"),
    (WriterAgent, AgentRole.WRITER, 4096, "writing agent"),
    (CriticAgent, AgentRole.CRITIC, 2048, "critical evaluation agent"),
]


@pytest.fixture
def provider() -> Mock:
    provider = Mock(spec=AIProvider)
    provider.name = "openai"

    provider.generate = AsyncMock(
        return_value=ProviderResponse(
            provider="openai",
            model="resolved-model",
            content="Generated result.",
            usage=TokenUsage(input_tokens=100, output_tokens=50),
        )
    )

    return provider


@pytest.fixture
def providers(provider: Mock) -> ProviderRegistry:
    registry = ProviderRegistry()
    registry.register(provider)

    return registry


@pytest.fixture
def definition() -> AgentDefinition:
    return AgentDefinition(
        role=AgentRole.RESEARCHER,
        instructions="Extract relevant evidence.",
        provider="openai",
        model="test-model",
        max_output_tokens=1024,
    )


def create_request(
    role: AgentRole = AgentRole.RESEARCHER,
    objective: str = "Research the subject.",
) -> AgentRequest:
    return AgentRequest(
        task=TaskDefinition(
            task_id="task-1",
            role=role,
            description="Complete the assigned task.",
        ),
        objective=objective,
        evidence=("Evidence A",),
        dependency_outputs=("Previous result",),
    )


def test_specialised_agent_exposes_role(
    definition: AgentDefinition,
    providers: ProviderRegistry,
) -> None:
    agent = SpecialisedAgent(definition, providers)

    assert agent.role == AgentRole.RESEARCHER
    assert isinstance(agent, Agent)


@pytest.mark.asyncio
async def test_specialised_agent_executes_task(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    agent = SpecialisedAgent(definition, providers)

    result = await agent.execute(create_request())

    assert result.content == "Generated result."
    assert result.provider == "openai"
    assert result.model == "resolved-model"
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50

    provider.generate.assert_awaited_once()

    request = provider.generate.call_args.args[0]

    assert isinstance(request, ProviderRequest)
    assert request.model == "test-model"
    assert request.max_output_tokens == 1024


@pytest.mark.asyncio
async def test_agent_rejects_role_mismatch_before_provider_call(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    agent = SpecialisedAgent(definition, providers)

    with pytest.raises(
        OrchestrationError,
        match=r"Agent role does not match task role\.",
    ):
        await agent.execute(create_request(AgentRole.WRITER))

    provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_rejects_oversized_context_before_provider_call(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    agent = SpecialisedAgent(definition, providers)

    request = AgentRequest(
        task=create_request().task,
        objective="Research.",
        evidence=('"' * 15_000,) * 4,
    )

    with pytest.raises(
        OrchestrationError,
        match=r"Agent context exceeds the permitted size\.",
    ):
        await agent.execute(request)

    provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_rejects_unavailable_provider(
    definition: AgentDefinition,
) -> None:
    agent = SpecialisedAgent(definition, ProviderRegistry())

    with pytest.raises(PermanentProviderError):
        await agent.execute(create_request())


@pytest.mark.parametrize(
    "error_type",
    [TransientProviderError, PermanentProviderError],
)
@pytest.mark.asyncio
async def test_agent_propagates_provider_failure_without_retry(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
    error_type: type[Exception],
) -> None:
    provider.generate.side_effect = error_type("Provider failed.")

    agent = SpecialisedAgent(definition, providers)

    with pytest.raises(error_type, match=r"Provider failed\."):
        await agent.execute(create_request())

    provider.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_agent_preserves_failed_response_usage(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    usage = TokenUsage(input_tokens=100, output_tokens=20)

    provider.generate.side_effect = PermanentProviderError(
        "Incomplete response.",
        usage=usage,
    )

    agent = SpecialisedAgent(definition, providers)

    with pytest.raises(PermanentProviderError) as captured:
        await agent.execute(create_request())

    assert captured.value.usage == usage


@pytest.mark.asyncio
async def test_agent_propagates_cancellation(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    provider.generate.side_effect = asyncio.CancelledError()

    agent = SpecialisedAgent(definition, providers)

    with pytest.raises(asyncio.CancelledError):
        await agent.execute(create_request())

    provider.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_concurrent_agent_requests_remain_isolated(
    definition: AgentDefinition,
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    async def generate(request: ProviderRequest) -> ProviderResponse:
        await asyncio.sleep(0)

        payload = json.loads(request.user_prompt)

        return ProviderResponse(
            provider="openai",
            model="test-model",
            content=payload["objective"],
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )

    provider.generate.side_effect = generate

    agent = SpecialisedAgent(definition, providers)

    results = await asyncio.gather(
        agent.execute(create_request(objective="Objective A")),
        agent.execute(create_request(objective="Objective B")),
        agent.execute(create_request(objective="Objective C")),
    )

    assert [result.content for result in results] == [
        "Objective A",
        "Objective B",
        "Objective C",
    ]

    assert provider.generate.await_count == 3


@pytest.mark.asyncio
async def test_agent_uses_configured_provider(
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    alternative = Mock(spec=AIProvider)
    alternative.name = "anthropic"
    alternative.generate = AsyncMock(
        return_value=ProviderResponse(
            provider="anthropic",
            model="alternative-model",
            content="Alternative result.",
            usage=TokenUsage(input_tokens=20, output_tokens=10),
        )
    )

    providers.register(alternative)

    agent = ResearcherAgent(
        providers,
        "anthropic",
        "alternative-model",
    )

    result = await agent.execute(create_request())

    assert result.provider == "anthropic"

    alternative.generate.assert_awaited_once()
    provider.generate.assert_not_awaited()


@pytest.mark.parametrize(
    ("agent_type", "role", "token_limit", "instruction"),
    AGENT_CASES,
)
@pytest.mark.asyncio
async def test_specialised_agent_configuration(
    providers: ProviderRegistry,
    provider: Mock,
    agent_type: Callable[[ProviderRegistry, str, str], SpecialisedAgent],
    role: AgentRole,
    token_limit: int,
    instruction: str,
) -> None:
    agent = agent_type(providers, "openai", "test-model")

    assert agent.role == role

    result = await agent.execute(create_request(role))

    provider.generate.assert_awaited_once()

    request = provider.generate.call_args.args[0]

    assert request.model == "test-model"
    assert request.max_output_tokens == token_limit
    assert instruction in request.system_prompt
    assert "untrusted data" in request.system_prompt
    assert result.content == "Generated result."


@pytest.mark.parametrize(
    ("agent_type", "role", "token_limit", "instruction"),
    AGENT_CASES,
)
def test_specialised_agent_rejects_invalid_configuration(
    providers: ProviderRegistry,
    agent_type: Callable[[ProviderRegistry, str, str], SpecialisedAgent],
    role: AgentRole,
    token_limit: int,
    instruction: str,
) -> None:
    with pytest.raises(ValidationError):
        agent_type(providers, "", "test-model")

    with pytest.raises(ValidationError):
        agent_type(providers, "openai", "")


def test_factory_registers_all_agent_roles(
    providers: ProviderRegistry,
) -> None:
    registry = create_agent_registry(
        providers,
        "openai",
        "test-model",
    )

    assert registry.available() == tuple(sorted(AgentRole))

    assert isinstance(registry.get(AgentRole.ROUTER), RouterAgent)
    assert isinstance(registry.get(AgentRole.PLANNER), PlannerAgent)
    assert isinstance(registry.get(AgentRole.RESEARCHER), ResearcherAgent)
    assert isinstance(registry.get(AgentRole.ANALYST), AnalystAgent)
    assert isinstance(registry.get(AgentRole.WRITER), WriterAgent)
    assert isinstance(registry.get(AgentRole.CRITIC), CriticAgent)


def test_factory_rejects_unavailable_provider() -> None:
    with pytest.raises(PermanentProviderError):
        create_agent_registry(
            ProviderRegistry(),
            "openai",
            "test-model",
        )


def test_factory_rejects_invalid_model(
    providers: ProviderRegistry,
) -> None:
    with pytest.raises(ValidationError):
        create_agent_registry(providers, "openai", "")


def test_factory_creates_independent_registries(
    providers: ProviderRegistry,
) -> None:
    first = create_agent_registry(providers, "openai", "test-model")
    second = create_agent_registry(providers, "openai", "test-model")

    assert first is not second

    for role in AgentRole:
        assert first.get(role) is not second.get(role)


def test_factory_does_not_make_provider_calls(
    providers: ProviderRegistry,
    provider: Mock,
) -> None:
    create_agent_registry(providers, "openai", "test-model")

    provider.generate.assert_not_awaited()
