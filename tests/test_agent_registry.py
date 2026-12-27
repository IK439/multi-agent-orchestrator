from unittest.mock import Mock

import pytest

from orchestrator.agents.base import Agent
from orchestrator.agents.registry import AgentRegistry
from orchestrator.exceptions import AgentNotFoundError, OrchestrationError
from orchestrator.models import AgentRole


def create_agent(role: AgentRole) -> Agent:
    agent = Mock(spec=Agent)
    agent.role = role

    return agent


def test_registry_initially_empty() -> None:
    registry = AgentRegistry()

    assert registry.available() == ()


@pytest.mark.parametrize("role", list(AgentRole))
def test_register_and_retrieve_agent(role: AgentRole) -> None:
    registry = AgentRegistry()
    agent = create_agent(role)

    registry.register(agent)

    assert registry.get(role) is agent
    assert registry.available() == (role,)


def test_registry_rejects_duplicate_role() -> None:
    registry = AgentRegistry()
    original = create_agent(AgentRole.RESEARCHER)
    duplicate = create_agent(AgentRole.RESEARCHER)

    registry.register(original)

    with pytest.raises(
        OrchestrationError,
        match=r"Agent role is already registered\.",
    ):
        registry.register(duplicate)

    assert registry.get(AgentRole.RESEARCHER) is original


@pytest.mark.parametrize("role", list(AgentRole))
def test_registry_rejects_missing_role(role: AgentRole) -> None:
    registry = AgentRegistry()

    with pytest.raises(
        AgentNotFoundError,
        match=r"Requested agent is not registered\.",
    ):
        registry.get(role)


def test_registry_returns_sorted_roles() -> None:
    registry = AgentRegistry()

    registry.register(create_agent(AgentRole.WRITER))
    registry.register(create_agent(AgentRole.RESEARCHER))
    registry.register(create_agent(AgentRole.ANALYST))

    assert registry.available() == (
        AgentRole.ANALYST,
        AgentRole.RESEARCHER,
        AgentRole.WRITER,
    )


def test_registry_returns_immutable_snapshot() -> None:
    registry = AgentRegistry()
    registry.register(create_agent(AgentRole.RESEARCHER))

    snapshot = registry.available()

    registry.register(create_agent(AgentRole.WRITER))

    assert snapshot == (AgentRole.RESEARCHER,)
    assert registry.available() == (
        AgentRole.RESEARCHER,
        AgentRole.WRITER,
    )


def test_registry_instances_are_isolated() -> None:
    first = AgentRegistry()
    second = AgentRegistry()

    first.register(create_agent(AgentRole.RESEARCHER))

    assert second.available() == ()
