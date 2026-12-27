import json

import pytest
from pydantic import ValidationError

from orchestrator.models import AgentRole
from orchestrator.routing import ExecutionStrategy, RoutingDecision


@pytest.mark.parametrize("strategy", list(ExecutionStrategy))
def test_supported_strategies(strategy: ExecutionStrategy) -> None:
    decision = RoutingDecision(
        strategy=strategy,
        reasoning="Suitable strategy.",
    )

    assert decision.strategy == strategy


@pytest.mark.parametrize("role", list(AgentRole))
def test_supported_role_values(role: AgentRole) -> None:
    decision = RoutingDecision(
        strategy=ExecutionStrategy.DIRECT,
        selected_role=role,
        reasoning="Suitable role.",
    )

    assert decision.selected_role == role


def test_selected_role_defaults_to_none() -> None:
    decision = RoutingDecision(
        strategy=ExecutionStrategy.SEQUENTIAL,
        reasoning="Dependent tasks.",
    )

    assert decision.selected_role is None


def test_json_deserialisation() -> None:
    decision = RoutingDecision.model_validate_json(
        json.dumps(
            {
                "strategy": "direct",
                "selected_role": "writer",
                "reasoning": "Simple writing task.",
            }
        )
    )

    assert decision.strategy == ExecutionStrategy.DIRECT
    assert decision.selected_role == AgentRole.WRITER


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"strategy": "unknown", "reasoning": "Reason"},
        {"strategy": "direct"},
        {"strategy": "direct", "reasoning": ""},
        {"strategy": "direct", "reasoning": "   "},
        {"strategy": "direct", "reasoning": "x" * 2001},
        {"strategy": "direct", "reasoning": 123},
        {
            "strategy": "direct",
            "selected_role": "unknown",
            "reasoning": "Reason",
        },
        {
            "strategy": "direct",
            "reasoning": "Reason",
            "unexpected": True,
        },
    ],
)
def test_invalid_routing_payload(
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        RoutingDecision.model_validate_json(json.dumps(payload))


def test_reasoning_boundary() -> None:
    decision = RoutingDecision(
        strategy=ExecutionStrategy.DIRECT,
        reasoning="x" * 2000,
    )

    assert len(decision.reasoning) == 2000


def test_reasoning_whitespace_removed() -> None:
    decision = RoutingDecision(
        strategy=ExecutionStrategy.DIRECT,
        reasoning="  Suitable strategy.  ",
    )

    assert decision.reasoning == "Suitable strategy."


def test_routing_decision_is_immutable() -> None:
    decision = RoutingDecision(
        strategy=ExecutionStrategy.DIRECT,
        reasoning="Reason",
    )

    with pytest.raises(ValidationError):
        decision.strategy = ExecutionStrategy.PARALLEL
