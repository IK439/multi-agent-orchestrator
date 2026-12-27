import pytest

from orchestrator.budget import ExecutionBudget
from orchestrator.config import Settings
from orchestrator.exceptions import BudgetExceededError
from orchestrator.results import TokenUsage


def test_initial_budget() -> None:
    budget = ExecutionBudget(Settings())

    assert budget.provider_calls == 0
    assert budget.usage.total_tokens == 0
    assert budget.exhausted is False
    assert budget.admission_denied is False


@pytest.mark.parametrize("limit", [1, 10, 200])
def test_provider_call_limit(limit: int) -> None:
    budget = ExecutionBudget(Settings(max_provider_calls=limit))

    for _ in range(limit):
        budget.reserve_call()

    assert budget.provider_calls == limit
    assert budget.exhausted is True
    assert budget.admission_denied is False

    with pytest.raises(
        BudgetExceededError,
        match=r"Execution budget exhausted\.",
    ):
        budget.reserve_call()

    assert budget.provider_calls == limit
    assert budget.admission_denied is True


def test_token_usage_accumulates() -> None:
    budget = ExecutionBudget(Settings())

    budget.record_usage(TokenUsage(input_tokens=100, output_tokens=50))

    budget.record_usage(TokenUsage(input_tokens=200, output_tokens=75))

    assert budget.usage.input_tokens == 300
    assert budget.usage.output_tokens == 125
    assert budget.usage.total_tokens == 425


def test_usage_snapshot_is_independent() -> None:
    budget = ExecutionBudget(Settings())

    budget.record_usage(TokenUsage(input_tokens=100))

    snapshot = budget.usage

    budget.record_usage(TokenUsage(input_tokens=200))

    assert snapshot.input_tokens == 100
    assert budget.usage.input_tokens == 300


@pytest.mark.parametrize(
    ("tokens", "exhausted"),
    [
        (999, False),
        (1000, True),
        (1001, True),
    ],
)
def test_token_budget_boundary(
    tokens: int,
    exhausted: bool,
) -> None:
    budget = ExecutionBudget(Settings(max_total_tokens=1000))

    budget.record_usage(TokenUsage(input_tokens=tokens))

    assert budget.exhausted is exhausted


def test_token_budget_prevents_provider_call() -> None:
    budget = ExecutionBudget(Settings(max_total_tokens=100))

    budget.record_usage(TokenUsage(input_tokens=60, output_tokens=40))

    with pytest.raises(
        BudgetExceededError,
        match=r"Execution budget exhausted\.",
    ):
        budget.reserve_call()

    assert budget.provider_calls == 0
    assert budget.admission_denied is True


def test_usage_reported_after_budget_exhaustion() -> None:
    budget = ExecutionBudget(Settings(max_total_tokens=100))

    budget.reserve_call()
    budget.reserve_call()

    budget.record_usage(TokenUsage(input_tokens=100))
    budget.record_usage(TokenUsage(input_tokens=50))

    assert budget.usage.total_tokens == 150
    assert budget.provider_calls == 2
    assert budget.exhausted is True
    assert budget.admission_denied is False


def test_independent_budgets() -> None:
    first = ExecutionBudget(Settings())
    second = ExecutionBudget(Settings())

    first.reserve_call()
    first.record_usage(TokenUsage(input_tokens=100))

    assert second.provider_calls == 0
    assert second.usage.total_tokens == 0
    assert second.exhausted is False
