from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from orchestrator.budget import ExecutionBudget
from orchestrator.config import Settings

_CURRENT_BUDGET: ContextVar[ExecutionBudget | None] = ContextVar(
    "execution_budget",
    default=None,
)


def get_current_budget() -> ExecutionBudget | None:
    """Retrieve the budget associated with the current execution."""
    return _CURRENT_BUDGET.get()


@contextmanager
def track_execution(
    settings: Settings,
) -> Generator[ExecutionBudget, None, None]:
    """Establish an isolated execution budget."""

    budget = ExecutionBudget(settings)

    token = _CURRENT_BUDGET.set(budget)

    try:
        yield budget

    finally:
        # Restore the previous context even when
        # execution fails or is cancelled.
        _CURRENT_BUDGET.reset(token)
