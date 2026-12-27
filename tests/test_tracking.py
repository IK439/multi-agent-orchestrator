import asyncio

import pytest

from orchestrator.config import Settings
from orchestrator.results import TokenUsage
from orchestrator.tracking import get_current_budget, track_execution


def test_no_active_execution_budget() -> None:
    assert get_current_budget() is None


def test_budget_available_within_context() -> None:
    with track_execution(Settings()) as budget:
        assert get_current_budget() is budget

    assert get_current_budget() is None


def test_nested_context_restores_previous_budget() -> None:
    with track_execution(Settings()) as outer:
        outer.reserve_call()

        with track_execution(Settings()) as inner:
            assert get_current_budget() is inner
            assert inner is not outer
            assert inner.provider_calls == 0

        assert get_current_budget() is outer
        assert outer.provider_calls == 1

    assert get_current_budget() is None


def test_budget_reset_after_exception() -> None:
    with (
        pytest.raises(RuntimeError, match=r"Execution failed\."),
        track_execution(Settings()),
    ):
        raise RuntimeError("Execution failed.")

    assert get_current_budget() is None


@pytest.mark.asyncio
async def test_child_task_inherits_execution_budget() -> None:
    async def child() -> None:
        budget = get_current_budget()

        assert budget is not None

        budget.reserve_call()
        budget.record_usage(TokenUsage(input_tokens=100))

    with track_execution(Settings()) as budget:
        task = asyncio.create_task(child())
        await task

        assert budget.provider_calls == 1
        assert budget.usage.total_tokens == 100

    assert get_current_budget() is None


@pytest.mark.asyncio
async def test_concurrent_executions_have_independent_budgets() -> None:
    async def execute(tokens: int) -> TokenUsage:
        with track_execution(Settings()) as budget:
            budget.reserve_call()
            budget.record_usage(TokenUsage(input_tokens=tokens))

            await asyncio.sleep(0)

            assert get_current_budget() is budget
            assert budget.provider_calls == 1
            assert budget.usage.total_tokens == tokens

            return budget.usage

    first, second = await asyncio.gather(
        execute(100),
        execute(200),
    )

    assert first.total_tokens == 100
    assert second.total_tokens == 200
    assert get_current_budget() is None


@pytest.mark.asyncio
async def test_budget_reset_after_cancellation() -> None:
    started = asyncio.Event()
    cleaned_up = asyncio.Event()

    async def execute() -> None:
        try:
            with track_execution(Settings()):
                started.set()
                await asyncio.Event().wait()

        finally:
            assert get_current_budget() is None
            cleaned_up.set()

    task = asyncio.create_task(execute())

    try:
        await asyncio.wait_for(started.wait(), timeout=1.0)

    finally:
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    assert cleaned_up.is_set()
    assert get_current_budget() is None
