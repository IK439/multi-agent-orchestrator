import asyncio

import pytest

from orchestrator.config import Settings
from orchestrator.exceptions import (
    OrchestrationError,
    PlanValidationError,
)
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole, TaskDefinition, TaskStatus
from orchestrator.plans import ExecutionPlan
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult, TokenUsage
from orchestrator.scheduler import TaskScheduler


class StubExecutor(TaskExecutor):
    """Provide controlled task execution for scheduler tests."""

    def __init__(
        self,
        missing_output: str | None = None,
        failing_task: str | None = None,
        failed_result_task: str | None = None,
    ) -> None:
        self.started: list[str] = []
        self.completed: list[str] = []
        self.received_outputs: dict[str, tuple[str, ...]] = {}
        self.active = 0
        self.peak_concurrency = 0
        self.missing_output = missing_output
        self.failing_task = failing_task
        self.failed_result_task = failed_result_task

    async def execute(
        self,
        task: TaskDefinition,
        request: OrchestrationRequest,
        dependency_outputs: tuple[str, ...] = (),
    ) -> TaskResult:
        self.started.append(task.task_id)
        self.received_outputs[task.task_id] = dependency_outputs

        self.active += 1
        self.peak_concurrency = max(
            self.peak_concurrency,
            self.active,
        )

        try:
            await asyncio.sleep(0)

            if task.task_id == self.failing_task:
                raise OrchestrationError("Task execution failed.")

            if task.task_id == self.failed_result_task:
                return TaskResult(
                    task_id=task.task_id,
                    role=task.role,
                    status=TaskStatus.FAILED,
                    error="Task execution failed.",
                    duration_seconds=0.0,
                    attempts=1,
                )

            self.completed.append(task.task_id)

            return TaskResult(
                task_id=task.task_id,
                role=task.role,
                status=TaskStatus.COMPLETED,
                output=(
                    None if task.task_id == self.missing_output else f"Output from {task.task_id}"
                ),
                usage=TokenUsage(
                    input_tokens=10,
                    output_tokens=5,
                ),
                duration_seconds=0.0,
                attempts=1,
            )
        finally:
            self.active -= 1


def make_task(
    task_id: str,
    dependencies: tuple[str, ...] = (),
) -> TaskDefinition:
    return TaskDefinition(
        task_id=task_id,
        role=AgentRole.RESEARCHER,
        description="Process supplied evidence.",
        dependencies=dependencies,
    )


def make_request() -> OrchestrationRequest:
    return OrchestrationRequest(
        objective="Analyse supplied evidence.",
    )


def make_plan(*tasks: TaskDefinition) -> ExecutionPlan:
    return ExecutionPlan(
        objective=make_request().objective,
        tasks=tasks,
    )


def make_scheduler(
    max_concurrency: int = 4,
    max_tasks: int = 20,
) -> tuple[TaskScheduler, StubExecutor]:
    executor = StubExecutor()

    scheduler = TaskScheduler(
        executor,
        Settings(
            max_concurrency=max_concurrency,
            max_tasks=max_tasks,
        ),
    )

    return scheduler, executor


@pytest.mark.asyncio
async def test_single_task_execution() -> None:
    scheduler, executor = make_scheduler()

    results = await scheduler.execute(
        make_plan(make_task("a")),
        make_request(),
    )

    assert len(results) == 1
    assert results[0].task_id == "a"
    assert results[0].status == TaskStatus.COMPLETED
    assert results[0].output == "Output from a"
    assert executor.started == ["a"]
    assert executor.completed == ["a"]


@pytest.mark.asyncio
async def test_sequential_execution() -> None:
    scheduler, executor = make_scheduler()

    results = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("b",)),
        ),
        make_request(),
    )

    assert executor.started == ["a", "b", "c"]
    assert executor.completed == ["a", "b", "c"]
    assert executor.peak_concurrency == 1

    assert tuple(result.task_id for result in results) == (
        "a",
        "b",
        "c",
    )


@pytest.mark.asyncio
async def test_independent_tasks_execute_concurrently() -> None:
    scheduler, executor = make_scheduler()

    await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b"),
            make_task("c"),
        ),
        make_request(),
    )

    assert executor.peak_concurrency == 3
    assert executor.active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2, 3, 4])
async def test_concurrency_limit_enforced(
    limit: int,
) -> None:
    scheduler, executor = make_scheduler(
        max_concurrency=limit,
    )

    tasks = tuple(make_task(str(index)) for index in range(10))

    results = await scheduler.execute(
        make_plan(*tasks),
        make_request(),
    )

    assert len(results) == 10
    assert executor.peak_concurrency == limit
    assert executor.active == 0


@pytest.mark.asyncio
async def test_reverse_declared_dependencies() -> None:
    scheduler, executor = make_scheduler()

    results = await scheduler.execute(
        make_plan(
            make_task("c", ("b",)),
            make_task("b", ("a",)),
            make_task("a"),
        ),
        make_request(),
    )

    assert executor.started == ["a", "b", "c"]

    assert tuple(result.task_id for result in results) == (
        "a",
        "b",
        "c",
    )


@pytest.mark.asyncio
async def test_dependency_output_forwarded() -> None:
    scheduler, executor = make_scheduler()

    await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
        ),
        make_request(),
    )

    assert executor.received_outputs["a"] == ()
    assert executor.received_outputs["b"] == ("Output from a",)


@pytest.mark.asyncio
async def test_dependency_output_order_preserved() -> None:
    scheduler, executor = make_scheduler()

    await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b"),
            make_task("c", ("b", "a")),
        ),
        make_request(),
    )

    assert executor.received_outputs["c"] == (
        "Output from b",
        "Output from a",
    )


@pytest.mark.asyncio
async def test_fan_out_execution() -> None:
    scheduler, executor = make_scheduler()

    await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("a",)),
        ),
        make_request(),
    )

    assert executor.completed[0] == "a"
    assert executor.peak_concurrency == 2

    assert executor.received_outputs["b"] == ("Output from a",)
    assert executor.received_outputs["c"] == ("Output from a",)


@pytest.mark.asyncio
async def test_fan_in_execution() -> None:
    scheduler, executor = make_scheduler()

    await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b"),
            make_task("c", ("a", "b")),
        ),
        make_request(),
    )

    assert executor.completed[-1] == "c"

    assert executor.received_outputs["c"] == (
        "Output from a",
        "Output from b",
    )


@pytest.mark.asyncio
async def test_diamond_dependency_execution() -> None:
    scheduler, executor = make_scheduler()

    results = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("a",)),
            make_task("d", ("b", "c")),
        ),
        make_request(),
    )

    assert executor.completed[0] == "a"
    assert executor.completed[-1] == "d"
    assert executor.peak_concurrency == 2

    assert executor.received_outputs["d"] == (
        "Output from b",
        "Output from c",
    )

    assert tuple(result.task_id for result in results) == (
        "a",
        "b",
        "c",
        "d",
    )


@pytest.mark.asyncio
async def test_disconnected_dependency_groups() -> None:
    scheduler, executor = make_scheduler()

    results = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c"),
            make_task("d", ("c",)),
        ),
        make_request(),
    )

    assert tuple(result.task_id for result in results) == (
        "a",
        "c",
        "b",
        "d",
    )

    assert executor.received_outputs["b"] == ("Output from a",)
    assert executor.received_outputs["d"] == ("Output from c",)


@pytest.mark.asyncio
async def test_objective_mismatch_rejected() -> None:
    scheduler, executor = make_scheduler()

    with pytest.raises(
        OrchestrationError,
        match=r"Plan objective does not match request objective\.",
    ):
        await scheduler.execute(
            make_plan(make_task("a")),
            OrchestrationRequest(
                objective="Different objective.",
            ),
        )

    assert executor.started == []


@pytest.mark.asyncio
async def test_task_limit_exceeded() -> None:
    scheduler, executor = make_scheduler(max_tasks=1)

    with pytest.raises(
        OrchestrationError,
        match=r"Plan exceeds the permitted task count\.",
    ):
        await scheduler.execute(
            make_plan(
                make_task("a"),
                make_task("b"),
            ),
            make_request(),
        )

    assert executor.started == []


@pytest.mark.asyncio
async def test_task_limit_boundary() -> None:
    scheduler, _ = make_scheduler(max_tasks=2)

    results = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b"),
        ),
        make_request(),
    )

    assert len(results) == 2


@pytest.mark.asyncio
async def test_invalid_graph_rejected_before_execution() -> None:
    scheduler, executor = make_scheduler()

    with pytest.raises(PlanValidationError):
        await scheduler.execute(
            make_plan(
                make_task("a", ("b",)),
                make_task("b", ("a",)),
            ),
            make_request(),
        )

    assert executor.started == []


@pytest.mark.asyncio
async def test_missing_dependency_output_rejected() -> None:
    executor = StubExecutor(missing_output="a")
    scheduler = TaskScheduler(executor, Settings())

    with pytest.raises(ExceptionGroup) as captured:
        await scheduler.execute(
            make_plan(
                make_task("a"),
                make_task("b", ("a",)),
            ),
            make_request(),
        )

    assert len(captured.value.exceptions) == 1

    error = captured.value.exceptions[0]

    assert isinstance(error, OrchestrationError)
    assert str(error) == "Dependency did not produce an output."
    assert executor.started == ["a"]


@pytest.mark.asyncio
async def test_execution_failure_propagates() -> None:
    executor = StubExecutor(failing_task="a")
    scheduler = TaskScheduler(executor, Settings())

    with pytest.raises(ExceptionGroup) as captured:
        await scheduler.execute(
            make_plan(
                make_task("a"),
                make_task("b", ("a",)),
            ),
            make_request(),
        )

    assert len(captured.value.exceptions) == 1

    error = captured.value.exceptions[0]

    assert isinstance(error, OrchestrationError)
    assert str(error) == "Task execution failed."
    assert executor.started == ["a"]
    assert executor.active == 0


@pytest.mark.asyncio
async def test_repeated_execution_isolation() -> None:
    scheduler, _ = make_scheduler()

    first = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
        ),
        make_request(),
    )

    second = await scheduler.execute(
        make_plan(make_task("c")),
        make_request(),
    )

    assert tuple(result.task_id for result in first) == (
        "a",
        "b",
    )

    assert tuple(result.task_id for result in second) == ("c",)


@pytest.mark.asyncio
async def test_concurrent_execution_isolation() -> None:
    scheduler, _ = make_scheduler()

    first, second = await asyncio.gather(
        scheduler.execute(
            make_plan(
                make_task("a"),
                make_task("b", ("a",)),
            ),
            make_request(),
        ),
        scheduler.execute(
            make_plan(
                make_task("c"),
                make_task("d", ("c",)),
            ),
            make_request(),
        ),
    )

    assert tuple(result.task_id for result in first) == (
        "a",
        "b",
    )

    assert tuple(result.task_id for result in second) == (
        "c",
        "d",
    )


@pytest.mark.asyncio
async def test_failed_task_blocks_transitive_dependents() -> None:
    executor = StubExecutor(failed_result_task="a")
    scheduler = TaskScheduler(executor, Settings())
    collected: list[TaskResult] = []

    results = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c", ("b",)),
        ),
        make_request(),
        collected,
    )

    assert tuple(result.status for result in results) == (
        TaskStatus.FAILED,
        TaskStatus.BLOCKED,
        TaskStatus.BLOCKED,
    )
    assert executor.started == ["a"]
    assert collected == list(results)
    assert results[1].attempts == 0
    assert results[2].attempts == 0
    assert all(result.error == "A prerequisite task did not complete." for result in results[1:])


@pytest.mark.asyncio
async def test_independent_branch_survives_failure() -> None:
    executor = StubExecutor(failed_result_task="a")
    scheduler = TaskScheduler(executor, Settings())

    results = await scheduler.execute(
        make_plan(
            make_task("a"),
            make_task("b", ("a",)),
            make_task("c"),
            make_task("d", ("c",)),
        ),
        make_request(),
    )

    statuses = {result.task_id: result.status for result in results}

    assert statuses == {
        "a": TaskStatus.FAILED,
        "b": TaskStatus.BLOCKED,
        "c": TaskStatus.COMPLETED,
        "d": TaskStatus.COMPLETED,
    }
    assert "b" not in executor.started
    assert executor.received_outputs["d"] == ("Output from c",)
    assert executor.active == 0


class CoordinatedExecutor(StubExecutor):
    """Control task completion without relying on timing comparisons."""

    def __init__(self) -> None:
        super().__init__()

        self.release_slow_task = asyncio.Event()
        self.followup_started = asyncio.Event()
        self.slow_task_stopped = asyncio.Event()

    async def execute(
        self,
        task: TaskDefinition,
        request: OrchestrationRequest,
        dependency_outputs: tuple[str, ...] = (),
    ) -> TaskResult:
        if task.task_id == "slow":
            try:
                await self.release_slow_task.wait()
            finally:
                self.slow_task_stopped.set()

        if task.task_id == "followup":
            self.followup_started.set()

        return await super().execute(
            task,
            request,
            dependency_outputs,
        )


@pytest.mark.asyncio
async def test_continuous_scheduling_reuses_available_slot() -> None:
    executor = CoordinatedExecutor()
    scheduler = TaskScheduler(
        executor,
        Settings(max_concurrency=2),
    )

    execution = asyncio.create_task(
        scheduler.execute(
            make_plan(
                make_task("slow"),
                make_task("fast"),
                make_task("followup", ("fast",)),
            ),
            make_request(),
        )
    )

    try:
        await asyncio.wait_for(
            executor.followup_started.wait(),
            timeout=1.0,
        )

        assert not executor.slow_task_stopped.is_set()

    finally:
        executor.release_slow_task.set()
        results = await asyncio.wait_for(execution, timeout=1.0)

    assert tuple(result.task_id for result in results) == ("slow", "fast", "followup")
    assert executor.active == 0


@pytest.mark.asyncio
async def test_cancellation_preserves_recorded_results() -> None:
    executor = CoordinatedExecutor()
    scheduler = TaskScheduler(
        executor,
        Settings(max_concurrency=2),
    )
    collected: list[TaskResult] = []

    execution = asyncio.create_task(
        scheduler.execute(
            make_plan(
                make_task("slow"),
                make_task("fast"),
                make_task("followup", ("fast",)),
            ),
            make_request(),
            collected,
        )
    )

    try:
        await asyncio.wait_for(
            executor.followup_started.wait(),
            timeout=1.0,
        )
    finally:
        execution.cancel()

        with pytest.raises(asyncio.CancelledError):
            await execution

    assert executor.slow_task_stopped.is_set()
    assert any(result.task_id == "fast" for result in collected)
    assert not any(result.task_id == "slow" for result in collected)
    assert executor.active == 0
