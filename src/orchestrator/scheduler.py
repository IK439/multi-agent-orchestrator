import asyncio
from collections import deque

from orchestrator.config import Settings
from orchestrator.exceptions import OrchestrationError
from orchestrator.executor import TaskExecutor
from orchestrator.graph import DependencyGraph
from orchestrator.models import TaskStatus
from orchestrator.plans import ExecutionPlan
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult


class TaskScheduler:
    """Coordinate dependency-aware concurrent task execution."""

    def __init__(
        self,
        executor: TaskExecutor,
        settings: Settings,
    ) -> None:
        self._executor = executor
        self._settings = settings

    async def execute(
        self,
        plan: ExecutionPlan,
        request: OrchestrationRequest,
        completed_results: list[TaskResult] | None = None,
    ) -> tuple[TaskResult, ...]:
        if plan.objective != request.objective:
            raise OrchestrationError("Plan objective does not match request objective.")

        if len(plan.tasks) > self._settings.max_tasks:
            raise OrchestrationError("Plan exceeds the permitted task count.")

        graph = DependencyGraph(plan)
        remaining = graph.dependency_counts()
        results: dict[str, TaskResult] = {}
        ready: deque[str] = deque()

        for task_id, count in remaining.items():
            if count == 0:
                ready.append(task_id)

        running: dict[asyncio.Task[TaskResult], str] = {}

        # Structured concurrency ensures outstanding
        # tasks are cancelled and awaited when execution exits
        # because of cancellation or an unexpected exception.
        async with asyncio.TaskGroup() as group:
            while ready or running:
                while ready and len(running) < self._settings.max_concurrency:
                    task_id = ready.popleft()

                    if self._has_failed_dependency(task_id, graph, results):
                        result = self._blocked_result(task_id, graph)

                        self._record_result(
                            result,
                            graph,
                            results,
                            remaining,
                            ready,
                        )

                        if completed_results is not None:
                            completed_results.append(result)

                        continue

                    future = group.create_task(
                        self._execute_task(
                            task_id,
                            graph,
                            request,
                            results,
                        )
                    )

                    running[future] = task_id

                if not running:
                    continue

                completed, _ = await asyncio.wait(
                    running,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                for future in completed:
                    running.pop(future)
                    result = future.result()

                    self._record_result(
                        result,
                        graph,
                        results,
                        remaining,
                        ready,
                    )

                    if completed_results is not None:
                        completed_results.append(result)

        # Preserve dependency order independently
        # of asynchronous completion timing.
        return tuple(results[task_id] for task_id in graph.execution_order())

    def _has_failed_dependency(
        self,
        task_id: str,
        graph: DependencyGraph,
        results: dict[str, TaskResult],
    ) -> bool:
        task = graph.get_task(task_id)

        return any(
            results[dependency].status != TaskStatus.COMPLETED for dependency in task.dependencies
        )

    def _blocked_result(
        self,
        task_id: str,
        graph: DependencyGraph,
    ) -> TaskResult:
        task = graph.get_task(task_id)

        return TaskResult(
            task_id=task_id,
            role=task.role,
            status=TaskStatus.BLOCKED,
            error="A prerequisite task did not complete.",
            duration_seconds=0.0,
        )

    def _record_result(
        self,
        result: TaskResult,
        graph: DependencyGraph,
        results: dict[str, TaskResult],
        remaining: dict[str, int],
        ready: deque[str],
    ) -> None:
        results[result.task_id] = result

        for dependent in graph.dependents(result.task_id):
            remaining[dependent] -= 1

            if remaining[dependent] == 0:
                ready.append(dependent)

    async def _execute_task(
        self,
        task_id: str,
        graph: DependencyGraph,
        request: OrchestrationRequest,
        results: dict[str, TaskResult],
    ) -> TaskResult:
        task = graph.get_task(task_id)
        dependency_outputs: list[str] = []

        for dependency in task.dependencies:
            output = results[dependency].output

            if output is None:
                raise OrchestrationError("Dependency did not produce an output.")

            dependency_outputs.append(output)

        return await self._executor.execute(
            task=task,
            request=request,
            dependency_outputs=tuple(dependency_outputs),
        )
