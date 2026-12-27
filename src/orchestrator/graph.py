from collections import deque

from orchestrator.exceptions import PlanValidationError
from orchestrator.models import TaskDefinition
from orchestrator.plans import ExecutionPlan


class DependencyGraph:
    """Represent and validate dependencies between execution tasks."""

    def __init__(self, plan: ExecutionPlan) -> None:
        self._tasks: dict[str, TaskDefinition] = {}

        self._dependents: dict[str, list[str]] = {}

        self._dependency_counts: dict[str, int] = {}

        for task in plan.tasks:
            if task.task_id in self._tasks:
                raise PlanValidationError("Plan contains duplicate task identifiers.")

            self._tasks[task.task_id] = task
            self._dependents[task.task_id] = []
            self._dependency_counts[task.task_id] = 0

        for task in plan.tasks:
            self._register_dependencies(task)

        self._execution_order = self._resolve_execution_order()

    def _register_dependencies(
        self,
        task: TaskDefinition,
    ) -> None:
        """Validate and register a task's prerequisites."""

        seen: set[str] = set()

        for dependency in task.dependencies:
            if dependency == task.task_id:
                raise PlanValidationError("Task cannot depend on itself.")

            if dependency not in self._tasks:
                raise PlanValidationError("Task references an unknown dependency.")

            if dependency in seen:
                raise PlanValidationError("Task contains duplicate dependencies.")

            seen.add(dependency)

            self._dependents[dependency].append(task.task_id)

            self._dependency_counts[task.task_id] += 1

    def _resolve_execution_order(self) -> tuple[str, ...]:
        """Resolve a deterministic dependency-safe execution order."""

        # Work on a copy so graph traversal does not
        # modify the original dependency counts.
        remaining = self._dependency_counts.copy()

        ready: deque[str] = deque()

        ordered: list[str] = []

        for task_id, count in remaining.items():
            if count == 0:
                ready.append(task_id)

        while ready:
            task_id = ready.popleft()

            ordered.append(task_id)

            for dependent in self._dependents[task_id]:
                remaining[dependent] -= 1

                if remaining[dependent] == 0:
                    ready.append(dependent)

        if len(ordered) != len(self._tasks):
            raise PlanValidationError("Plan contains circular dependencies.")

        return tuple(ordered)

    def execution_order(self) -> tuple[str, ...]:
        """Return the validated dependency-safe task order."""
        return self._execution_order

    def get_task(self, task_id: str) -> TaskDefinition:
        """Retrieve a task by its identifier."""
        return self._tasks[task_id]

    def dependents(self, task_id: str) -> tuple[str, ...]:
        """Return the tasks that depend on the supplied task."""
        return tuple(self._dependents[task_id])

    def dependency_counts(self) -> dict[str, int]:
        """Return an independent snapshot of dependency counts."""
        return self._dependency_counts.copy()
