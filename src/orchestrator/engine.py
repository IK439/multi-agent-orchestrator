import asyncio
from time import perf_counter
from uuid import uuid4

from orchestrator.config import Settings
from orchestrator.exceptions import OrchestrationError
from orchestrator.execution import ExecutionResult, ExecutionStatus
from orchestrator.models import TaskStatus
from orchestrator.planning import PlanningService
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult
from orchestrator.revision import RevisionService
from orchestrator.routing import ExecutionStrategy
from orchestrator.scheduler import TaskScheduler
from orchestrator.tracking import track_execution


class OrchestrationEngine:
    """Coordinate the complete orchestration lifecycle."""

    def __init__(
        self,
        planning: PlanningService,
        scheduler: TaskScheduler,
        revision: RevisionService,
        settings: Settings,
    ) -> None:
        self._planning = planning
        self._scheduler = scheduler
        self._revision = revision
        self._settings = settings

    async def execute(
        self,
        request: OrchestrationRequest,
    ) -> ExecutionResult:
        """Execute an orchestration within its deadline and budget."""

        started_at = perf_counter()
        execution_id = str(uuid4())

        task_results: tuple[TaskResult, ...] = ()
        completed_results: list[TaskResult] = []
        final_output: str | None = None
        status = ExecutionStatus.FAILED

        # KEEP: Establish the budget before routing so all
        # stages share the same execution-specific allowance.
        with track_execution(self._settings) as budget:
            try:
                async with asyncio.timeout(self._settings.execution_timeout_seconds):
                    decision = await self._planning.route(request)

                    plan = await self._planning.create_plan(
                        request,
                        decision,
                    )

                    task_results = await self._scheduler.execute(
                        plan,
                        request,
                        completed_results,
                    )

                    final_task = task_results[-1]

                    if final_task.status == TaskStatus.COMPLETED:
                        final_output = final_task.output

                    status = self._determine_status(task_results)

                    if (
                        decision.strategy == ExecutionStrategy.EVALUATOR_OPTIMISER
                        and final_output is not None
                        and status == ExecutionStatus.COMPLETED
                    ):
                        (
                            final_output,
                            revision_results,
                            approved,
                        ) = await self._revision.improve(
                            request,
                            final_output,
                            completed_results,
                        )

                        task_results += revision_results

                        if not approved:
                            status = ExecutionStatus.PARTIAL

            except TimeoutError:
                task_results = tuple(completed_results)
                status = ExecutionStatus.TIMED_OUT

            except OrchestrationError:
                status = ExecutionStatus.PARTIAL if task_results else ExecutionStatus.FAILED

        return ExecutionResult(
            execution_id=execution_id,
            status=status,
            final_output=final_output,
            task_results=task_results,
            usage=budget.usage,
            provider_calls=budget.provider_calls,
            budget_exhausted=budget.exhausted,
            budget_admission_denied=budget.admission_denied,
            duration_seconds=perf_counter() - started_at,
        )

    def _determine_status(
        self,
        results: tuple[TaskResult, ...],
    ) -> ExecutionStatus:
        """Classify execution according to completed tasks."""

        completed = sum(result.status == TaskStatus.COMPLETED for result in results)

        if completed == len(results):
            return ExecutionStatus.COMPLETED

        if completed > 0:
            return ExecutionStatus.PARTIAL

        return ExecutionStatus.FAILED
