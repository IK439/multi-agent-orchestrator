from pydantic import ValidationError

from orchestrator.config import Settings
from orchestrator.evaluation import EvaluationResult
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole, TaskDefinition, TaskStatus
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult
from orchestrator.structured import normalise_json_output


class RevisionService:
    """Coordinate bounded evaluation and revision of generated output."""

    def __init__(
        self,
        executor: TaskExecutor,
        settings: Settings,
    ) -> None:
        self._executor = executor
        self._settings = settings

    async def evaluate(
        self,
        request: OrchestrationRequest,
        output: str,
        iteration: int,
    ) -> tuple[EvaluationResult | None, TaskResult]:
        task = TaskDefinition(
            task_id=f"evaluation-{iteration}",
            role=AgentRole.CRITIC,
            description="Evaluate the generated output against the objective.",
        )

        result = await self._executor.execute(
            task=task,
            request=request,
            dependency_outputs=(output,),
        )

        if result.status != TaskStatus.COMPLETED or result.output is None:
            return None, result

        try:
            evaluation = EvaluationResult.model_validate_json(normalise_json_output(result.output))
        except ValidationError:
            return None, result

        return evaluation, result

    async def improve(
        self,
        request: OrchestrationRequest,
        output: str,
        completed_results: list[TaskResult] | None = None,
    ) -> tuple[str, tuple[TaskResult, ...], bool]:
        """Evaluate and revise output within the configured limit."""

        current_output = output
        results: list[TaskResult] = []

        iteration = 0

        while True:
            evaluation, evaluation_result = await self.evaluate(
                request,
                current_output,
                iteration,
            )

            results.append(evaluation_result)

            if completed_results is not None:
                completed_results.append(evaluation_result)

            if evaluation is None:
                return current_output, tuple(results), False

            if evaluation.approved:
                return current_output, tuple(results), True

            # Evaluate the final revision without permitting
            # another revision beyond the configured limit.
            if iteration == self._settings.max_revisions:
                break

            revision_task = TaskDefinition(
                task_id=f"revision-{iteration + 1}",
                role=AgentRole.WRITER,
                description=(
                    "Improve the generated output using the "
                    "evaluation feedback and original objective."
                ),
            )

            revision_result = await self._executor.execute(
                task=revision_task,
                request=request,
                dependency_outputs=(
                    current_output,
                    evaluation.feedback,
                ),
            )

            results.append(revision_result)

            if completed_results is not None:
                completed_results.append(revision_result)

            if revision_result.status != TaskStatus.COMPLETED or revision_result.output is None:
                return current_output, tuple(results), False

            current_output = revision_result.output

            iteration += 1

        return current_output, tuple(results), False
