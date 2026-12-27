import asyncio
from time import perf_counter

from orchestrator.agents.models import AgentRequest
from orchestrator.agents.registry import AgentRegistry
from orchestrator.config import Settings
from orchestrator.exceptions import (
    BudgetExceededError,
    OrchestrationError,
    ProviderError,
    TransientProviderError,
)
from orchestrator.models import TaskDefinition, TaskStatus
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TaskResult, TokenUsage
from orchestrator.retry import calculate_retry_delay
from orchestrator.tracking import get_current_budget


class TaskExecutor:
    """Execute individual tasks through registered agents."""

    def __init__(
        self,
        agents: AgentRegistry,
        settings: Settings,
    ) -> None:
        self._agents = agents
        self._settings = settings

    async def execute(
        self,
        task: TaskDefinition,
        request: OrchestrationRequest,
        dependency_outputs: tuple[str, ...] = (),
    ) -> TaskResult:
        """Execute a task with bounded retries and timeout protection."""

        started_at = perf_counter()
        attempts = 0
        input_tokens = 0
        output_tokens = 0

        budget = get_current_budget()

        try:
            agent = self._agents.get(task.role)

            agent_request = AgentRequest(
                task=task,
                objective=request.objective,
                evidence=request.evidence,
                dependency_outputs=dependency_outputs,
            )

            # KEEP: Apply one deadline across all attempts
            # and retry delays rather than resetting it per attempt.
            async with asyncio.timeout(self._settings.task_timeout_seconds):
                while True:
                    # KEEP: Reserve budget before every attempt,
                    # including retries.
                    if budget is not None:
                        budget.reserve_call()

                    attempts += 1

                    try:
                        response = await agent.execute(agent_request)

                    except ProviderError as exc:
                        if exc.usage is not None:
                            input_tokens += exc.usage.input_tokens
                            output_tokens += exc.usage.output_tokens

                            if budget is not None:
                                budget.record_usage(exc.usage)

                        if not isinstance(exc, TransientProviderError):
                            raise

                        if attempts > self._settings.max_retries:
                            raise

                        await asyncio.sleep(calculate_retry_delay(attempts))

                    else:
                        input_tokens += response.usage.input_tokens
                        output_tokens += response.usage.output_tokens

                        if budget is not None:
                            budget.record_usage(response.usage)

                        return TaskResult(
                            task_id=task.task_id,
                            role=task.role,
                            status=TaskStatus.COMPLETED,
                            output=response.content,
                            usage=TokenUsage(
                                input_tokens=input_tokens,
                                output_tokens=output_tokens,
                            ),
                            duration_seconds=perf_counter() - started_at,
                            attempts=attempts,
                        )

        except BudgetExceededError:
            error = "Execution budget exhausted."

        except TimeoutError:
            error = "Task execution timed out."

        except OrchestrationError:
            error = "Task execution failed."

        return TaskResult(
            task_id=task.task_id,
            role=task.role,
            status=TaskStatus.FAILED,
            error=error,
            usage=TokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            duration_seconds=perf_counter() - started_at,
            attempts=attempts,
        )
