import argparse
import asyncio

from pydantic import ValidationError

from orchestrator.agents.factory import create_agent_registry
from orchestrator.config import Settings
from orchestrator.engine import OrchestrationEngine
from orchestrator.exceptions import InvalidAgentOutputError, OrchestrationError, PlanValidationError
from orchestrator.execution import ExecutionStatus
from orchestrator.executor import TaskExecutor
from orchestrator.models import AgentRole
from orchestrator.planning import PlanningService
from orchestrator.plans import ExecutionPlan
from orchestrator.providers.lifecycle import provider_lifecycle
from orchestrator.providers.settings import ProviderSettings
from orchestrator.requests import OrchestrationRequest
from orchestrator.revision import RevisionService
from orchestrator.routing import ExecutionStrategy, RoutingDecision
from orchestrator.scheduler import TaskScheduler


class DiagnosticPlanningService(PlanningService):
    """Report sanitised planning failures during live validation."""

    async def route(
        self,
        request: OrchestrationRequest,
    ) -> RoutingDecision:
        try:
            return await super().route(request)

        except InvalidAgentOutputError as exc:
            print(f"Routing failure: {exc}")

            if isinstance(exc.__cause__, ValidationError):
                for error in exc.__cause__.errors():
                    print(f"Validation error type: {error['type']}")

                    supplied = error.get("input")

                    if isinstance(supplied, str):
                        print(f"Markdown wrapper detected: {supplied.strip().startswith('```')}")

            raise

    async def create_plan(
        self,
        request: OrchestrationRequest,
        decision: RoutingDecision,
    ) -> ExecutionPlan:
        try:
            print(f"Selected strategy: {decision.strategy.value}")

            if decision.strategy != ExecutionStrategy.PARALLEL:
                raise InvalidAgentOutputError("Live validation requires a parallel strategy.")
            return await super().create_plan(request, decision)

        except (InvalidAgentOutputError, PlanValidationError) as exc:
            print(f"Planning failure: {exc}")

            if isinstance(exc.__cause__, ValidationError):
                for error in exc.__cause__.errors(include_input=False):
                    print(f"Validation error type: {error['type']}")

            raise


async def validate_provider(
    provider_name: str,
    model: str,
) -> bool:
    """Validate orchestration using a real AI provider."""

    settings = Settings(
        max_tasks=3,
        max_concurrency=2,
        max_revisions=0,
        max_retries=0,
        max_provider_calls=5,
        max_total_tokens=12_000,
    )

    configured = ProviderSettings()

    credentials = ProviderSettings(
        openai_api_key=(configured.openai_api_key if provider_name == "openai" else None),
        anthropic_api_key=(configured.anthropic_api_key if provider_name == "anthropic" else None),
    )

    try:
        async with provider_lifecycle(settings, credentials) as providers:
            agents = create_agent_registry(
                providers,
                provider_name,
                model,
            )

            executor = TaskExecutor(agents, settings)

            engine = OrchestrationEngine(
                DiagnosticPlanningService(agents, settings),
                TaskScheduler(executor, settings),
                RevisionService(executor, settings),
                settings,
            )

            request = OrchestrationRequest(
                objective=(
                    "Delegate extraction of the north warehouse identifier "
                    "to a research agent and extraction of the south "
                    "warehouse identifier to an analytical agent. "
                    "These tasks must execute independently. "
                    "Then use a writing agent to consolidate both findings. "
                    "Include both identifiers exactly as written."
                ),
                evidence=(
                    "The north warehouse identifier is ALPHA-17.",
                    "The south warehouse identifier is BRAVO-23.",
                ),
            )

            result = await engine.execute(request)

    except OrchestrationError:
        print("Provider initialisation or orchestration failed.")
        return False

    print(f"Provider: {provider_name}")
    print(f"Model: {model}")
    print(f"Execution status: {result.status.value}")
    print(f"Provider attempts: {result.provider_calls}")
    print(f"Input tokens: {result.usage.input_tokens}")
    print(f"Output tokens: {result.usage.output_tokens}")
    print(f"Total reported tokens: {result.usage.total_tokens}")
    print(f"Duration: {result.duration_seconds:.2f} seconds")

    for task in result.task_results:
        print(f"Agent: {task.role.value}, status: {task.status.value}")

    if result.status != ExecutionStatus.COMPLETED:
        print("Validation failed: execution did not complete.")
        return False

    roles = {task.role for task in result.task_results}

    expected_roles = {
        AgentRole.RESEARCHER,
        AgentRole.ANALYST,
        AgentRole.WRITER,
    }

    if not expected_roles.issubset(roles):
        print("Validation failed: expected specialists were not executed.")
        return False

    output = result.final_output

    if output is None:
        print("Validation failed: no final output.")
        return False

    if "ALPHA-17" not in output or "BRAVO-23" not in output:
        print("Validation failed: expected evidence is missing.")
        return False

    print("Live provider validation passed.")
    return True


def main() -> None:
    """Read command-line arguments and run live validation."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        required=True,
    )

    parser.add_argument("--model", required=True)

    args = parser.parse_args()

    try:
        passed = asyncio.run(validate_provider(args.provider, args.model))

    except Exception:
        print("Unexpected validation failure.")
        passed = False

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
