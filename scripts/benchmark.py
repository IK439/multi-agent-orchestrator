import asyncio
import json
from statistics import median
from time import perf_counter

from orchestrator.agents.factory import create_agent_registry
from orchestrator.config import Settings
from orchestrator.engine import OrchestrationEngine
from orchestrator.execution import ExecutionStatus
from orchestrator.executor import TaskExecutor
from orchestrator.planning import PlanningService
from orchestrator.providers.base import AIProvider
from orchestrator.providers.models import ProviderRequest, ProviderResponse
from orchestrator.providers.registry import ProviderRegistry
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TokenUsage
from orchestrator.revision import RevisionService
from orchestrator.scheduler import TaskScheduler

ITERATIONS = 20
WARMUP_ITERATIONS = 2
SIMULATED_DELAY_SECONDS = 0.02


class BenchmarkProvider(AIProvider):
    """Simulate predictable AI provider latency and responses."""

    @property
    def name(self) -> str:
        return "benchmark"

    async def generate(
        self,
        request: ProviderRequest,
    ) -> ProviderResponse:
        await asyncio.sleep(SIMULATED_DELAY_SECONDS)

        instructions = request.system_prompt.lower()

        if "routing agent" in instructions:
            content = json.dumps(
                {
                    "strategy": "parallel",
                    "selected_role": None,
                    "reasoning": "Independent tasks can execute concurrently.",
                }
            )

        elif "planning agent" in instructions:
            content = json.dumps(
                {
                    "tasks": [
                        {
                            "task_id": "research",
                            "role": "researcher",
                            "description": "Extract evidence.",
                            "dependencies": [],
                        },
                        {
                            "task_id": "analyse",
                            "role": "analyst",
                            "description": "Assess evidence.",
                            "dependencies": [],
                        },
                        {
                            "task_id": "write",
                            "role": "writer",
                            "description": "Combine findings.",
                            "dependencies": ["research", "analyse"],
                        },
                    ]
                }
            )

        elif "research agent" in instructions:
            content = "Research result."

        elif "analytical agent" in instructions:
            content = "Analysis result."

        elif "writing agent" in instructions:
            payload = json.loads(request.user_prompt)

            if payload["dependency_outputs"] != [
                "Research result.",
                "Analysis result.",
            ]:
                raise RuntimeError("Benchmark dependency validation failed.")

            content = "Final answer."

        else:
            raise RuntimeError("Unexpected benchmark agent role.")

        return ProviderResponse(
            provider=self.name,
            model=request.model,
            content=content,
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
            ),
        )

    async def close(self) -> None:
        return None


def create_engine(concurrency: int) -> OrchestrationEngine:
    """Construct an engine using a simulated provider."""

    settings = Settings(
        max_concurrency=concurrency,
        max_retries=0,
        max_provider_calls=5,
    )

    providers = ProviderRegistry()
    providers.register(BenchmarkProvider())

    agents = create_agent_registry(
        providers,
        "benchmark",
        "simulated-model",
    )

    executor = TaskExecutor(agents, settings)

    return OrchestrationEngine(
        PlanningService(agents, settings),
        TaskScheduler(executor, settings),
        RevisionService(executor, settings),
        settings,
    )


async def benchmark(concurrency: int) -> list[float]:
    """Measure orchestration execution duration."""

    engine = create_engine(concurrency)

    request = OrchestrationRequest(
        objective="Research, analyse and consolidate supplied evidence.",
        evidence=("Synthetic benchmark evidence.",),
    )

    durations: list[float] = []

    for iteration in range(ITERATIONS + WARMUP_ITERATIONS):
        started_at = perf_counter()

        result = await engine.execute(request)

        elapsed = perf_counter() - started_at

        # Reject incorrect executions rather than
        # treating failed work as a performance improvement.
        if (
            result.status != ExecutionStatus.COMPLETED
            or result.final_output != "Final answer."
            or result.provider_calls != 5
            or result.usage.total_tokens != 75
        ):
            raise RuntimeError("Benchmark execution failed validation.")

        # Exclude warm-up executions from measurements.
        if iteration >= WARMUP_ITERATIONS:
            durations.append(elapsed)

    return durations


async def main() -> None:
    """Compare serial and concurrent execution performance."""

    serial = await benchmark(concurrency=1)
    parallel = await benchmark(concurrency=2)

    serial_median = median(serial)
    parallel_median = median(parallel)

    speedup = serial_median / parallel_median

    print(f"Iterations per configuration: {ITERATIONS}")
    print(f"Serial median: {serial_median * 1000:.2f} ms")
    print(f"Parallel median: {parallel_median * 1000:.2f} ms")
    print(f"Concurrency speedup: {speedup:.2f}x")
    print("All benchmark executions passed validation.")


if __name__ == "__main__":
    asyncio.run(main())
