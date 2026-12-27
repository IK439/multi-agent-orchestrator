import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import ValidationError

from orchestrator.agents.factory import create_agent_registry
from orchestrator.api.limiter import ExecutionCapacityError, ExecutionLimiter
from orchestrator.api.security import authenticate_request, read_json_body
from orchestrator.api.settings import APISettings
from orchestrator.config import Settings
from orchestrator.engine import OrchestrationEngine
from orchestrator.execution import ExecutionResult
from orchestrator.executor import TaskExecutor
from orchestrator.planning import PlanningService
from orchestrator.providers.lifecycle import provider_lifecycle
from orchestrator.providers.settings import ProviderSettings
from orchestrator.requests import OrchestrationRequest
from orchestrator.revision import RevisionService
from orchestrator.scheduler import TaskScheduler

logger = logging.getLogger(__name__)

REQUEST_BODY_TIMEOUT_SECONDS = 10.0


def create_app(
    api_settings: APISettings | None = None,
    settings: Settings | None = None,
    credentials: ProviderSettings | None = None,
) -> FastAPI:
    """Create a configured orchestration HTTP application."""

    # Required settings are loaded from environment variables at runtime.
    config = api_settings if api_settings is not None else APISettings()  # type: ignore[call-arg]
    runtime = settings if settings is not None else Settings()
    secrets = credentials if credentials is not None else ProviderSettings()

    limiter = ExecutionLimiter(config.max_concurrent_executions)

    engine: OrchestrationEngine | None = None

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        """Initialise and release application resources."""

        nonlocal engine

        async with provider_lifecycle(runtime, secrets) as providers:
            agents = create_agent_registry(
                providers,
                config.provider,
                config.model,
            )

            executor = TaskExecutor(agents, runtime)

            engine = OrchestrationEngine(
                PlanningService(agents, runtime),
                TaskScheduler(executor, runtime),
                RevisionService(executor, runtime),
                runtime,
            )

            try:
                yield

            finally:
                engine = None

    app = FastAPI(
        title="Multi-Agent Orchestrator",
        lifespan=lifespan,
        debug=False,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Report application readiness."""

        if engine is None:
            raise HTTPException(
                status_code=503,
                detail="Application unavailable.",
            )

        return {"status": "ok"}

    @app.post("/v1/orchestrate")
    async def orchestrate(request: Request) -> ExecutionResult:
        """Authenticate and execute an orchestration request."""

        authenticate_request(request, config.api_key)

        active_engine = engine

        if active_engine is None:
            raise HTTPException(
                status_code=503,
                detail="Application unavailable.",
            )

        try:
            with limiter.acquire():
                try:
                    async with asyncio.timeout(REQUEST_BODY_TIMEOUT_SECONDS):
                        body = await read_json_body(
                            request,
                            config.max_request_bytes,
                        )

                except TimeoutError:
                    raise HTTPException(
                        status_code=408,
                        detail="Request body timed out.",
                    ) from None

                try:
                    orchestration_request = OrchestrationRequest.model_validate_json(body)

                except ValidationError:
                    # Do not expose validation errors containing
                    # potentially sensitive submitted request data.
                    raise HTTPException(
                        status_code=422,
                        detail="Invalid orchestration request.",
                    ) from None

                try:
                    return await active_engine.execute(
                        orchestration_request,
                    )

                except Exception:
                    logger.error("Unexpected orchestration execution failure.")

                    raise HTTPException(
                        status_code=500,
                        detail="Orchestration failed.",
                    ) from None

        except ExecutionCapacityError:
            raise HTTPException(
                status_code=429,
                detail="Execution capacity exhausted.",
                headers={"Retry-After": "1"},
            ) from None

    return app
