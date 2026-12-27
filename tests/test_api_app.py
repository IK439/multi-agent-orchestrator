import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI, Request
from pydantic import SecretStr

from orchestrator.api.app import create_app
from orchestrator.api.settings import APISettings
from orchestrator.config import Settings
from orchestrator.engine import OrchestrationEngine
from orchestrator.execution import ExecutionResult, ExecutionStatus
from orchestrator.providers.base import AIProvider
from orchestrator.providers.models import ProviderRequest, ProviderResponse
from orchestrator.providers.registry import ProviderRegistry
from orchestrator.providers.settings import ProviderSettings
from orchestrator.requests import OrchestrationRequest
from orchestrator.results import TokenUsage

TEST_KEY = "a" * 32
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_KEY}"}
PAYLOAD = {"objective": "Analyse supplied evidence."}


class StubProvider(AIProvider):
    """Simulate provider responses without external requests."""

    @property
    def name(self) -> str:
        return "openai"

    async def generate(
        self,
        request: ProviderRequest,
    ) -> ProviderResponse:
        if "routing agent" in request.system_prompt.lower():
            content = json.dumps(
                {
                    "strategy": "direct",
                    "selected_role": "writer",
                    "reasoning": "One specialist is sufficient.",
                }
            )
        else:
            content = "Final answer."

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


@pytest.fixture(autouse=True)
def mock_provider_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def fake_lifecycle(
        settings: Settings,
        credentials: ProviderSettings,
    ) -> AsyncGenerator[ProviderRegistry, None]:
        providers = ProviderRegistry()
        providers.register(StubProvider())

        yield providers

    monkeypatch.setattr(
        "orchestrator.api.app.provider_lifecycle",
        fake_lifecycle,
    )


@pytest.fixture
def app() -> FastAPI:
    return create_app(
        api_settings=APISettings(
            api_key=SecretStr(TEST_KEY),
            provider="openai",
            model="test-model",
            max_request_bytes=1024,
            max_concurrent_executions=1,
        ),
        settings=Settings(),
        credentials=ProviderSettings(),
    )


@asynccontextmanager
async def make_client(
    app: FastAPI,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        yield client


@pytest.mark.asyncio
async def test_health_endpoint(app: FastAPI) -> None:
    async with make_client(app) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_health_before_startup(app: FastAPI) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_application_unavailable_before_startup(
    app: FastAPI,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers=AUTH_HEADERS,
            json=PAYLOAD,
        )

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_application_unavailable_after_shutdown(
    app: FastAPI,
) -> None:
    async with make_client(app) as client:
        response = await client.get("/health")

        assert response.status_code == 200

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_successful_orchestration(app: FastAPI) -> None:
    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers=AUTH_HEADERS,
            json=PAYLOAD,
        )

    assert response.status_code == 200

    result = ExecutionResult.model_validate_json(response.content)

    assert result.status == ExecutionStatus.COMPLETED
    assert result.final_output == "Final answer."
    assert result.provider_calls == 2
    assert result.usage.total_tokens == 30


@pytest.mark.asyncio
async def test_missing_authentication(app: FastAPI) -> None:
    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            json=PAYLOAD,
        )

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication failed."}


@pytest.mark.asyncio
async def test_incorrect_authentication(app: FastAPI) -> None:
    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers={"Authorization": "Bearer invalid"},
            json=PAYLOAD,
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_unauthenticated_request_does_not_read_body(
    app: FastAPI,
) -> None:
    async with make_client(app) as client:
        with patch("orchestrator.api.app.read_json_body") as reader:
            response = await client.post(
                "/v1/orchestrate",
                json=PAYLOAD,
            )

            reader.assert_not_awaited()

    assert response.status_code == 401


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"Invalid JSON",
        b"{}",
        b'{"objective": ""}',
        b'{"objective": 123}',
        b'{"objective": "Research.", "unexpected": true}',
    ],
)
@pytest.mark.asyncio
async def test_invalid_orchestration_request(
    app: FastAPI,
    content: bytes,
) -> None:
    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers={
                **AUTH_HEADERS,
                "Content-Type": "application/json",
            },
            content=content,
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid orchestration request."}


@pytest.mark.asyncio
async def test_oversized_request(app: FastAPI) -> None:
    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers=AUTH_HEADERS,
            json={"objective": "x" * 2000},
        )

    assert response.status_code == 413


@pytest.mark.asyncio
async def test_unsupported_media_type(app: FastAPI) -> None:
    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers={
                **AUTH_HEADERS,
                "Content-Type": "text/plain",
            },
            content="Research.",
        )

    assert response.status_code == 415


@pytest.mark.asyncio
async def test_request_timeout(app: FastAPI) -> None:
    async def delayed_body(
        request: Request,
        max_bytes: int,
    ) -> bytes:
        await asyncio.Event().wait()

        raise AssertionError("Timed-out request continued.")

    async with make_client(app) as client:
        with (
            patch(
                "orchestrator.api.app.REQUEST_BODY_TIMEOUT_SECONDS",
                0.01,
            ),
            patch(
                "orchestrator.api.app.read_json_body",
                side_effect=delayed_body,
            ),
        ):
            response = await client.post(
                "/v1/orchestrate",
                headers=AUTH_HEADERS,
                json=PAYLOAD,
            )

        subsequent = await client.post(
            "/v1/orchestrate",
            headers=AUTH_HEADERS,
            json=PAYLOAD,
        )

    assert response.status_code == 408
    assert subsequent.status_code == 200


@pytest.mark.asyncio
async def test_unexpected_errors_are_sanitised(
    app: FastAPI,
    caplog: pytest.LogCaptureFixture,
) -> None:
    private_message = "Sensitive internal provider information."

    async with make_client(app) as client:
        with patch.object(
            OrchestrationEngine,
            "execute",
            side_effect=RuntimeError(private_message),
        ):
            response = await client.post(
                "/v1/orchestrate",
                headers=AUTH_HEADERS,
                json=PAYLOAD,
            )

        subsequent = await client.post(
            "/v1/orchestrate",
            headers=AUTH_HEADERS,
            json=PAYLOAD,
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Orchestration failed."}
    assert private_message not in response.text
    assert private_message not in caplog.text
    assert subsequent.status_code == 200


@pytest.mark.asyncio
async def test_concurrency_limit(app: FastAPI) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_execution(
        request: OrchestrationRequest,
    ) -> ExecutionResult:
        started.set()
        await release.wait()

        return ExecutionResult(
            execution_id="test-execution",
            status=ExecutionStatus.COMPLETED,
            final_output="Final answer.",
            duration_seconds=0.1,
        )

    async with make_client(app) as client:
        with patch.object(
            OrchestrationEngine,
            "execute",
            side_effect=slow_execution,
        ):
            first = asyncio.create_task(
                client.post(
                    "/v1/orchestrate",
                    headers=AUTH_HEADERS,
                    json=PAYLOAD,
                )
            )

            try:
                await asyncio.wait_for(started.wait(), timeout=1.0)

                second = await client.post(
                    "/v1/orchestrate",
                    headers=AUTH_HEADERS,
                    json=PAYLOAD,
                )

                assert second.status_code == 429
                assert second.headers["Retry-After"] == "1"

            finally:
                release.set()
                completed = await asyncio.wait_for(
                    first,
                    timeout=1.0,
                )

            assert completed.status_code == 200

            third = await client.post(
                "/v1/orchestrate",
                headers=AUTH_HEADERS,
                json=PAYLOAD,
            )

            assert third.status_code == 200


@pytest.mark.parametrize(
    "path",
    ["/docs", "/redoc", "/openapi.json"],
)
@pytest.mark.asyncio
async def test_public_documentation_disabled(
    app: FastAPI,
    path: str,
) -> None:
    async with make_client(app) as client:
        response = await client.get(path)

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_factory_loads_environment_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_API_API_KEY", TEST_KEY)
    monkeypatch.setenv("ORCHESTRATOR_API_PROVIDER", "openai")
    monkeypatch.setenv("ORCHESTRATOR_API_MODEL", "test-model")

    app = create_app()

    async with make_client(app) as client:
        response = await client.post(
            "/v1/orchestrate",
            headers=AUTH_HEADERS,
            json=PAYLOAD,
        )

    assert response.status_code == 200
