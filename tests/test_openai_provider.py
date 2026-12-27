import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncOpenAI,
    RateLimitError,
)

from orchestrator.exceptions import (
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.providers.models import ProviderRequest
from orchestrator.providers.openai import OpenAIProvider
from orchestrator.results import TokenUsage


@pytest.fixture
def client() -> Mock:
    mock = Mock(spec=AsyncOpenAI)
    mock.responses = Mock()
    mock.responses.create = AsyncMock()
    mock.close = AsyncMock()
    return mock


@pytest.fixture
def provider(client: Mock) -> OpenAIProvider:
    return OpenAIProvider(client)


@pytest.fixture
def request_data() -> ProviderRequest:
    return ProviderRequest(
        model="test-model",
        system_prompt="You are a researcher.",
        user_prompt="Analyse the evidence.",
        max_output_tokens=1000,
    )


def make_response(
    *,
    status: str = "completed",
    content: str = "Analysis completed.",
    model: str = "test-model",
    usage_available: bool = True,
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> SimpleNamespace:
    return SimpleNamespace(
        status=status,
        model=model,
        output_text=content,
        usage=(
            SimpleNamespace(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            if usage_available
            else None
        ),
    )


def test_provider_name(provider: OpenAIProvider) -> None:
    assert provider.name == "openai"


@pytest.mark.asyncio
async def test_successful_generation(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.return_value = make_response()

    result = await provider.generate(request_data)

    assert result.provider == "openai"
    assert result.model == "test-model"
    assert result.content == "Analysis completed."
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50
    assert result.usage.total_tokens == 150

    client.responses.create.assert_awaited_once_with(
        model="test-model",
        instructions="You are a researcher.",
        input="Analyse the evidence.",
        max_output_tokens=1000,
        store=False,
    )


@pytest.mark.asyncio
async def test_incomplete_response_preserves_usage(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.return_value = make_response(
        status="incomplete",
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage == TokenUsage(
        input_tokens=100,
        output_tokens=50,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["", " ", "\n\t"])
async def test_empty_content_preserves_usage(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
    content: str,
) -> None:
    client.responses.create.return_value = make_response(
        content=content,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is not None
    assert error.value.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_missing_usage(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.return_value = make_response(
        usage_available=False,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is None


@pytest.mark.asyncio
async def test_invalid_token_usage(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.return_value = make_response(
        input_tokens=-1,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "content"),
    [
        ("", "Valid content"),
        ("x" * 201, "Valid content"),
        ("test-model", "x" * 100_001),
    ],
)
async def test_invalid_response_preserves_usage(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
    model: str,
    content: str,
) -> None:
    client.responses.create.return_value = make_response(
        model=model,
        content=content,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is not None
    assert error.value.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_connection_error_is_transient(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.side_effect = APIConnectionError(
        request=httpx2.Request(
            "POST",
            "https://example.com",
        ),
    )

    with pytest.raises(TransientProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is None
    client.responses.create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code",
    [408, 409, 429, 500, 502, 503, 504],
)
async def test_transient_status_errors(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
    status_code: int,
) -> None:
    response = httpx2.Response(
        status_code,
        request=httpx2.Request(
            "POST",
            "https://example.com",
        ),
    )

    error_type = RateLimitError if status_code == 429 else APIStatusError

    client.responses.create.side_effect = error_type(
        "Sensitive provider details.",
        response=response,
        body=None,
    )

    with pytest.raises(TransientProviderError) as error:
        await provider.generate(request_data)

    assert str(error.value) == "OpenAI temporarily unavailable."
    assert error.value.usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422],
)
async def test_permanent_status_errors(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
    status_code: int,
) -> None:
    response = httpx2.Response(
        status_code,
        request=httpx2.Request(
            "POST",
            "https://example.com",
        ),
    )

    client.responses.create.side_effect = APIStatusError(
        "Sensitive provider details.",
        response=response,
        body=None,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert str(error.value) == "OpenAI rejected the request."
    assert error.value.usage is None


@pytest.mark.asyncio
async def test_generic_api_error(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.side_effect = APIError(
        "Sensitive provider details.",
        request=httpx2.Request("POST", "https://example.com"),
        body=None,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert str(error.value) == "OpenAI request failed."
    assert error.value.usage is None


@pytest.mark.asyncio
async def test_cancellation_propagates(
    provider: OpenAIProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.responses.create.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await provider.generate(request_data)


@pytest.mark.asyncio
async def test_close_releases_client(
    provider: OpenAIProvider,
    client: Mock,
) -> None:
    await provider.close()

    client.close.assert_awaited_once_with()
