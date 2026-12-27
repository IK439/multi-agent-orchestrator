import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
from anthropic import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncAnthropic,
    RateLimitError,
)
from anthropic.types import TextBlock

from orchestrator.exceptions import (
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.providers.anthropic import AnthropicProvider
from orchestrator.providers.models import ProviderRequest
from orchestrator.results import TokenUsage


@pytest.fixture
def client() -> Mock:
    mock = Mock(spec=AsyncAnthropic)
    mock.messages = Mock()
    mock.messages.create = AsyncMock()
    mock.close = AsyncMock()
    return mock


@pytest.fixture
def provider(client: Mock) -> AnthropicProvider:
    return AnthropicProvider(client)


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
    stop_reason: str = "end_turn",
    content: str = "Analysis completed.",
    model: str = "test-model",
    input_tokens: int = 100,
    output_tokens: int = 50,
    cache_creation_tokens: int | None = None,
    cache_read_tokens: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        model=model,
        content=[TextBlock(type="text", text=content)],
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation_tokens,
            cache_read_input_tokens=cache_read_tokens,
        ),
    )


def test_provider_name(provider: AnthropicProvider) -> None:
    assert provider.name == "anthropic"


@pytest.mark.asyncio
async def test_successful_generation(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.messages.create.return_value = make_response()

    result = await provider.generate(request_data)

    assert result.provider == "anthropic"
    assert result.model == "test-model"
    assert result.content == "Analysis completed."
    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 50
    assert result.usage.total_tokens == 150

    client.messages.create.assert_awaited_once_with(
        model="test-model",
        system="You are a researcher.",
        messages=[
            {
                "role": "user",
                "content": "Analyse the evidence.",
            }
        ],
        max_tokens=1000,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("creation", "read", "expected"),
    [
        (None, None, 100),
        (20, None, 120),
        (None, 30, 130),
        (20, 30, 150),
        (0, 0, 100),
    ],
)
async def test_cached_token_accounting(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
    creation: int | None,
    read: int | None,
    expected: int,
) -> None:
    client.messages.create.return_value = make_response(
        cache_creation_tokens=creation,
        cache_read_tokens=read,
    )

    result = await provider.generate(request_data)

    assert result.usage.input_tokens == expected
    assert result.usage.total_tokens == expected + 50


@pytest.mark.asyncio
async def test_multiple_text_blocks(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    response = make_response()
    response.content = [
        TextBlock(type="text", text="First paragraph."),
        TextBlock(type="text", text="Second paragraph."),
    ]
    client.messages.create.return_value = response

    result = await provider.generate(request_data)

    assert result.content == "First paragraph.\nSecond paragraph."


@pytest.mark.asyncio
async def test_non_text_blocks_are_ignored(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    response = make_response()
    response.content = [
        SimpleNamespace(type="thinking"),
        TextBlock(type="text", text="Final answer."),
    ]
    client.messages.create.return_value = response

    result = await provider.generate(request_data)

    assert result.content == "Final answer."


@pytest.mark.asyncio
async def test_missing_text_blocks(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    response = make_response()
    response.content = []
    client.messages.create.return_value = response

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is not None
    assert error.value.usage.total_tokens == 150


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_reason",
    ["max_tokens", "tool_use", "stop_sequence", "refusal"],
)
async def test_incomplete_response_preserves_usage(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
    stop_reason: str,
) -> None:
    client.messages.create.return_value = make_response(
        stop_reason=stop_reason,
        cache_creation_tokens=20,
        cache_read_tokens=30,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage == TokenUsage(
        input_tokens=150,
        output_tokens=50,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["", " ", "\n\t"])
async def test_empty_content_preserves_usage(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
    content: str,
) -> None:
    client.messages.create.return_value = make_response(
        content=content,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is not None
    assert error.value.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_invalid_token_usage(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.messages.create.return_value = make_response(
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
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
    model: str,
    content: str,
) -> None:
    client.messages.create.return_value = make_response(
        model=model,
        content=content,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is not None
    assert error.value.usage.total_tokens == 150


@pytest.mark.asyncio
async def test_connection_error_is_transient(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.messages.create.side_effect = APIConnectionError(
        request=httpx2.Request("POST", "https://example.com"),
    )

    with pytest.raises(TransientProviderError) as error:
        await provider.generate(request_data)

    assert error.value.usage is None
    client.messages.create.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code",
    [408, 409, 429, 500, 502, 503, 504, 529],
)
async def test_transient_status_errors(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
    status_code: int,
) -> None:
    response = httpx2.Response(
        status_code,
        request=httpx2.Request("POST", "https://example.com"),
    )

    error_type = RateLimitError if status_code == 429 else APIStatusError

    client.messages.create.side_effect = error_type(
        "Sensitive provider details.",
        response=response,
        body=None,
    )

    with pytest.raises(TransientProviderError) as error:
        await provider.generate(request_data)

    assert str(error.value) == "Anthropic temporarily unavailable."
    assert error.value.usage is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422],
)
async def test_permanent_status_errors(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
    status_code: int,
) -> None:
    response = httpx2.Response(
        status_code,
        request=httpx2.Request("POST", "https://example.com"),
    )

    client.messages.create.side_effect = APIStatusError(
        "Sensitive provider details.",
        response=response,
        body=None,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert str(error.value) == "Anthropic rejected the request."
    assert error.value.usage is None


@pytest.mark.asyncio
async def test_generic_api_error(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.messages.create.side_effect = APIError(
        "Sensitive provider details.",
        request=httpx2.Request("POST", "https://example.com"),
        body=None,
    )

    with pytest.raises(PermanentProviderError) as error:
        await provider.generate(request_data)

    assert str(error.value) == "Anthropic request failed."
    assert error.value.usage is None


@pytest.mark.asyncio
async def test_cancellation_propagates(
    provider: AnthropicProvider,
    client: Mock,
    request_data: ProviderRequest,
) -> None:
    client.messages.create.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await provider.generate(request_data)


@pytest.mark.asyncio
async def test_close_releases_client(
    provider: AnthropicProvider,
    client: Mock,
) -> None:
    await provider.close()

    client.close.assert_awaited_once_with()
