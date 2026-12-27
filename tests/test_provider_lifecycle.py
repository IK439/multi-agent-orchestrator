import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import SecretStr

from orchestrator.config import Settings
from orchestrator.exceptions import PermanentProviderError
from orchestrator.providers.anthropic import AnthropicProvider
from orchestrator.providers.factory import (
    create_anthropic_provider,
    create_openai_provider,
)
from orchestrator.providers.lifecycle import provider_lifecycle
from orchestrator.providers.openai import OpenAIProvider
from orchestrator.providers.settings import ProviderSettings


@pytest.fixture(autouse=True)
def clear_provider_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(
        "ORCHESTRATOR_OPENAI_API_KEY",
        raising=False,
    )
    monkeypatch.delenv(
        "ORCHESTRATOR_ANTHROPIC_API_KEY",
        raising=False,
    )


@pytest.fixture
def settings() -> Settings:
    return Settings(task_timeout_seconds=15.0)


@pytest.fixture
def credentials() -> ProviderSettings:
    return ProviderSettings(
        openai_api_key=SecretStr("test-openai-key"),
        anthropic_api_key=SecretStr("test-anthropic-key"),
    )


def make_provider(name: str) -> Mock:
    provider = Mock()
    provider.name = name
    provider.close = AsyncMock()
    return provider


def test_credentials_are_optional() -> None:
    credentials = ProviderSettings()

    assert credentials.openai_api_key is None
    assert credentials.anthropic_api_key is None


def test_credentials_loaded_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "ORCHESTRATOR_OPENAI_API_KEY",
        "test-openai-key",
    )
    monkeypatch.setenv(
        "ORCHESTRATOR_ANTHROPIC_API_KEY",
        "test-anthropic-key",
    )

    credentials = ProviderSettings()

    assert credentials.openai_api_key is not None
    assert credentials.anthropic_api_key is not None

    assert credentials.openai_api_key.get_secret_value() == "test-openai-key"
    assert credentials.anthropic_api_key.get_secret_value() == "test-anthropic-key"


def test_credentials_are_masked(
    credentials: ProviderSettings,
) -> None:
    representation = repr(credentials)

    assert "test-openai-key" not in representation
    assert "test-anthropic-key" not in representation
    assert "**********" in representation


def test_serialised_credentials_are_masked(
    credentials: ProviderSettings,
) -> None:
    serialised = credentials.model_dump_json()

    assert "test-openai-key" not in serialised
    assert "test-anthropic-key" not in serialised


def test_openai_factory_configuration() -> None:
    with patch(
        "orchestrator.providers.factory.AsyncOpenAI",
    ) as client:
        provider = create_openai_provider(
            api_key="test-openai-key",
            timeout_seconds=15.0,
        )

        assert isinstance(provider, OpenAIProvider)

        client.assert_called_once_with(
            api_key="test-openai-key",
            timeout=15.0,
            max_retries=0,
        )


def test_anthropic_factory_configuration() -> None:
    with patch(
        "orchestrator.providers.factory.AsyncAnthropic",
    ) as client:
        provider = create_anthropic_provider(
            api_key="test-anthropic-key",
            timeout_seconds=15.0,
        )

        assert isinstance(provider, AnthropicProvider)

        client.assert_called_once_with(
            api_key="test-anthropic-key",
            timeout=15.0,
            max_retries=0,
        )


@pytest.mark.asyncio
async def test_no_providers_configured(
    settings: Settings,
) -> None:
    credentials = ProviderSettings()

    with pytest.raises(
        PermanentProviderError,
        match=r"No AI providers are configured\.",
    ):
        async with provider_lifecycle(settings, credentials):
            pytest.fail("Lifecycle should not yield a registry.")


@pytest.mark.asyncio
async def test_openai_only(
    settings: Settings,
) -> None:
    credentials = ProviderSettings(
        openai_api_key=SecretStr("test-openai-key"),
    )
    provider = make_provider("openai")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=provider,
        ) as factory,
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
        ) as anthropic_factory,
    ):
        async with provider_lifecycle(settings, credentials) as registry:
            assert registry.available() == ("openai",)
            assert registry.get("openai") is provider

            provider.close.assert_not_awaited()

        factory.assert_called_once_with(
            api_key="test-openai-key",
            timeout_seconds=15.0,
        )
        anthropic_factory.assert_not_called()

    provider.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_anthropic_only(
    settings: Settings,
) -> None:
    credentials = ProviderSettings(
        anthropic_api_key=SecretStr("test-anthropic-key"),
    )
    provider = make_provider("anthropic")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            return_value=provider,
        ) as factory,
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
        ) as openai_factory,
    ):
        async with provider_lifecycle(settings, credentials) as registry:
            assert registry.available() == ("anthropic",)
            assert registry.get("anthropic") is provider

            provider.close.assert_not_awaited()

        factory.assert_called_once_with(
            api_key="test-anthropic-key",
            timeout_seconds=15.0,
        )
        openai_factory.assert_not_called()

    provider.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_both_providers(
    settings: Settings,
    credentials: ProviderSettings,
) -> None:
    openai = make_provider("openai")
    anthropic = make_provider("anthropic")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=openai,
        ),
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            return_value=anthropic,
        ),
    ):
        async with provider_lifecycle(settings, credentials) as registry:
            assert registry.available() == ("anthropic", "openai")
            assert registry.get("openai") is openai
            assert registry.get("anthropic") is anthropic

            openai.close.assert_not_awaited()
            anthropic.close.assert_not_awaited()

    openai.close.assert_awaited_once_with()
    anthropic.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_partial_startup_failure_closes_existing_provider(
    settings: Settings,
    credentials: ProviderSettings,
) -> None:
    openai = make_provider("openai")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=openai,
        ),
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            side_effect=RuntimeError("Startup failed."),
        ),
        pytest.raises(RuntimeError, match=r"Startup failed\."),
    ):
        async with provider_lifecycle(settings, credentials):
            pytest.fail("Lifecycle should not yield a registry.")

    openai.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_application_failure_closes_providers(
    settings: Settings,
    credentials: ProviderSettings,
) -> None:
    openai = make_provider("openai")
    anthropic = make_provider("anthropic")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=openai,
        ),
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            return_value=anthropic,
        ),
        pytest.raises(RuntimeError, match=r"Application failed\."),
    ):
        async with provider_lifecycle(settings, credentials):
            raise RuntimeError("Application failed.")

    openai.close.assert_awaited_once_with()
    anthropic.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_prevent_other_cleanup(
    settings: Settings,
    credentials: ProviderSettings,
) -> None:
    openai = make_provider("openai")
    anthropic = make_provider("anthropic")

    anthropic.close.side_effect = RuntimeError("Cleanup failed.")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=openai,
        ),
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            return_value=anthropic,
        ),
        pytest.raises(RuntimeError, match=r"Cleanup failed\."),
    ):
        async with provider_lifecycle(settings, credentials):
            pass

    anthropic.close.assert_awaited_once_with()
    openai.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_cancellation_closes_providers(
    settings: Settings,
    credentials: ProviderSettings,
) -> None:
    openai = make_provider("openai")
    anthropic = make_provider("anthropic")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=openai,
        ),
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            return_value=anthropic,
        ),
        pytest.raises(asyncio.CancelledError),
    ):
        async with provider_lifecycle(settings, credentials):
            raise asyncio.CancelledError()

    openai.close.assert_awaited_once_with()
    anthropic.close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_registration_failure_closes_created_provider(
    settings: Settings,
    credentials: ProviderSettings,
) -> None:
    first = make_provider("openai")
    second = make_provider("openai")

    with (
        patch(
            "orchestrator.providers.lifecycle.create_openai_provider",
            return_value=first,
        ),
        patch(
            "orchestrator.providers.lifecycle.create_anthropic_provider",
            return_value=second,
        ),
        pytest.raises(
            PermanentProviderError,
            match=r"Provider is already registered\.",
        ),
    ):
        async with provider_lifecycle(settings, credentials):
            pytest.fail("Lifecycle should not yield a registry.")

    first.close.assert_awaited_once_with()
    second.close.assert_awaited_once_with()
