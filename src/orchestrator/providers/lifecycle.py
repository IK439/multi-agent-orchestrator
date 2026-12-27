from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager

from orchestrator.config import Settings
from orchestrator.exceptions import PermanentProviderError
from orchestrator.providers.factory import (
    create_anthropic_provider,
    create_openai_provider,
)
from orchestrator.providers.registry import ProviderRegistry
from orchestrator.providers.settings import ProviderSettings


@asynccontextmanager
async def provider_lifecycle(
    settings: Settings,
    credentials: ProviderSettings,
) -> AsyncGenerator[ProviderRegistry, None]:
    """Manage provider initialisation and resource cleanup."""

    registry = ProviderRegistry()

    async with AsyncExitStack() as stack:
        if credentials.openai_api_key is not None:
            openai_provider = create_openai_provider(
                api_key=credentials.openai_api_key.get_secret_value(),
                timeout_seconds=settings.task_timeout_seconds,
            )

            stack.push_async_callback(openai_provider.close)
            registry.register(openai_provider)

        if credentials.anthropic_api_key is not None:
            anthropic_provider = create_anthropic_provider(
                api_key=credentials.anthropic_api_key.get_secret_value(),
                timeout_seconds=settings.task_timeout_seconds,
            )

            stack.push_async_callback(anthropic_provider.close)
            registry.register(anthropic_provider)

        if not registry.available():
            raise PermanentProviderError("No AI providers are configured.")

        yield registry
