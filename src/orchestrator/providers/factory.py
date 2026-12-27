from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from orchestrator.providers.anthropic import AnthropicProvider
from orchestrator.providers.openai import OpenAIProvider


def create_openai_provider(
    api_key: str,
    timeout_seconds: float,
) -> OpenAIProvider:
    """Create a configured OpenAI provider."""

    # Disable SDK retries so the orchestration engine
    # retains control over retries and provider-call budgets.
    client = AsyncOpenAI(
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=0,
    )

    return OpenAIProvider(client)


def create_anthropic_provider(
    api_key: str,
    timeout_seconds: float,
) -> AnthropicProvider:
    """Create a configured Anthropic provider."""

    client = AsyncAnthropic(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    return AnthropicProvider(client)
