from anthropic import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncAnthropic,
    RateLimitError,
)
from anthropic.types import TextBlock
from pydantic import ValidationError

from orchestrator.exceptions import (
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.providers.base import AIProvider
from orchestrator.providers.models import ProviderRequest, ProviderResponse
from orchestrator.results import TokenUsage


class AnthropicProvider(AIProvider):
    """Implement asynchronous communication with Anthropic."""

    def __init__(self, client: AsyncAnthropic) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "anthropic"

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Generate and normalise an Anthropic response."""

        try:
            response = await self._client.messages.create(
                model=request.model,
                system=request.system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": request.user_prompt,
                    }
                ],
                max_tokens=request.max_output_tokens,
            )

        except (APIConnectionError, RateLimitError) as exc:
            # Avoid exposing provider error details to callers.
            raise TransientProviderError("Anthropic temporarily unavailable.") from exc

        except APIStatusError as exc:
            if exc.status_code in (408, 409) or exc.status_code >= 500:
                raise TransientProviderError("Anthropic temporarily unavailable.") from exc

            raise PermanentProviderError("Anthropic rejected the request.") from exc

        except APIError as exc:
            raise PermanentProviderError("Anthropic request failed.") from exc

        usage: TokenUsage | None = None

        try:
            usage = TokenUsage(
                input_tokens=response.usage.input_tokens
                + (response.usage.cache_creation_input_tokens or 0)
                + (response.usage.cache_read_input_tokens or 0),
                output_tokens=response.usage.output_tokens,
            )

            if response.stop_reason != "end_turn":
                raise PermanentProviderError(
                    "Anthropic returned an incomplete response.",
                    usage=usage,
                )

            content = "\n".join(
                block.text for block in response.content if isinstance(block, TextBlock)
            )

            if not content.strip():
                raise PermanentProviderError(
                    "Anthropic returned an invalid response.",
                    usage=usage,
                )

            return ProviderResponse(
                provider=self.name,
                model=response.model,
                content=content,
                usage=usage,
            )

        except ValidationError as exc:
            raise PermanentProviderError(
                "Anthropic response validation failed.",
                usage=usage,
            ) from exc

    async def close(self) -> None:
        """Release Anthropic client resources."""
        await self._client.close()
