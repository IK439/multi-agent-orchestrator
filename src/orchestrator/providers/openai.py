from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from orchestrator.exceptions import (
    PermanentProviderError,
    TransientProviderError,
)
from orchestrator.providers.base import AIProvider
from orchestrator.providers.models import ProviderRequest, ProviderResponse
from orchestrator.results import TokenUsage


class OpenAIProvider(AIProvider):
    """Implement asynchronous communication with OpenAI."""

    def __init__(self, client: AsyncOpenAI) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "openai"

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Generate and normalise an OpenAI response."""

        try:
            response = await self._client.responses.create(
                model=request.model,
                instructions=request.system_prompt,
                input=request.user_prompt,
                max_output_tokens=request.max_output_tokens,
                store=False,
            )

        except (APIConnectionError, RateLimitError) as exc:
            # Avoid exposing provider error details to callers.
            raise TransientProviderError("OpenAI temporarily unavailable.") from exc

        except APIStatusError as exc:
            if exc.status_code in (408, 409) or exc.status_code >= 500:
                raise TransientProviderError("OpenAI temporarily unavailable.") from exc

            raise PermanentProviderError("OpenAI rejected the request.") from exc

        except APIError as exc:
            raise PermanentProviderError("OpenAI request failed.") from exc

        usage: TokenUsage | None = None

        try:
            if response.usage is not None:
                usage = TokenUsage(
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                )

            if response.status != "completed":
                raise PermanentProviderError(
                    "OpenAI returned an incomplete response.",
                    usage=usage,
                )

            if not response.output_text.strip() or usage is None:
                raise PermanentProviderError(
                    "OpenAI returned an invalid response.",
                    usage=usage,
                )

            return ProviderResponse(
                provider=self.name,
                model=response.model,
                content=response.output_text,
                usage=usage,
            )

        except ValidationError as exc:
            raise PermanentProviderError(
                "OpenAI response validation failed.",
                usage=usage,
            ) from exc

    async def close(self) -> None:
        """Release OpenAI client resources."""
        await self._client.close()
