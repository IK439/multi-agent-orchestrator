from orchestrator.exceptions import PermanentProviderError
from orchestrator.providers.base import AIProvider


class ProviderRegistry:
    """Manage registered AI providers."""

    def __init__(self) -> None:
        self._providers: dict[str, AIProvider] = {}

    def register(self, provider: AIProvider) -> None:
        """Register an AI provider."""

        if provider.name in self._providers:
            raise PermanentProviderError("Provider is already registered.")

        self._providers[provider.name] = provider

    def get(self, name: str) -> AIProvider:
        """Retrieve a registered AI provider."""

        provider = self._providers.get(name)

        if provider is None:
            raise PermanentProviderError("Requested provider is not registered.")

        return provider

    def available(self) -> tuple[str, ...]:
        """Return the names of registered providers."""

        return tuple(sorted(self._providers))
