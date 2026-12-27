from abc import ABC, abstractmethod

from orchestrator.providers.models import ProviderRequest, ProviderResponse


class AIProvider(ABC):
    """Define the common contract for AI providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider identifier."""
        ...

    @abstractmethod
    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        """Generate a response using the supplied request."""
        ...

    @abstractmethod
    async def close(self) -> None:
        """Release provider resources."""
        ...
