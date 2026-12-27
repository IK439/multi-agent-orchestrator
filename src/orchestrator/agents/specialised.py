from orchestrator.agents.base import Agent
from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.agents.prompts import build_provider_request
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class SpecialisedAgent(Agent):
    """Provide shared execution behaviour for specialised agents."""

    def __init__(
        self,
        definition: AgentDefinition,
        providers: ProviderRegistry,
    ) -> None:
        self._definition = definition
        self._providers = providers

    @property
    def role(self) -> AgentRole:
        """Return the configured agent role."""
        return self._definition.role

    async def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute a task through the configured AI provider."""

        provider_request = build_provider_request(
            self._definition,
            request,
        )

        provider = self._providers.get(
            self._definition.provider,
        )

        response = await provider.generate(provider_request)

        return AgentResponse(
            content=response.content,
            usage=response.usage,
            provider=response.provider,
            model=response.model,
        )
