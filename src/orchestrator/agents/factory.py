from orchestrator.agents.analyst import AnalystAgent
from orchestrator.agents.critic import CriticAgent
from orchestrator.agents.planner import PlannerAgent
from orchestrator.agents.registry import AgentRegistry
from orchestrator.agents.researcher import ResearcherAgent
from orchestrator.agents.router import RouterAgent
from orchestrator.agents.writer import WriterAgent
from orchestrator.providers.registry import ProviderRegistry


def create_agent_registry(
    providers: ProviderRegistry,
    provider: str,
    model: str,
) -> AgentRegistry:
    """Create a registry containing all specialised agents."""

    # Validate provider availability before constructing agents.
    providers.get(provider)

    registry = AgentRegistry()

    registry.register(RouterAgent(providers, provider, model))
    registry.register(PlannerAgent(providers, provider, model))
    registry.register(ResearcherAgent(providers, provider, model))
    registry.register(AnalystAgent(providers, provider, model))
    registry.register(WriterAgent(providers, provider, model))
    registry.register(CriticAgent(providers, provider, model))

    return registry
