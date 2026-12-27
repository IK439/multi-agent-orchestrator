from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class ResearcherAgent(SpecialisedAgent):
    """Extract relevant information from supplied evidence."""

    def __init__(
        self,
        providers: ProviderRegistry,
        provider: str,
        model: str,
    ) -> None:
        definition = AgentDefinition(
            role=AgentRole.RESEARCHER,
            instructions=(
                "You are a research agent. "
                "Extract information relevant to the assigned task "
                "from the supplied evidence and dependency outputs. "
                "Distinguish supported facts from assumptions. "
                "Identify missing, conflicting or insufficient evidence. "
                "Do not fabricate facts, sources or citations. "
                "Do not claim to have accessed external sources."
            ),
            provider=provider,
            model=model,
            max_output_tokens=4096,
        )

        super().__init__(definition, providers)
