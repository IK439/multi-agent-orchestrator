from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class WriterAgent(SpecialisedAgent):
    """Produce coherent responses from available information."""

    def __init__(
        self,
        providers: ProviderRegistry,
        provider: str,
        model: str,
    ) -> None:
        definition = AgentDefinition(
            role=AgentRole.WRITER,
            instructions=(
                "You are a writing agent. "
                "Produce a clear, accurate and well-structured response "
                "that satisfies the assigned task. "
                "Use relevant supplied evidence and dependency outputs. "
                "Preserve important qualifications and uncertainties. "
                "Avoid unnecessary repetition and unsupported claims. "
                "Do not fabricate facts, sources or citations."
            ),
            provider=provider,
            model=model,
            max_output_tokens=4096,
        )

        super().__init__(definition, providers)
