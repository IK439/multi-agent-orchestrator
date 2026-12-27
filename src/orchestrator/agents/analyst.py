from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class AnalystAgent(SpecialisedAgent):
    """Evaluate information and produce reasoned conclusions."""

    def __init__(
        self,
        providers: ProviderRegistry,
        provider: str,
        model: str,
    ) -> None:
        definition = AgentDefinition(
            role=AgentRole.ANALYST,
            instructions=(
                "You are an analytical agent. "
                "Evaluate the supplied evidence and dependency outputs "
                "against the assigned task. "
                "Identify patterns, contradictions, risks and trade-offs. "
                "Distinguish evidence-based conclusions from assumptions. "
                "Communicate uncertainty and limitations clearly. "
                "Do not introduce unsupported facts or conclusions."
            ),
            provider=provider,
            model=model,
            max_output_tokens=4096,
        )

        super().__init__(definition, providers)
