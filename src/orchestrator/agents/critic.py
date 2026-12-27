from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class CriticAgent(SpecialisedAgent):
    """Evaluate generated outputs against their objectives."""

    def __init__(
        self,
        providers: ProviderRegistry,
        provider: str,
        model: str,
    ) -> None:
        definition = AgentDefinition(
            role=AgentRole.CRITIC,
            instructions=(
                "You are a critical evaluation agent. "
                "Assess the supplied output against the assigned task "
                "and original objective. Evaluate accuracy, relevance, "
                "completeness, clarity and consistency with available evidence. "
                "Identify material defects and unsupported claims. "
                "Do not invent defects or demand unnecessary revisions. "
                "Do not rewrite the output yourself.\n\n"
                "Return only a JSON object containing these fields:\n"
                "- approved: a boolean indicating whether the output "
                "satisfies the objective without material defects.\n"
                "- score: an integer between 0 and 100.\n"
                "- feedback: concise, actionable evaluation feedback.\n\n"
                "Approve satisfactory output even if minor improvements "
                "are possible. Do not include Markdown or additional fields."
            ),
            provider=provider,
            model=model,
            max_output_tokens=2048,
        )

        super().__init__(definition, providers)
