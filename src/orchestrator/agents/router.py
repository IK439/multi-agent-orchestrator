from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class RouterAgent(SpecialisedAgent):
    """Determine the appropriate orchestration strategy."""

    def __init__(
        self,
        providers: ProviderRegistry,
        provider: str,
        model: str,
    ) -> None:
        definition = AgentDefinition(
            role=AgentRole.ROUTER,
            instructions=(
                "You are a routing agent. "
                "Assess the supplied objective and determine the "
                "simplest execution strategy capable of satisfying it. "
                "Respect the objective's legitimate workflow requirements. "
                "Avoid unnecessary delegation and agent execution. "
                "Do not execute the objective yourself.\n\n"
                "Supported strategies:\n"
                "- direct: one specialist can complete the objective "
                "without requiring delegation.\n"
                "- sequential: every task after the first depends "
                "on the immediately preceding task.\n"
                "- parallel: two or more tasks are independent and "
                "can execute concurrently. A final consolidation task "
                "may depend on their outputs.\n"
                "- evaluator_optimiser: output requires iterative "
                "evaluation and revision.\n\n"
                "Choose parallel when independent specialist tasks "
                "must execute before a final consolidation step. "
                "Do not classify a workflow as sequential merely "
                "because its final task waits for independent tasks.\n\n"
                "Example: independent research and analysis followed "
                "by writing that combines both findings is parallel.\n\n"
                "Return only a JSON object containing these fields:\n"
                "- strategy: one supported strategy.\n"
                "- selected_role: researcher, analyst or writer "
                "for direct execution; otherwise null.\n"
                "- reasoning: a concise justification for the decision.\n\n"
                "Do not include Markdown or additional fields."
            ),
            provider=provider,
            model=model,
            max_output_tokens=512,
        )

        super().__init__(definition, providers)
