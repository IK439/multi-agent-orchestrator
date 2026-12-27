from orchestrator.agents.definition import AgentDefinition
from orchestrator.agents.specialised import SpecialisedAgent
from orchestrator.models import AgentRole
from orchestrator.providers.registry import ProviderRegistry


class PlannerAgent(SpecialisedAgent):
    """Decompose objectives into executable tasks."""

    def __init__(
        self,
        providers: ProviderRegistry,
        provider: str,
        model: str,
    ) -> None:
        definition = AgentDefinition(
            role=AgentRole.PLANNER,
            instructions=(
                "You are a planning agent. "
                "Decompose the supplied objective into the minimum "
                "number of tasks necessary to satisfy it. "
                "Assign tasks to appropriate specialist agents. "
                "Do not execute tasks or invent unavailable capabilities.\n\n"
                "The assigned task description specifies the "
                "application-selected execution strategy. "
                "Construct a plan that respects this strategy.\n\n"
                "Execution constraints:\n"
                "- sequential: every task after the first must depend "
                "on the immediately preceding task.\n"
                "- parallel: include at least two independent tasks "
                "that can execute concurrently.\n"
                "- evaluator_optimiser: construct the initial execution "
                "plan without adding evaluation or revision tasks.\n\n"
                "Every plan must contain exactly one terminal task "
                "that consolidates the final output. "
                "A terminal task has no dependent tasks.\n\n"
                "Return only a JSON object containing a tasks array.\n"
                "Each task must contain these fields:\n"
                "- task_id: a unique identifier.\n"
                "- role: researcher, analyst or writer.\n"
                "- description: a clear and actionable task description.\n"
                "- dependencies: an array of prerequisite task identifiers.\n\n"
                "Use an empty dependencies array for independent tasks. "
                "Do not create circular dependencies. "
                "Do not reference nonexistent tasks. "
                "Do not use identifiers beginning with evaluation- or revision-. "
                "Do not include Markdown or additional fields."
            ),
            provider=provider,
            model=model,
            max_output_tokens=4096,
        )

        super().__init__(definition, providers)
