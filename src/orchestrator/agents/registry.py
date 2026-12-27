from orchestrator.agents.base import Agent
from orchestrator.exceptions import AgentNotFoundError, OrchestrationError
from orchestrator.models import AgentRole


class AgentRegistry:
    """Manage the registration and retrieval of agents."""

    def __init__(self) -> None:
        self._agents: dict[AgentRole, Agent] = {}

    def register(self, agent: Agent) -> None:
        """Register an agent against its specialised role."""

        if agent.role in self._agents:
            raise OrchestrationError("Agent role is already registered.")

        self._agents[agent.role] = agent

    def get(self, role: AgentRole) -> Agent:
        """Retrieve the agent registered for the supplied role."""

        agent = self._agents.get(role)

        if agent is None:
            raise AgentNotFoundError("Requested agent is not registered.")

        return agent

    def available(self) -> tuple[AgentRole, ...]:
        """Return an immutable snapshot of registered roles."""

        return tuple(sorted(self._agents))
