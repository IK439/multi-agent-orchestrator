from abc import ABC, abstractmethod

from orchestrator.agents.models import AgentRequest, AgentResponse
from orchestrator.models import AgentRole


class Agent(ABC):
    """Define the common contract for all orchestration agents."""

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        """Return the agent's specialised role."""
        ...

    @abstractmethod
    async def execute(self, request: AgentRequest) -> AgentResponse:
        """Execute the supplied task and return its result."""
        ...
