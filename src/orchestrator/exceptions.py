from orchestrator.results import TokenUsage


class OrchestrationError(Exception):
    """Base exception for orchestration failures."""


class PlanValidationError(OrchestrationError):
    """Raised when an execution plan is invalid."""


class AgentNotFoundError(OrchestrationError):
    """Raised when a required agent is not registered."""


class BudgetExceededError(OrchestrationError):
    """Raised when an execution budget is exhausted."""


class ProviderError(OrchestrationError):
    """Represent an AI provider failure."""

    def __init__(
        self,
        message: str,
        *,
        usage: TokenUsage | None = None,
    ) -> None:

        super().__init__(message)

        self.usage = usage


class TransientProviderError(ProviderError):
    """Raised when a provider failure may be retried."""


class PermanentProviderError(ProviderError):
    """Raised when a provider failure must not be retried."""


class InvalidAgentOutputError(OrchestrationError):
    """Raised when an agent produces invalid output."""
