from orchestrator.config import Settings
from orchestrator.exceptions import BudgetExceededError
from orchestrator.results import TokenUsage


class ExecutionBudget:
    """Track and enforce resource limits for a single execution."""

    def __init__(self, settings: Settings) -> None:
        self._max_provider_calls = settings.max_provider_calls
        self._max_total_tokens = settings.max_total_tokens

        self._provider_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._admission_denied = False

    @property
    def provider_calls(self) -> int:
        """Return the number of admitted provider attempts."""
        return self._provider_calls

    @property
    def usage(self) -> TokenUsage:
        """Return an immutable snapshot of reported token usage."""
        return TokenUsage(
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
        )

    @property
    def exhausted(self) -> bool:
        """Determine whether another provider attempt is permitted."""
        return (
            self._provider_calls >= self._max_provider_calls
            or self._input_tokens + self._output_tokens >= self._max_total_tokens
        )

    @property
    def admission_denied(self) -> bool:
        """Indicate whether a provider attempt was prevented."""
        return self._admission_denied

    def reserve_call(self) -> None:
        """Reserve capacity before attempting an AI provider call."""

        # Keep the eligibility check and reservation synchronous
        # so concurrent tasks cannot interleave these operations
        # within the same asyncio event loop.
        if self.exhausted:
            self._admission_denied = True
            raise BudgetExceededError("Execution budget exhausted.")

        self._provider_calls += 1

    def record_usage(self, usage: TokenUsage) -> None:
        """Accumulate token consumption reported by a provider."""

        self._input_tokens += usage.input_tokens
        self._output_tokens += usage.output_tokens
