from collections.abc import Generator
from contextlib import contextmanager

from orchestrator.exceptions import OrchestrationError


class ExecutionCapacityError(OrchestrationError):
    """Raised when concurrent execution capacity is exhausted."""


class ExecutionLimiter:
    """Limit concurrent orchestration executions."""

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("Execution limit must be positive.")

        self._limit = limit
        self._active = 0

    @property
    def active(self) -> int:
        """Return the number of active executions."""
        return self._active

    @contextmanager
    def acquire(self) -> Generator[None, None, None]:
        """Reserve an execution slot until processing finishes."""

        # Check and reserve capacity synchronously
        # to prevent asynchronous reservation races.
        if self._active >= self._limit:
            raise ExecutionCapacityError("Execution capacity exhausted.")

        self._active += 1

        try:
            yield

        finally:
            self._active -= 1
