import pytest

from orchestrator.exceptions import (
    AgentNotFoundError,
    BudgetExceededError,
    InvalidAgentOutputError,
    OrchestrationError,
    PermanentProviderError,
    PlanValidationError,
    ProviderError,
    TransientProviderError,
)


@pytest.mark.parametrize(
    "error_type",
    [
        PlanValidationError,
        AgentNotFoundError,
        BudgetExceededError,
        ProviderError,
        TransientProviderError,
        PermanentProviderError,
        InvalidAgentOutputError,
    ],
)
def test_orchestration_exception_inheritance(
    error_type: type[OrchestrationError],
) -> None:
    assert issubclass(error_type, OrchestrationError)


def test_base_exception_inheritance() -> None:
    assert issubclass(OrchestrationError, Exception)


@pytest.mark.parametrize(
    "error_type",
    [
        TransientProviderError,
        PermanentProviderError,
    ],
)
def test_provider_exception_inheritance(
    error_type: type[ProviderError],
) -> None:
    assert issubclass(error_type, ProviderError)


def test_transient_and_permanent_errors_are_distinct() -> None:
    assert not issubclass(TransientProviderError, PermanentProviderError)
    assert not issubclass(PermanentProviderError, TransientProviderError)


def test_exception_message_is_preserved() -> None:
    error = BudgetExceededError("Token budget exhausted.")

    assert str(error) == "Token budget exhausted."


def test_catch_specific_provider_error() -> None:
    with pytest.raises(TransientProviderError, match="Provider unavailable"):
        raise TransientProviderError("Provider unavailable")


def test_catch_provider_base_error() -> None:
    with pytest.raises(ProviderError, match="Invalid credentials"):
        raise PermanentProviderError("Invalid credentials")


def test_catch_orchestration_base_error() -> None:
    with pytest.raises(OrchestrationError, match="Invalid execution plan"):
        raise PlanValidationError("Invalid execution plan")
