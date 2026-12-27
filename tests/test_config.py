import pytest
from pydantic import ValidationError

from orchestrator.config import Settings


def test_default_settings() -> None:
    settings = Settings()

    assert settings.max_tasks == 20
    assert settings.max_concurrency == 4
    assert settings.max_revisions == 2
    assert settings.task_timeout_seconds == 30.0
    assert settings.execution_timeout_seconds == 120.0
    assert settings.max_retries == 2
    assert settings.max_provider_calls == 30
    assert settings.max_total_tokens == 50_000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_tasks", 0),
        ("max_tasks", 101),
        ("max_concurrency", 0),
        ("max_concurrency", 21),
        ("max_revisions", -1),
        ("max_revisions", 6),
        ("task_timeout_seconds", 0),
        ("task_timeout_seconds", 301),
        ("execution_timeout_seconds", 0),
        ("execution_timeout_seconds", 601),
        ("max_retries", -1),
        ("max_retries", 6),
        ("max_provider_calls", 0),
        ("max_provider_calls", 201),
        ("max_total_tokens", 0),
        ("max_total_tokens", 500_001),
    ],
)
def test_invalid_configuration_limits(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({field: value})


def test_minimum_configuration_limits() -> None:
    settings = Settings(
        max_tasks=1,
        max_concurrency=1,
        max_revisions=0,
        task_timeout_seconds=0.1,
        execution_timeout_seconds=0.1,
        max_retries=0,
        max_provider_calls=1,
        max_total_tokens=1,
    )

    assert settings.max_tasks == 1
    assert settings.max_concurrency == 1
    assert settings.max_revisions == 0
    assert settings.task_timeout_seconds == 0.1
    assert settings.execution_timeout_seconds == 0.1
    assert settings.max_retries == 0
    assert settings.max_provider_calls == 1
    assert settings.max_total_tokens == 1


def test_maximum_configuration_limits() -> None:
    settings = Settings(
        max_tasks=100,
        max_concurrency=20,
        max_revisions=5,
        task_timeout_seconds=300.0,
        execution_timeout_seconds=600.0,
        max_retries=5,
        max_provider_calls=200,
        max_total_tokens=500_000,
    )

    assert settings.max_tasks == 100
    assert settings.max_concurrency == 20
    assert settings.max_revisions == 5
    assert settings.task_timeout_seconds == 300.0
    assert settings.execution_timeout_seconds == 600.0
    assert settings.max_retries == 5
    assert settings.max_provider_calls == 200
    assert settings.max_total_tokens == 500_000


def test_environment_variable_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_MAX_TASKS", "40")

    assert Settings().max_tasks == 40


def test_invalid_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_MAX_TASKS", "invalid")

    with pytest.raises(ValidationError):
        Settings()


def test_out_of_range_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_MAX_TASKS", "101")

    with pytest.raises(ValidationError):
        Settings()


def test_settings_are_immutable() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.max_tasks = 50


def test_settings_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"unexpected": True})
