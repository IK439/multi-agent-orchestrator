import pytest
from pydantic import SecretStr, ValidationError

from orchestrator.api.settings import APISettings

TEST_KEY = "a" * 32


def make_settings() -> APISettings:
    return APISettings(
        api_key=SecretStr(TEST_KEY),
        provider="openai",
        model="test-model",
    )


def test_default_api_settings() -> None:
    settings = make_settings()

    assert settings.provider == "openai"
    assert settings.model == "test-model"
    assert settings.max_request_bytes == 256_000
    assert settings.max_concurrent_executions == 2


def test_api_key_is_masked() -> None:
    settings = make_settings()

    assert TEST_KEY not in str(settings)
    assert TEST_KEY not in settings.model_dump_json()


def test_api_settings_are_immutable() -> None:
    settings = make_settings()

    with pytest.raises(ValidationError):
        settings.max_concurrent_executions = 5


@pytest.mark.parametrize("length", [32, 128])
def test_valid_api_key_length(length: int) -> None:
    settings = APISettings(
        api_key=SecretStr("a" * length),
        provider="openai",
        model="test-model",
    )

    assert len(settings.api_key.get_secret_value()) == length


@pytest.mark.parametrize(
    "key_value",
    [
        "",
        "a" * 31,
        "a" * 129,
        "a" * 32 + " ",
        "a" * 32 + "!",
        "a" * 32 + "£",
    ],
)
def test_invalid_api_key(key_value: str) -> None:
    with pytest.raises(ValidationError):
        APISettings(
            api_key=SecretStr(key_value),
            provider="openai",
            model="test-model",
        )


def test_allowed_api_key_characters() -> None:
    key_value = "Abc123_-" * 4

    settings = APISettings(
        api_key=SecretStr(key_value),
        provider="anthropic",
        model="test-model",
    )

    assert settings.api_key.get_secret_value() == key_value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", "unsupported"),
        ("model", ""),
        ("model", "   "),
        ("model", "a" * 201),
        ("max_request_bytes", 1023),
        ("max_request_bytes", 1_000_001),
        ("max_concurrent_executions", 0),
        ("max_concurrent_executions", 21),
        ("unexpected", True),
    ],
)
def test_invalid_api_settings(field: str, value: object) -> None:
    data: dict[str, object] = {
        "api_key": TEST_KEY,
        "provider": "openai",
        "model": "test-model",
    }

    data[field] = value

    with pytest.raises(ValidationError):
        APISettings.model_validate(data)


def test_load_settings_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ORCHESTRATOR_API_API_KEY", TEST_KEY)
    monkeypatch.setenv("ORCHESTRATOR_API_PROVIDER", "anthropic")
    monkeypatch.setenv("ORCHESTRATOR_API_MODEL", "test-model")
    monkeypatch.setenv("ORCHESTRATOR_API_MAX_CONCURRENT_EXECUTIONS", "5")

    settings = APISettings()  # type: ignore[call-arg]

    assert settings.api_key.get_secret_value() == TEST_KEY
    assert settings.provider == "anthropic"
    assert settings.model == "test-model"
    assert settings.max_concurrent_executions == 5


@pytest.mark.parametrize("limit", [1, 20])
def test_concurrency_boundaries(limit: int) -> None:
    settings = APISettings(
        api_key=SecretStr(TEST_KEY),
        provider="openai",
        model="test-model",
        max_concurrent_executions=limit,
    )

    assert settings.max_concurrent_executions == limit


@pytest.mark.parametrize("limit", [1024, 1_000_000])
def test_request_size_boundaries(limit: int) -> None:
    settings = APISettings(
        api_key=SecretStr(TEST_KEY),
        provider="openai",
        model="test-model",
        max_request_bytes=limit,
    )

    assert settings.max_request_bytes == limit


def test_validation_errors_hide_sensitive_input() -> None:
    invalid_key = "private-value!" * 3

    with pytest.raises(ValidationError) as error:
        APISettings(
            api_key=SecretStr(invalid_key),
            provider="openai",
            model="test-model",
        )

    assert invalid_key not in str(error.value)
