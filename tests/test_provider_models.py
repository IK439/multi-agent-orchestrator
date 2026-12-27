import pytest
from pydantic import ValidationError

from orchestrator.providers.models import ProviderRequest, ProviderResponse
from orchestrator.results import TokenUsage


def valid_request() -> dict[str, object]:
    return {
        "model": "test-model",
        "system_prompt": "You are a researcher.",
        "user_prompt": "Analyse the evidence.",
        "max_output_tokens": 1000,
    }


def valid_response() -> dict[str, object]:
    return {
        "provider": "test-provider",
        "model": "test-model",
        "content": "Analysis completed.",
        "usage": TokenUsage(input_tokens=100, output_tokens=50),
    }


def test_valid_provider_request() -> None:
    request = ProviderRequest.model_validate(valid_request())

    assert request.model == "test-model"
    assert request.system_prompt == "You are a researcher."
    assert request.user_prompt == "Analyse the evidence."
    assert request.max_output_tokens == 1000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", ""),
        ("model", "x" * 201),
        ("system_prompt", ""),
        ("system_prompt", "x" * 50_001),
        ("user_prompt", ""),
        ("user_prompt", "x" * 100_001),
        ("max_output_tokens", 0),
        ("max_output_tokens", 32_769),
        ("max_output_tokens", "1000"),
        ("max_output_tokens", True),
    ],
)
def test_invalid_provider_request(field: str, value: object) -> None:
    data = valid_request()
    data[field] = value

    with pytest.raises(ValidationError):
        ProviderRequest.model_validate(data)


@pytest.mark.parametrize("limit", [1, 32_768])
def test_valid_output_token_boundaries(limit: int) -> None:
    data = valid_request()
    data["max_output_tokens"] = limit

    request = ProviderRequest.model_validate(data)

    assert request.max_output_tokens == limit


def test_provider_request_rejects_extra_fields() -> None:
    data = valid_request()
    data["unexpected"] = "value"

    with pytest.raises(ValidationError):
        ProviderRequest.model_validate(data)


def test_provider_request_is_immutable() -> None:
    request = ProviderRequest.model_validate(valid_request())

    with pytest.raises(ValidationError):
        request.model = "another-model"


def test_valid_provider_response() -> None:
    response = ProviderResponse.model_validate(valid_response())

    assert response.provider == "test-provider"
    assert response.model == "test-model"
    assert response.content == "Analysis completed."
    assert response.usage.total_tokens == 150


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("provider", ""),
        ("provider", "x" * 101),
        ("model", ""),
        ("model", "x" * 201),
        ("content", ""),
        ("content", "x" * 100_001),
        ("usage", None),
        ("usage", "invalid"),
        ("usage", {"input_tokens": -1}),
    ],
)
def test_invalid_provider_response(field: str, value: object) -> None:
    data = valid_response()
    data[field] = value

    with pytest.raises(ValidationError):
        ProviderResponse.model_validate(data)


def test_provider_response_rejects_extra_fields() -> None:
    data = valid_response()
    data["unexpected"] = "value"

    with pytest.raises(ValidationError):
        ProviderResponse.model_validate(data)


def test_provider_response_is_immutable() -> None:
    response = ProviderResponse.model_validate(valid_response())

    with pytest.raises(ValidationError):
        response.content = "Modified content"


def test_provider_response_requires_usage() -> None:
    data = valid_response()
    del data["usage"]

    with pytest.raises(ValidationError):
        ProviderResponse.model_validate(data)
