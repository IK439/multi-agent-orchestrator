from unittest.mock import Mock

import pytest

from orchestrator.exceptions import PermanentProviderError
from orchestrator.providers.base import AIProvider
from orchestrator.providers.registry import ProviderRegistry


@pytest.fixture
def registry() -> ProviderRegistry:
    return ProviderRegistry()


def make_provider(name: str) -> Mock:
    provider = Mock(spec=AIProvider)
    provider.name = name
    return provider


def test_empty_registry(registry: ProviderRegistry) -> None:
    assert registry.available() == ()


def test_register_provider(registry: ProviderRegistry) -> None:
    provider = make_provider("openai")

    registry.register(provider)

    assert registry.available() == ("openai",)


def test_retrieve_provider(registry: ProviderRegistry) -> None:
    provider = make_provider("openai")

    registry.register(provider)

    assert registry.get("openai") is provider


def test_register_multiple_providers(
    registry: ProviderRegistry,
) -> None:
    openai = make_provider("openai")
    anthropic = make_provider("anthropic")

    registry.register(openai)
    registry.register(anthropic)

    assert registry.get("openai") is openai
    assert registry.get("anthropic") is anthropic


def test_available_providers_are_sorted(
    registry: ProviderRegistry,
) -> None:
    registry.register(make_provider("openai"))
    registry.register(make_provider("anthropic"))

    assert registry.available() == ("anthropic", "openai")


def test_duplicate_registration_rejected(
    registry: ProviderRegistry,
) -> None:
    registry.register(make_provider("openai"))

    with pytest.raises(
        PermanentProviderError,
        match=r"Provider is already registered\.",
    ):
        registry.register(make_provider("openai"))


def test_duplicate_registration_preserves_original(
    registry: ProviderRegistry,
) -> None:
    original = make_provider("openai")
    duplicate = make_provider("openai")

    registry.register(original)

    with pytest.raises(PermanentProviderError):
        registry.register(duplicate)

    assert registry.get("openai") is original


@pytest.mark.parametrize("name", ["unknown", "", "OPENAI"])
def test_missing_provider_rejected(
    registry: ProviderRegistry,
    name: str,
) -> None:
    registry.register(make_provider("openai"))

    with pytest.raises(
        PermanentProviderError,
        match=r"Requested provider is not registered\.",
    ):
        registry.get(name)


def test_registry_instances_are_isolated() -> None:
    first = ProviderRegistry()
    second = ProviderRegistry()

    first.register(make_provider("openai"))

    assert first.available() == ("openai",)
    assert second.available() == ()


def test_available_returns_immutable_snapshot(
    registry: ProviderRegistry,
) -> None:
    registry.register(make_provider("openai"))

    snapshot = registry.available()

    registry.register(make_provider("anthropic"))

    assert snapshot == ("openai",)
    assert registry.available() == ("anthropic", "openai")
