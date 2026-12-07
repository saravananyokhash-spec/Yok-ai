"""Unit tests for the LLM provider factory and registration registry."""

import pytest

from yok_ai.config import Settings
from yok_ai.exceptions import ConfigurationError
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.factory import (
    clear_providers,
    create_provider,
    get_llm_provider,
    list_registered_providers,
    register_provider,
    unregister_provider,
)
from yok_ai.llm.types import (
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
)


class DummyProvider(LLMProvider):
    """Minimal concrete provider used for factory testing."""

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="http://dummy",
            model_name="dummy-model",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="dummy response")


class AnotherDummyProvider(LLMProvider):
    """Second distinct provider class for registration testing."""

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="http://another",
            model_name="another-model",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="another response")


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure every test runs in clean registry isolation."""
    clear_providers()
    yield
    clear_providers()


# -----------------------------------------------------------------------------
# Factory Registration & Instantiation Tests
# -----------------------------------------------------------------------------

def test_valid_provider_registration_and_listing():
    """Verify registering a valid provider class and listing registered names."""
    assert list_registered_providers() == []

    register_provider("dummy", DummyProvider)
    assert list_registered_providers() == ["dummy"]

    register_provider("another", AnotherDummyProvider)
    assert list_registered_providers() == ["another", "dummy"]


def test_provider_creation_passes_settings():
    """Verify successful provider creation and that settings are forwarded."""
    register_provider("dummy", DummyProvider)
    settings = Settings(llm_provider="dummy", model_name="custom-model")

    provider = create_provider(settings)
    assert isinstance(provider, DummyProvider)
    assert provider.settings is settings
    assert provider.settings.model_name == "custom-model"


def test_provider_creation_via_alias():
    """Verify that get_llm_provider alias functions identically to create_provider."""
    register_provider("dummy", DummyProvider)
    settings = Settings(llm_provider="dummy")

    provider = get_llm_provider(settings)
    assert isinstance(provider, DummyProvider)


def test_provider_name_override():
    """Verify that provider_name parameter overrides settings.llm_provider."""
    register_provider("dummy", DummyProvider)
    register_provider("another", AnotherDummyProvider)

    # settings says 'dummy', but we explicitly request 'another'
    settings = Settings(llm_provider="dummy")
    provider = create_provider(settings, provider_name="another")
    assert isinstance(provider, AnotherDummyProvider)


@pytest.mark.parametrize("invalid_name", ["", "   ", "\t"])
def test_create_provider_rejects_empty_whitespace_name(invalid_name):
    """Verify that explicitly provided empty or whitespace provider names are rejected."""
    settings = Settings(llm_provider="dummy")
    with pytest.raises(ConfigurationError, match="Provider name cannot be empty or whitespace only"):
        create_provider(settings, provider_name=invalid_name)


def test_create_provider_rejects_empty_settings_llm_provider():
    """Verify that whitespace-only settings.llm_provider raises ConfigurationError."""
    settings = Settings.model_construct(llm_provider="   ")
    with pytest.raises(ConfigurationError, match="Configured llm_provider in settings cannot be empty"):
        create_provider(settings)


@pytest.mark.parametrize("non_string_name", [123, True, [], {}])
def test_create_provider_rejects_non_string_name(non_string_name):
    """Verify that non-string provider names are rejected with ConfigurationError."""
    settings = Settings(llm_provider="dummy")
    with pytest.raises(ConfigurationError, match="Provider name must be a string"):
        create_provider(settings, provider_name=non_string_name)


def test_case_insensitive_registration_and_lookup():
    """Verify that provider names are case-insensitive and whitespace-trimmed."""
    register_provider("  MyProvider  ", DummyProvider)
    assert "myprovider" in list_registered_providers()

    settings = Settings(llm_provider="MYPROVIDER")
    provider = create_provider(settings)
    assert isinstance(provider, DummyProvider)


def test_create_provider_defaults_when_settings_omitted(monkeypatch):
    """Verify create_provider loads default settings when settings is None."""
    register_provider("custom", DummyProvider)
    monkeypatch.setenv("YOK_LLM_PROVIDER", "custom")

    provider = create_provider()
    assert isinstance(provider, DummyProvider)
    assert provider.settings.llm_provider == "custom"


def test_unknown_provider_raises_configuration_error():
    """Verify ConfigurationError when requested provider is not registered."""
    settings = Settings(llm_provider="unregistered_provider")

    with pytest.raises(ConfigurationError, match="LLM provider 'unregistered_provider' is not registered"):
        create_provider(settings)


def test_duplicate_registration_rejected():
    """Verify that registering the same provider name twice raises ValueError."""
    register_provider("dummy", DummyProvider)

    with pytest.raises(ValueError, match="Provider 'dummy' is already registered"):
        register_provider("dummy", AnotherDummyProvider)

    # Also case-insensitive duplicate check
    with pytest.raises(ValueError, match="Provider 'dummy' is already registered"):
        register_provider("DUMMY", AnotherDummyProvider)


@pytest.mark.parametrize("invalid_name", ["", "   ", None, 123, []])
def test_invalid_provider_name_rejected_on_registration(invalid_name):
    """Verify that empty, whitespace, or non-string names are rejected on register."""
    with pytest.raises(ValueError, match="Provider name must be a non-empty string"):
        register_provider(invalid_name, DummyProvider)


@pytest.mark.parametrize("invalid_name", ["", "   ", None, 123, []])
def test_invalid_provider_name_rejected_on_unregistration(invalid_name):
    """Verify that empty, whitespace, or non-string names are rejected on unregister."""
    with pytest.raises(ValueError, match="Provider name must be a non-empty string"):
        unregister_provider(invalid_name)


def test_non_subclass_provider_rejected():
    """Verify that classes not inheriting from LLMProvider are rejected."""
    class UnrelatedClass:
        pass

    with pytest.raises(TypeError, match="must be a subclass of LLMProvider"):
        register_provider("unrelated", UnrelatedClass)


def test_non_class_provider_rejected():
    """Verify that functions or instances passed as provider_cls are rejected."""
    def dummy_func():
        pass

    with pytest.raises(TypeError, match="must be a subclass of LLMProvider"):
        register_provider("func", dummy_func)


def test_unregister_provider():
    """Verify that unregister_provider correctly removes entries."""
    register_provider("dummy", DummyProvider)
    assert "dummy" in list_registered_providers()

    # Unregister existing
    assert unregister_provider("dummy") is True
    assert "dummy" not in list_registered_providers()

    # Unregister non-existent returns False
    assert unregister_provider("dummy") is False
