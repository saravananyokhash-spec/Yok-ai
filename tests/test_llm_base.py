"""Unit tests for the LLMProvider base interface and lifecycle contract."""

import pytest

from yok_ai.config import Settings
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.types import (
    FinishReason,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    Role,
)


class CompleteFakeProvider(LLMProvider):
    """Complete concrete provider implementation for test verification."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.initialized = False
        self.closed = False

    def initialize(self) -> None:
        self.initialized = True

    def close(self) -> None:
        self.closed = True

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="http://fake-host:11434",
            model_name=self.settings.model_name,
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(
            generation_successful=True,
            response_time_ms=50.0,
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(
            content=f"Echo: {request.messages[-1].content}",
            finish_reason=FinishReason.STOP,
        )


class MinimalDefaultFakeProvider(LLMProvider):
    """Concrete provider utilizing default no-op lifecycle methods."""

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="http://fake-host",
            model_name="fake-model",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="ok")


class IncompleteProviderMissingGenerate(LLMProvider):
    """Incomplete provider missing the generate abstract method."""

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="http://fake",
            model_name="fake",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)


class IncompleteProviderMissingHealth(LLMProvider):
    """Incomplete provider missing the check_health abstract method."""

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="ok")


class IncompleteProviderMissingCheckGeneration(LLMProvider):
    """Incomplete provider missing the check_generation abstract method."""

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="http://fake",
            model_name="fake",
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="ok")


class FailingInitProvider(LLMProvider):
    """Provider whose initialize() raises an exception, with working close()."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.closed_called = False

    def initialize(self) -> None:
        raise RuntimeError("Initialization connection failed")

    def close(self) -> None:
        self.closed_called = True

    def check_health(self) -> HealthStatus:
        return HealthStatus(service_reachable=False, model_installed=False, base_url="", model_name="")

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=False)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="")


class FailingInitAndCloseProvider(LLMProvider):
    """Provider whose initialize() and close() both raise exceptions."""

    def initialize(self) -> None:
        raise RuntimeError("Primary init error")

    def close(self) -> None:
        raise RuntimeError("Secondary close error")

    def check_health(self) -> HealthStatus:
        return HealthStatus(service_reachable=False, model_installed=False, base_url="", model_name="")

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=False)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        return GenerationResponse(content="")


# -----------------------------------------------------------------------------
# Base Interface Tests
# -----------------------------------------------------------------------------

def test_cannot_instantiate_base_provider_directly():
    """Verify that LLMProvider cannot be instantiated directly."""
    settings = Settings()
    with pytest.raises(TypeError, match="Can't instantiate abstract class LLMProvider"):
        LLMProvider(settings)


def test_valid_concrete_provider_instantiation():
    """Verify that a complete concrete provider instantiates cleanly."""
    settings = Settings()
    provider = CompleteFakeProvider(settings)
    assert provider.settings is settings
    assert provider.initialized is False
    assert provider.closed is False


@pytest.mark.parametrize("incomplete_cls", [
    IncompleteProviderMissingGenerate,
    IncompleteProviderMissingHealth,
    IncompleteProviderMissingCheckGeneration,
])
def test_missing_abstract_methods_prevent_instantiation(incomplete_cls):
    """Verify that any missing abstract method prevents instantiation."""
    settings = Settings()
    with pytest.raises(TypeError, match="Can't instantiate abstract class"):
        incomplete_cls(settings)


def test_default_lifecycle_no_op_methods():
    """Verify that default initialize() and close() are callable without error."""
    settings = Settings()
    provider = MinimalDefaultFakeProvider(settings)

    # Calling defaults should not raise any exception
    provider.initialize()
    provider.close()


def test_context_manager_normal_lifecycle():
    """Verify that with statement calls initialize on entry and close on exit."""
    settings = Settings()
    provider = CompleteFakeProvider(settings)

    with provider as active:
        assert active is provider
        assert active.initialized is True
        assert active.closed is False

    assert provider.closed is True


def test_context_manager_cleanup_on_init_failure():
    """Verify that if initialize() raises an exception, close() is attempted and init error re-raised."""
    settings = Settings()
    provider = FailingInitProvider(settings)

    with pytest.raises(RuntimeError, match="Initialization connection failed"):
        with provider:
            pass  # Should not be reached

    assert provider.closed_called is True


def test_context_manager_init_failure_not_masked_by_close_failure():
    """Verify that cleanup failure in close() does not mask the original init error."""
    settings = Settings()
    provider = FailingInitAndCloseProvider(settings)

    # Must raise the primary init error, not the close error
    with pytest.raises(RuntimeError, match="Primary init error"):
        with provider:
            pass


def test_concrete_methods_return_expected_types():
    """Verify that concrete implementations return valid domain types."""
    settings = Settings(model_name="test-coder")
    provider = CompleteFakeProvider(settings)

    # Health check
    health = provider.check_health()
    assert isinstance(health, HealthStatus)
    assert health.is_healthy is True
    assert health.model_name == "test-coder"

    # Generation check
    gen_health = provider.check_generation()
    assert isinstance(gen_health, GenerationHealthStatus)
    assert gen_health.generation_successful is True
    assert gen_health.response_time_ms == 50.0

    # Generation
    req = GenerationRequest(messages=[Message(role=Role.USER, content="Hello World")])
    response = provider.generate(req)
    assert isinstance(response, GenerationResponse)
    assert response.content == "Echo: Hello World"
    assert response.finish_reason == FinishReason.STOP
