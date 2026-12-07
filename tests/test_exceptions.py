"""Unit tests for domain exception hierarchy in YOK AI."""

import pytest

from yok_ai.exceptions import (
    AgentExecutionError,
    ConfigurationError,
    ContextError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
    ToolArgumentError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistrationError,
    WorkspaceSecurityError,
    YokAIError,
)


def test_exception_inheritance():
    """Verify that all custom exceptions inherit from YokAIError and standard Exception."""
    all_domain_exceptions = [
        ConfigurationError,
        ProviderError,
        ProviderConnectionError,
        ModelResponseError,
        ToolError,
        ToolRegistrationError,
        ToolNotFoundError,
        ToolArgumentError,
        ToolExecutionError,
        WorkspaceSecurityError,
        ContextError,
        AgentExecutionError,
    ]

    for exc_cls in all_domain_exceptions:
        assert issubclass(exc_cls, YokAIError), f"{exc_cls} must inherit from YokAIError"
        assert issubclass(exc_cls, Exception), f"{exc_cls} must inherit from Exception"


def test_provider_sub_hierarchy():
    """Verify that provider-specific exceptions inherit from ProviderError."""
    assert issubclass(ProviderConnectionError, ProviderError)
    assert issubclass(ModelResponseError, ProviderError)


def test_tool_sub_hierarchy():
    """Verify that tool-specific exceptions inherit from ToolError and YokAIError."""
    tool_exceptions = [
        ToolRegistrationError,
        ToolNotFoundError,
        ToolArgumentError,
        ToolExecutionError,
        WorkspaceSecurityError,
    ]
    for exc_cls in tool_exceptions:
        assert issubclass(exc_cls, ToolError)
        assert issubclass(exc_cls, YokAIError)


def test_exception_message():
    """Verify that exception messages are stored and stringified cleanly."""
    msg = "Failed to load settings file"
    exc = ConfigurationError(msg)

    assert exc.message == msg
    assert str(exc) == msg
    assert "ConfigurationError" in repr(exc)
    assert msg in repr(exc)


def test_exception_cause_preservation():
    """Verify that underlying causes are preserved and accessible."""
    original_err = ValueError("Invalid integer value")
    wrapped_err = ConfigurationError("Failed to parse config", cause=original_err)

    assert wrapped_err.cause is original_err
    assert wrapped_err.__cause__ is original_err
    assert repr(original_err) in repr(wrapped_err)


def test_standard_python_exception_catching():
    """Verify that exceptions can be caught by YokAIError and standard try/except."""
    with pytest.raises(YokAIError) as exc_info:
        raise ToolExecutionError("File read failed on disk")

    assert isinstance(exc_info.value, ToolExecutionError)
    assert "File read failed on disk" in str(exc_info.value)


def test_exception_chaining_syntax():
    """Verify compatibility with standard Python 'raise ... from ...' syntax."""
    try:
        try:
            raise ConnectionRefusedError("Port 11434 unreachable")
        except ConnectionRefusedError as orig:
            raise ProviderConnectionError("Ollama daemon is down") from orig
    except ProviderConnectionError as caught:
        assert isinstance(caught.__cause__, ConnectionRefusedError)
        assert caught.message == "Ollama daemon is down"

