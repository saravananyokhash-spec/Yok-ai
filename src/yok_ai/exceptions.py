"""Standardized domain exception hierarchy for YOK AI.

All application-specific exceptions inherit from YokAIError to allow clean
error handling across the application lifecycle.
"""

from typing import Optional


class YokAIError(Exception):
    """Base exception for all domain errors within YOK AI."""

    def __init__(self, message: str, cause: Optional[Exception] = None) -> None:
        super().__init__(message)
        self.message = message
        self.cause = cause
        if cause is not None:
            self.__cause__ = cause

    def __str__(self) -> str:
        return self.message

    def __repr__(self) -> str:
        if self.cause:
            return f"{self.__class__.__name__}({self.message!r}, cause={self.cause!r})"
        return f"{self.__class__.__name__}({self.message!r})"


class ConfigurationError(YokAIError):
    """Raised when application configuration is invalid or missing required values."""
    pass


class ProviderError(YokAIError):
    """Base exception for LLM provider errors."""
    pass


class ProviderConnectionError(ProviderError):
    """Raised when connection to an LLM provider fails (e.g. Ollama daemon offline)."""
    pass


class ModelResponseError(ProviderError):
    """Raised when an LLM provider returns an invalid, malformed, or unparseable response."""
    pass


class ToolError(YokAIError):
    """Base exception for all tool-related errors."""
    pass


class ToolRegistrationError(ToolError):
    """Raised when tool registration fails (e.g. duplicate name, invalid schema)."""
    pass


class ToolNotFoundError(ToolError):
    """Raised when an operation requests an unregistered tool."""
    pass


class ToolArgumentError(ToolError):
    """Raised when tool arguments fail schema validation."""
    pass


class ToolExecutionError(ToolError):
    """Raised when a workspace tool execution fails."""
    pass


class WorkspaceSecurityError(ToolError):
    """Raised when an operation violates workspace boundaries or security policies."""
    pass


class ContextError(YokAIError):
    """Raised when an invalid operation or state transition occurs in conversation context."""
    pass


class AgentExecutionError(YokAIError):
    """Raised when the agent loop encounters an unrecoverable execution failure."""
    pass


class AgentStalledError(AgentExecutionError):
    """Raised or referenced when the agent exhausts stagnation intervention budgets."""
    pass


class VerificationError(YokAIError):
    """Raised when technology-aware verification encounters an internal or structural failure."""
    pass


class CheckpointError(YokAIError):
    """Raised when task checkpoint persistence, validation, or resume compatibility fails."""
    pass


class TelemetryError(YokAIError):
    """Raised when metrics serialization, export, inspection, or comparison fails."""
    pass


