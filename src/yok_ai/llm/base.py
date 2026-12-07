
"""Base interface and lifecycle definitions for LLM providers."""

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Optional, Type

from yok_ai.config import Settings
from yok_ai.llm.types import (
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
)


class LLMProvider(ABC):
    """Abstract base class defining the contract and lifecycle for all LLM backends.

    Expected Lifecycle:
        1. Instantiation: `provider = ProviderClass(settings)`
        2. Initialization: `provider.initialize()` prepares local resources or sessions (default: no-op).
        3. Diagnostics: `provider.check_health()` (lightweight) and/or `provider.check_generation()` (active).
        4. Generation: `provider.generate(request)` is called repeatedly for agent reasoning steps.
        5. Teardown: `provider.close()` releases connections, sockets, and resources (default: no-op).

    Context Manager Support:
        Providers support `with ProviderClass(settings) as provider:` which guarantees
        `initialize()` is called on entry and `close()` on exit.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize provider with application settings.

        Args:
            settings: Validated application configuration instance.
        """
        self.settings = settings

    def initialize(self) -> None:
        """Initialize provider resources, persistent sessions, or client pools.

        Default implementation is a no-op. Subclasses may override to establish
        connections, load local metadata, or configure client instances.
        """
        pass

    def close(self) -> None:
        """Release underlying client resources, sockets, and network sessions.

        Default implementation is a no-op. Subclasses managing connection pools
        or open handles should override this method to perform clean teardown.
        """
        pass

    @abstractmethod
    def check_health(self) -> HealthStatus:
        """Perform a lightweight service-reachability and model-installation check.

        This check must be non-intrusive (no text generation) and suitable for
        frequent health polling or startup checks.

        Returns:
            HealthStatus indicating service reachability and model presence.
        """
        pass

    @abstractmethod
    def check_generation(self) -> GenerationHealthStatus:
        """Perform an active inference diagnostic check.

        Dispatches a minimal prompt to verify model loading and execution.

        Returns:
            GenerationHealthStatus indicating test inference success or error.
        """
        pass

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute a completion request against the LLM provider.

        Args:
            request: Standardized request containing conversation history and optional tools.

        Returns:
            GenerationResponse with text and/or structured tool calls.
        """
        pass

    def __enter__(self) -> "LLMProvider":
        """Enter context manager, initializing provider with safety cleanup.

        If initialization fails, attempt cleanup and preserve the original
        initialization exception and traceback.
        """
        try:
            self.initialize()
            return self
        except BaseException:
            try:
                self.close()
            except Exception:
                # Cleanup errors must not mask the initialization error.
                pass
            raise

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Exit context manager, ensuring clean resource teardown."""
        self.close()
