"""LLM provider implementations."""

from yok_ai.llm.providers.ollama import OllamaProvider


def register_builtin_providers() -> None:
    """Register all built-in LLM providers with the provider factory.

    This function should be called during application startup (e.g. in the CLI
    runner or bootstrap initialization) before creating providers.
    It registers 'ollama' -> OllamaProvider idempotently without overwriting
    any existing custom registration.
    """
    from yok_ai.llm.factory import list_registered_providers, register_provider

    if "ollama" not in list_registered_providers():
        register_provider("ollama", OllamaProvider)


__all__ = ["OllamaProvider", "register_builtin_providers"]

