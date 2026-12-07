"""Centralized factory for registering and instantiating LLM providers."""

from typing import Dict, List, Optional, Type

from yok_ai.config import Settings, load_settings
from yok_ai.exceptions import ConfigurationError
from yok_ai.llm.base import LLMProvider

# Internal registry mapping lowercase provider names to LLMProvider subclasses
_REGISTRY: Dict[str, Type[LLMProvider]] = {}


def register_provider(name: str, provider_cls: Type[LLMProvider]) -> None:
    """Register an LLMProvider implementation class under a given provider name.

    Args:
        name: Unique identifier for the provider (case-insensitive).
        provider_cls: Subclass of LLMProvider.

    Raises:
        ValueError: If name is empty, whitespace-only, or already registered.
        TypeError: If provider_cls is not a class or does not inherit from LLMProvider.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Provider name must be a non-empty string.")

    normalized_name = name.lower().strip()

    if not isinstance(provider_cls, type) or not issubclass(provider_cls, LLMProvider):
        raise TypeError(
            f"Provider class for '{name}' must be a subclass of LLMProvider, got {provider_cls!r}."
        )

    if normalized_name in _REGISTRY:
        raise ValueError(
            f"Provider '{normalized_name}' is already registered to {_REGISTRY[normalized_name].__name__}."
        )

    _REGISTRY[normalized_name] = provider_cls


def unregister_provider(name: str) -> bool:
    """Unregister a provider by name.

    Args:
        name: Provider name to remove (case-insensitive).

    Returns:
        True if the provider was removed, False if it was not registered.

    Raises:
        ValueError: If name is not a string, or is empty/whitespace-only.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Provider name must be a non-empty string.")

    normalized_name = name.lower().strip()
    return _REGISTRY.pop(normalized_name, None) is not None


def clear_providers() -> None:
    """Clear all registered providers from the registry.

    Primarily useful for test isolation.
    """
    _REGISTRY.clear()


def list_registered_providers() -> List[str]:
    """Return a sorted list of registered provider names."""
    return sorted(_REGISTRY.keys())


def create_provider(
    settings: Optional[Settings] = None,
    provider_name: Optional[str] = None,
) -> LLMProvider:
    """Instantiate a registered LLMProvider using application configuration.

    Args:
        settings: Optional Settings instance. If omitted, loads default settings.
        provider_name: Optional override for the provider name. If omitted,
            uses `settings.llm_provider`.

    Returns:
        An instantiated LLMProvider configured with the provided settings.

    Raises:
        ConfigurationError: If the requested provider name is invalid or not registered.
    """
    if settings is None:
        settings = load_settings()

    if provider_name is not None:
        if not isinstance(provider_name, str):
            raise ConfigurationError(
                f"Provider name must be a string, got {type(provider_name).__name__}."
            )
        if not provider_name.strip():
            raise ConfigurationError("Provider name cannot be empty or whitespace only.")
        target_name = provider_name.lower().strip()
    else:
        if not isinstance(settings.llm_provider, str) or not settings.llm_provider.strip():
            raise ConfigurationError("Configured llm_provider in settings cannot be empty or whitespace only.")
        target_name = settings.llm_provider.lower().strip()

    provider_cls = _REGISTRY.get(target_name)

    if provider_cls is None:
        registered = ", ".join(f"'{p}'" for p in list_registered_providers()) or "none"
        raise ConfigurationError(
            f"LLM provider '{target_name}' is not registered. Available providers: {registered}."
        )

    return provider_cls(settings=settings)


# Alias get_llm_provider to create_provider for consistency with design docs
get_llm_provider = create_provider
