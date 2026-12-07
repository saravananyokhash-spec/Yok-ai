"""Unit tests for OllamaProvider (Stage A: Lifecycle & Registration; Stage B: Health & Capabilities)."""

import json
from typing import Any, Dict, Optional
from unittest.mock import MagicMock
import httpx
import pytest

from yok_ai.config import Settings
from yok_ai.exceptions import (
    ConfigurationError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.factory import (
    clear_providers,
    create_provider,
    list_registered_providers,
    register_provider,
)
from yok_ai.llm.providers import OllamaProvider, register_builtin_providers
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    FunctionDefinition,
    GenerationRequest,
    GenerationResponse,
    Message,
    Role,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolSupportStatus,
)


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure clean provider registry before and after each test."""
    clear_providers()
    yield
    clear_providers()


# -----------------------------------------------------------------------------
# 1. URL Validation Tests
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("valid_url, expected_normalized", [
    ("http://localhost:11434", "http://localhost:11434"),
    ("https://example.com:443", "https://example.com:443"),
    ("http://localhost:11434/", "http://localhost:11434"),
    ("http://[::1]:11434", "http://[::1]:11434"),
    ("https://ollama.internal.net:8080/v1/", "https://ollama.internal.net:8080/v1"),
    ("http://127.0.0.1:11434///", "http://127.0.0.1:11434"),
])
def test_valid_base_urls_accepted_and_normalized(valid_url, expected_normalized):
    """Verify that valid HTTP and HTTPS URLs are accepted and trailing slashes stripped."""
    settings = Settings(ollama_base_url=valid_url)
    provider = OllamaProvider(settings)
    assert provider.base_url == expected_normalized


@pytest.mark.parametrize("invalid_url", [
    "http://:8080",
    "http://localhost:invalidport",
    "http://localhost:70000",
    "http://[::1",
    "http://example.com]",
    "http://bad host:11434",
    "ftp://localhost:11434",
    "localhost:11434",
    "",
    "   ",
    "http://",
    "https://",
    "ws://localhost:11434",
    None,
    123,
])
def test_invalid_base_urls_rejected(invalid_url):
    """Verify that URLs missing http/https, missing host, or having invalid ports are rejected."""
    settings = Settings.model_construct(ollama_base_url=invalid_url)
    with pytest.raises(ConfigurationError):
        OllamaProvider(settings)


def test_malformed_port_preserves_original_cause():
    """Verify that malformed port ValueError is preserved via exception chaining."""
    settings = Settings.model_construct(ollama_base_url="http://localhost:invalidport")
    with pytest.raises(ConfigurationError) as exc_info:
        OllamaProvider(settings)
    assert isinstance(exc_info.value.__cause__, ValueError)


@pytest.mark.parametrize("malformed_parsing_url", [
    "http://[::1",
    "http://example.com]",
])
def test_malformed_ipv6_bracket_syntax_preserves_original_cause(malformed_parsing_url):
    """Verify that malformed bracket syntax preserves the underlying ValueError."""
    settings = Settings.model_construct(ollama_base_url=malformed_parsing_url)
    with pytest.raises(ConfigurationError) as exc_info:
        OllamaProvider(settings)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_malformed_url_with_bad_host_rejected():
    """Verify that URL with whitespace in host/URL raises ConfigurationError."""
    settings = Settings.model_construct(ollama_base_url="http://bad host:11434")
    with pytest.raises(ConfigurationError):
        OllamaProvider(settings)


# -----------------------------------------------------------------------------
# 2. HTTP Client Lifecycle Tests
# -----------------------------------------------------------------------------

def test_no_client_or_network_connection_on_construction():
    """Verify that constructing OllamaProvider does not create an HTTP client or connect."""
    settings = Settings()
    provider = OllamaProvider(settings)
    assert provider._client is None


def test_explicit_initialize_and_close():
    """Verify that initialize creates a client and close releases it."""
    settings = Settings(ollama_base_url="http://localhost:11434", request_timeout=45.0)
    provider = OllamaProvider(settings)

    provider.initialize()
    assert provider._client is not None
    assert str(provider._client.base_url).rstrip("/") == "http://localhost:11434"
    assert provider._client.timeout.read == 45.0

    provider.close()
    assert provider._client is None


def test_repeated_close_is_safe():
    """Verify that calling close multiple times does not raise an exception."""
    settings = Settings()
    provider = OllamaProvider(settings)
    provider.close()
    provider.close()

    provider.initialize()
    provider.close()
    provider.close()
    assert provider._client is None


def test_lazy_ensure_client():
    """Verify that _ensure_client creates the client lazily if not initialized."""
    settings = Settings()
    provider = OllamaProvider(settings)
    assert provider._client is None

    client = provider._ensure_client()
    assert client is not None
    assert provider._client is client
    provider.close()


def test_context_manager_lifecycle():
    """Verify that context manager usage initializes on enter and closes on exit."""
    settings = Settings()
    provider = OllamaProvider(settings)

    with provider as p:
        assert p is provider
        assert p._client is not None

    assert provider._client is None


# -----------------------------------------------------------------------------
# 3. Built-in Provider Registration Tests
# -----------------------------------------------------------------------------

def test_register_builtin_providers():
    """Verify that register_builtin_providers registers 'ollama' -> OllamaProvider."""
    assert "ollama" not in list_registered_providers()

    register_builtin_providers()
    assert "ollama" in list_registered_providers()

    settings = Settings(llm_provider="ollama")
    provider = create_provider(settings)
    assert isinstance(provider, OllamaProvider)


def test_register_builtin_providers_idempotent():
    """Verify that calling register_builtin_providers repeatedly does not raise."""
    register_builtin_providers()
    register_builtin_providers()
    assert "ollama" in list_registered_providers()


def test_register_builtin_providers_does_not_overwrite_existing():
    """Verify that an already-registered custom provider for 'ollama' is not overwritten."""
    class CustomMockProvider(LLMProvider):
        def check_health(self):
            pass

        def check_generation(self):
            pass

        def generate(self, request):
            pass

    register_provider("ollama", CustomMockProvider)
    register_builtin_providers()

    settings = Settings(llm_provider="ollama")
    provider = create_provider(settings)
    assert isinstance(provider, CustomMockProvider)
    assert not isinstance(provider, OllamaProvider)


def make_response(
    status_code: int = 200,
    json: Any = None,
    text: str = "",
    content: Optional[bytes] = None,
) -> httpx.Response:
    """Helper to create httpx.Response instances with a valid Request attached for raise_for_status."""
    kwargs: Dict[str, Any] = {
        "status_code": status_code,
        "request": httpx.Request("GET", "http://localhost:11434"),
    }
    if json is not None:
        kwargs["json"] = json
    elif content is not None:
        kwargs["content"] = content
    else:
        kwargs["text"] = text
    return httpx.Response(**kwargs)


# -----------------------------------------------------------------------------
# 4. Stage B: Health Check Tests (check_health)
# -----------------------------------------------------------------------------

def test_check_health_success_exact_tagged_model():
    """Verify check_health succeeds when exact tagged model is in installed models."""
    settings = Settings(model_name="qwen2.5-coder:3b")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.timeout = httpx.Timeout(30.0)
    mock_client.get.return_value = make_response(
        200,
        json={"models": [{"name": "qwen2.5-coder:3b"}, {"name": "llama3:8b"}]},
    )
    provider._client = mock_client

    health = provider.check_health()
    assert health.is_healthy is True
    assert health.service_reachable is True
    assert health.model_installed is True
    assert health.error_message is None
    assert health.model_name == "qwen2.5-coder:3b"
    assert health.base_url == "http://localhost:11434"
    assert health.details["installed_models"] == ["qwen2.5-coder:3b", "llama3:8b"]

    # Verify 5.0s timeout applied per request and endpoint URL
    mock_client.get.assert_called_once_with("http://localhost:11434/api/tags", timeout=5.0)


@pytest.mark.parametrize("installed_tag", ["qwen2.5-coder", "qwen2.5-coder:latest"])
def test_check_health_untagged_model_matches_latest_or_exact(installed_tag):
    """Verify configured untagged model matches exact or :latest variants."""
    settings = Settings(model_name="qwen2.5-coder")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.return_value = make_response(
        200,
        json={"models": [{"name": installed_tag}]},
    )
    provider._client = mock_client

    health = provider.check_health()
    assert health.is_healthy is True
    assert health.model_installed is True


@pytest.mark.parametrize("mismatched_candidate", [
    "qwen2.5-coder:latest",
    "qwen2.5-coder:7b",
    "qwen2.5-coder",
    "llama3:8b",
])
def test_check_health_exact_tag_does_not_match_different_tags(mismatched_candidate):
    """Verify configured model with explicit tag requires exact match."""
    settings = Settings(model_name="qwen2.5-coder:3b")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.return_value = make_response(
        200,
        json={"models": [{"name": mismatched_candidate}]},
    )
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is True
    assert health.model_installed is False
    assert health.is_healthy is False
    assert "not installed on Ollama server" in health.error_message


def test_check_health_untagged_does_not_match_other_explicit_tag():
    """Verify untagged model does not match a different explicit tag (e.g. :3b)."""
    settings = Settings(model_name="qwen2.5-coder")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.return_value = make_response(
        200,
        json={"models": [{"name": "qwen2.5-coder:3b"}]},
    )
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is True
    assert health.model_installed is False
    assert health.is_healthy is False


def test_check_health_connection_failure():
    """Verify connection failure returns service_reachable=False and error details."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.side_effect = httpx.ConnectError("Connection refused")
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is False
    assert health.model_installed is False
    assert health.is_healthy is False
    assert "Could not connect to Ollama" in health.error_message
    assert health.details["error_type"] == "ConnectError"


def test_check_health_timeout():
    """Verify timeout returns service_reachable=False with 5.0s timeout diagnostic."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.side_effect = httpx.TimeoutException("Read timed out")
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is False
    assert health.model_installed is False
    assert health.is_healthy is False
    assert "Health check timed out after 5.0s" in health.error_message
    assert health.details["error_type"] == "TimeoutException"


def test_check_health_http_error():
    """Verify HTTP status error reports service_reachable=True but model_installed=False."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.return_value = make_response(500, text="Internal Server Error")
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is True
    assert health.model_installed is False
    assert health.is_healthy is False
    assert "HTTP error 500" in health.error_message
    assert health.details["status_code"] == 500


def test_check_health_malformed_json():
    """Verify malformed non-JSON payload returns descriptive diagnostic error."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.return_value = make_response(200, content=b"not json")
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is True
    assert health.model_installed is False
    assert health.is_healthy is False
    assert "malformed non-JSON" in health.error_message
    assert health.details["error_type"] == "MalformedResponse"


@pytest.mark.parametrize("invalid_payload", [
    {"wrong_key": []},
    {"models": "not a list"},
    {"models": None},
    "plain text",
])
def test_check_health_invalid_response_structure(invalid_payload):
    """Verify unexpected payload structure is rejected safely."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.get.return_value = make_response(200, json=invalid_payload)
    provider._client = mock_client

    health = provider.check_health()
    assert health.service_reachable is True
    assert health.model_installed is False
    assert health.is_healthy is False
    assert "invalid /api/tags response structure" in health.error_message


def test_check_health_does_not_mutate_client_default_timeout():
    """Verify per-request 5.0s timeout does not mutate the shared client timeout."""
    settings = Settings(request_timeout=45.0)
    provider = OllamaProvider(settings)
    client = provider._ensure_client()
    assert client.timeout.read == 45.0

    mock_get = MagicMock(return_value=make_response(200, json={"models": []}))
    client.get = mock_get

    provider.check_health()
    assert mock_get.call_args.kwargs["timeout"] == 5.0
    assert client.timeout.read == 45.0
    provider.close()


# -----------------------------------------------------------------------------
# 5. Stage B: Generation Diagnostics Tests (check_generation)
# -----------------------------------------------------------------------------

def test_check_generation_success():
    """Verify check_generation succeeds and captures latency on valid assistant message."""
    settings = Settings(model_name="qwen2.5-coder:3b")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "model": "qwen2.5-coder:3b",
            "message": {"role": "assistant", "content": "PONG"},
            "done": True,
        },
    )
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is True
    assert gen_status.error_message is None
    assert gen_status.response_time_ms >= 0.0

    # Verify request payload and 15.0s timeout
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0] == "http://localhost:11434/api/chat"
    assert kwargs["timeout"] == 15.0
    assert kwargs["json"] == {
        "model": "qwen2.5-coder:3b",
        "messages": [{"role": "user", "content": "Reply with exactly: PONG"}],
        "stream": False,
    }


@pytest.mark.parametrize("bad_response_json", [
    {"model": "qwen2.5-coder:3b", "message": {"role": "assistant", "content": ""}},
    {"model": "qwen2.5-coder:3b", "message": {"role": "assistant", "content": "   "}},
    {"model": "qwen2.5-coder:3b", "message": {"role": "user", "content": "PONG"}},
    {"model": "qwen2.5-coder:3b", "message": None},
    {"model": "qwen2.5-coder:3b"},
    ["invalid", "list"],
])
def test_check_generation_empty_or_missing_assistant_message(bad_response_json):
    """Verify check_generation reports failure when assistant message is absent or unusable."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(200, json=bad_response_json)
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is False
    assert gen_status.error_message is not None


def test_check_generation_connection_failure():
    """Verify connection error during generation check returns failure status."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.ConnectError("Daemon offline")
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is False
    assert "Connection failed during generation check" in gen_status.error_message


def test_check_generation_timeout():
    """Verify timeout during generation check returns failure status with 15.0s diagnostic."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.TimeoutException("Generation timed out")
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is False
    assert "Generation check timed out after 15.0s" in gen_status.error_message


def test_check_generation_http_error():
    """Verify HTTP 500 error returns failure status."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(500, text="CUDA out of memory")
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is False
    assert "HTTP error 500" in gen_status.error_message


def test_check_generation_http_404_model_not_found():
    """Verify HTTP 404 with model not found diagnostic is recognized."""
    settings = Settings(model_name="missing-model:latest")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(404, text='{"error": "model \'missing-model:latest\' not found"}')
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is False
    assert "not found on Ollama server (HTTP 404)" in gen_status.error_message


def test_check_generation_malformed_json():
    """Verify malformed JSON from generation check returns failure status."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(200, content=b"truncated json {")
    provider._client = mock_client

    gen_status = provider.check_generation()
    assert gen_status.generation_successful is False
    assert "Malformed response in generation check" in gen_status.error_message


# -----------------------------------------------------------------------------
# 6. Stage B: Model Capabilities Tests (get_capabilities)
# -----------------------------------------------------------------------------

def test_get_capabilities_valid_response():
    """Verify get_capabilities extracts all metadata correctly from complete /api/show response."""
    settings = Settings(model_name="qwen2.5-coder:3b", request_timeout=25.0)
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "details": {
                "parameter_size": "3.1B",
                "quantization_level": "Q4_K_M",
            },
            "model_info": {
                "general.architecture": "qwen2",
                "qwen2.context_length": 32768,
            },
            "parameters": "num_ctx 4096\nstop <|im_end|>",
            "capabilities": ["completion", "tools", "insert"],
        },
    )
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.model_name == "qwen2.5-coder:3b"
    assert caps.is_installed is True
    assert caps.architecture_context_length == 32768
    assert caps.configured_context_window == 4096
    assert caps.effective_runtime_context_window is None
    assert caps.advertised_tools is True
    assert caps.structured_tool_status == ToolSupportStatus.UNTESTED
    assert caps.parameter_size == "3.1B"
    assert caps.quantization_level == "Q4_K_M"

    # Verify request payload and configured timeout
    mock_client.post.assert_called_once_with(
        "http://localhost:11434/api/show",
        json={"model": "qwen2.5-coder:3b"},
        timeout=25.0,
    )


@pytest.mark.parametrize("arch, key, length", [
    ("llama", "llama.context_length", 131072),
    ("phi3", "phi3.context_length", 4096),
    ("mistral", "mistral.context_length", 32768),
])
def test_get_capabilities_architecture_context_keys(arch, key, length):
    """Verify context length extraction adapts to various GGUF architecture keys."""
    settings = Settings(model_name=f"{arch}-model")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "model_info": {
                "general.architecture": arch,
                key: length,
            },
        },
    )
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.architecture_context_length == length


def test_get_capabilities_fallback_context_key():
    """Verify fallback scan when general.architecture is absent but a context_length key exists."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "model_info": {
                "custom.context_length": 16384,
            },
        },
    )
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.architecture_context_length == 16384


def test_get_capabilities_configured_context_dict():
    """Verify num_ctx extraction when parameters is provided as a dict."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "parameters": {"num_ctx": 8192},
        },
    )
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.configured_context_window == 8192


def test_get_capabilities_missing_optional_metadata():
    """Verify missing optional metadata cleanly populates as None."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(200, json={})
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.architecture_context_length is None
    assert caps.configured_context_window is None
    assert caps.effective_runtime_context_window is None
    assert caps.advertised_tools is None
    assert caps.parameter_size is None
    assert caps.quantization_level is None
    assert caps.structured_tool_status == ToolSupportStatus.UNTESTED


@pytest.mark.parametrize("capabilities_field, expected_advertised", [
    (["completion", "insert"], False),
    ([], False),
    (None, None),
])
def test_get_capabilities_advertised_tools_variants(capabilities_field, expected_advertised):
    """Verify advertised_tools behaves correctly when tools capability is absent or None."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={"capabilities": capabilities_field} if capabilities_field is not None else {},
    )
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.advertised_tools is expected_advertised


def test_get_capabilities_malformed_optional_metadata():
    """Verify malformed optional metadata does not crash and yields None."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "model_info": "not_a_dict",
            "parameters": "num_ctx invalid_number",
            "details": ["not", "a", "dict"],
        },
    )
    provider._client = mock_client

    caps = provider.get_capabilities()
    assert caps.architecture_context_length is None
    assert caps.configured_context_window is None
    assert caps.parameter_size is None
    assert caps.quantization_level is None


def test_get_capabilities_connection_failure():
    """Verify connection error raises ProviderConnectionError preserving cause."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.ConnectError("Daemon unreachable")
    provider._client = mock_client

    with pytest.raises(ProviderConnectionError) as exc_info:
        provider.get_capabilities()
    assert isinstance(exc_info.value.cause, httpx.ConnectError)


def test_get_capabilities_timeout():
    """Verify timeout raises ProviderError preserving cause."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.TimeoutException("Read timed out")
    provider._client = mock_client

    with pytest.raises(ProviderError) as exc_info:
        provider.get_capabilities()
    assert isinstance(exc_info.value.cause, httpx.TimeoutException)


def test_get_capabilities_model_not_found():
    """Verify HTTP 404 for missing model raises ModelResponseError."""
    settings = Settings(model_name="non-existent")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(404, text='{"error": "model \'non-existent\' not found"}')
    provider._client = mock_client

    with pytest.raises(ModelResponseError, match="not found on Ollama server"):
        provider.get_capabilities()


def test_get_capabilities_server_error():
    """Verify HTTP 500 raises ProviderError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(500, text="Internal failure")
    provider._client = mock_client

    with pytest.raises(ProviderError, match="HTTP error 500|server error"):
        provider.get_capabilities()


def test_get_capabilities_malformed_json():
    """Verify non-JSON response raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(200, content=b"invalid { json")
    provider._client = mock_client

    with pytest.raises(ModelResponseError, match="malformed non-JSON"):
        provider.get_capabilities()


def test_get_capabilities_invalid_payload_type():
    """Verify non-dict payload raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(200, json=["unexpected", "list"])
    provider._client = mock_client

    with pytest.raises(ModelResponseError, match="unexpected payload type"):
        provider.get_capabilities()


# -----------------------------------------------------------------------------
# 7. Stage C: Request Serialization Tests (_serialize_request)
# -----------------------------------------------------------------------------

def test_serialize_request_system_and_user_messages():
    """Verify system and user messages serialize properly with role and content."""
    settings = Settings(model_name="qwen2.5-coder:3b")
    provider = OllamaProvider(settings)

    request = GenerationRequest(
        messages=[
            Message(role=Role.SYSTEM, content="You are a helpful assistant."),
            Message(role=Role.USER, content="Hello!"),
        ]
    )

    payload = provider._serialize_request(request)
    assert payload["model"] == "qwen2.5-coder:3b"
    assert payload["stream"] is False
    assert payload["messages"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
    ]
    assert "tools" not in payload
    assert "options" not in payload


def test_serialize_request_assistant_with_tool_calls_omits_synthetic_ids():
    """Verify assistant tool calls are serialized without synthetic or provider IDs."""
    settings = Settings()
    provider = OllamaProvider(settings)

    tool_call = ToolCall(
        id="call_custom_id_123",
        type="function",
        function=FunctionCall(name="read_file", arguments={"path": "/workspace/file.py"}),
    )
    request = GenerationRequest(
        messages=[
            Message(role=Role.USER, content="Read the file"),
            Message(role=Role.ASSISTANT, content=None, tool_calls=[tool_call]),
        ]
    )

    payload = provider._serialize_request(request)
    assistant_msg = payload["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["content"] == ""
    assert "tool_calls" in assistant_msg
    assert assistant_msg["tool_calls"] == [
        {
            "function": {
                "name": "read_file",
                "arguments": {"path": "/workspace/file.py"},
            }
        }
    ]
    # Ensure neither id nor tool_call_id is present in the outbound payload
    assert "id" not in assistant_msg["tool_calls"][0]
    assert "tool_call_id" not in assistant_msg["tool_calls"][0]


def test_serialize_request_tool_message_omits_tool_call_id():
    """Verify TOOL messages serialize with tool_name and do not send tool_call_id."""
    settings = Settings()
    provider = OllamaProvider(settings)

    request = GenerationRequest(
        messages=[
            Message(role=Role.USER, content="Run check"),
            Message(
                role=Role.TOOL,
                content="Execution output",
                tool_name="shell_exec",
                tool_call_id="call_999",
            ),
        ]
    )

    payload = provider._serialize_request(request)
    tool_msg = payload["messages"][1]
    assert tool_msg == {
        "role": "tool",
        "content": "Execution output",
        "tool_name": "shell_exec",
    }
    assert "tool_call_id" not in tool_msg
    assert "id" not in tool_msg


def test_serialize_request_tool_definitions():
    """Verify tool definitions are serialized matching Ollama JSON Schema specifications."""
    settings = Settings()
    provider = OllamaProvider(settings)

    tools = [
        ToolDefinition(
            type="function",
            function=FunctionDefinition(
                name="write_file",
                description="Writes content to a file",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            ),
        )
    ]
    request = GenerationRequest(
        messages=[Message(role=Role.USER, content="Write hello")],
        tools=tools,
    )

    payload = provider._serialize_request(request)
    assert "tools" in payload
    assert payload["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Writes content to a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        }
    ]


def test_serialize_request_generation_options_mapping():
    """Verify temperature and max_tokens (num_predict) are mapped and empty options omitted."""
    settings = Settings()
    provider = OllamaProvider(settings)

    # Both provided
    req1 = GenerationRequest(
        messages=[Message(role=Role.USER, content="Hello")],
        temperature=0.8,
        max_tokens=512,
    )
    p1 = provider._serialize_request(req1)
    assert p1["options"] == {"temperature": 0.8, "num_predict": 512}

    # Only temperature
    req2 = GenerationRequest(
        messages=[Message(role=Role.USER, content="Hello")],
        temperature=0.2,
    )
    p2 = provider._serialize_request(req2)
    assert p2["options"] == {"temperature": 0.2}

    # Only max_tokens
    req3 = GenerationRequest(
        messages=[Message(role=Role.USER, content="Hello")],
        max_tokens=1024,
    )
    p3 = provider._serialize_request(req3)
    assert p3["options"] == {"num_predict": 1024}

    # Neither provided
    req4 = GenerationRequest(
        messages=[Message(role=Role.USER, content="Hello")],
    )
    p4 = provider._serialize_request(req4)
    assert "options" not in p4


def test_serialize_request_empty_tools_omitted():
    """Verify empty tools list is not included in the outbound payload."""
    settings = Settings()
    provider = OllamaProvider(settings)

    request = GenerationRequest(
        messages=[Message(role=Role.USER, content="Hello")],
        tools=[],
    )
    payload = provider._serialize_request(request)
    assert "tools" not in payload


def test_serialize_request_mixed_conversation_history_order():
    """Verify mixed conversation history is serialized in the exact specified order."""
    settings = Settings()
    provider = OllamaProvider(settings)

    request = GenerationRequest(
        messages=[
            Message(role=Role.SYSTEM, content="System prompt"),
            Message(role=Role.USER, content="User prompt 1"),
            Message(
                role=Role.ASSISTANT,
                content="Calling tool",
                tool_calls=[ToolCall(function=FunctionCall(name="fetch", arguments={"q": "test"}))],
            ),
            Message(role=Role.TOOL, content="Tool output", tool_name="fetch"),
            Message(role=Role.USER, content="User prompt 2"),
        ]
    )

    payload = provider._serialize_request(request)
    assert len(payload["messages"]) == 5
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"
    assert payload["messages"][2]["role"] == "assistant"
    assert payload["messages"][3]["role"] == "tool"
    assert payload["messages"][4]["role"] == "user"



# -----------------------------------------------------------------------------
# 8. Stage C: Response Parsing Tests (_parse_generation_response)
# -----------------------------------------------------------------------------

def test_parse_generation_response_normal_text():
    """Verify normal text completion is parsed cleanly into GenerationResponse."""
    settings = Settings()
    provider = OllamaProvider(settings)

    raw_data = {
        "message": {"role": "assistant", "content": "Done editing the file."},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 80,
        "eval_count": 25,
    }

    res = provider._parse_generation_response(raw_data)
    assert res.content == "Done editing the file."
    assert res.tool_calls == []
    assert res.has_tool_calls is False
    assert res.finish_reason == FinishReason.STOP
    assert res.usage.prompt_tokens == 80
    assert res.usage.completion_tokens == 25
    assert res.usage.total_tokens == 105
    assert res.raw_response == raw_data


def test_parse_generation_response_empty_content_with_structured_tool_calls():
    """Verify response with empty text content but structured tool calls parses cleanly."""
    settings = Settings()
    provider = OllamaProvider(settings)

    raw_data = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Tokyo"},
                    }
                }
            ],
        },
        "done": True,
        "done_reason": "stop",
    }

    res = provider._parse_generation_response(raw_data)
    assert res.content == ""
    assert res.has_tool_calls is True
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].function.name == "get_weather"
    assert res.tool_calls[0].function.arguments == {"city": "Tokyo"}
    assert res.tool_calls[0].id.startswith("call_")
    assert res.finish_reason == FinishReason.TOOL_CALLS


def test_parse_generation_response_tool_calls_json_string_arguments():
    """Verify tool call arguments represented as JSON strings are parsed to dictionaries."""
    settings = Settings()
    provider = OllamaProvider(settings)

    raw_data = {
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "function": {
                        "name": "edit_file",
                        "arguments": '{"path": "app.py", "line": 42}',
                    }
                }
            ],
        },
        "done": True,
    }

    res = provider._parse_generation_response(raw_data)
    assert res.tool_calls[0].function.name == "edit_file"
    assert res.tool_calls[0].function.arguments == {"path": "app.py", "line": 42}


def test_parse_generation_response_missing_arguments_defaults_to_dict():
    """Verify missing or None arguments in tool calls default to empty dictionary."""
    settings = Settings()
    provider = OllamaProvider(settings)

    raw_data = {
        "message": {
            "role": "assistant",
            "tool_calls": [
                {"function": {"name": "list_files", "arguments": None}},
                {"function": {"name": "get_status"}},
            ],
        },
        "done": True,
    }

    res = provider._parse_generation_response(raw_data)
    assert len(res.tool_calls) == 2
    assert res.tool_calls[0].function.arguments == {}
    assert res.tool_calls[1].function.arguments == {}


def test_parse_generation_response_preserves_provider_tool_id():
    """Verify provider-supplied tool-call ID is preserved when non-empty."""
    settings = Settings()
    provider = OllamaProvider(settings)

    raw_data = {
        "message": {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "provider_call_abc123",
                    "function": {"name": "check_status", "arguments": {}},
                }
            ],
        },
        "done": True,
    }

    res = provider._parse_generation_response(raw_data)
    assert res.tool_calls[0].id == "provider_call_abc123"


@pytest.mark.parametrize("missing_id", [None, "", "   "])
def test_parse_generation_response_generates_id_when_missing_or_whitespace(missing_id):
    """Verify synthetic UUID ID is generated when tool-call ID is missing or empty."""
    settings = Settings()
    provider = OllamaProvider(settings)

    entry = {"function": {"name": "read_logs", "arguments": {}}}
    if missing_id is not None:
        entry["id"] = missing_id

    raw_data = {
        "message": {
            "role": "assistant",
            "tool_calls": [entry],
        },
        "done": True,
    }

    res = provider._parse_generation_response(raw_data)
    assert res.tool_calls[0].id is not None
    assert res.tool_calls[0].id.startswith("call_")
    assert len(res.tool_calls[0].id) == 17  # 'call_' (5) + 12 hex chars


def test_parse_generation_response_does_not_promote_json_text_in_content():
    """Verify JSON text in message.content is never promoted into a structured tool call."""
    settings = Settings()
    provider = OllamaProvider(settings)

    json_text = '{"name": "execute_cmd", "arguments": {"cmd": "ls -la"}}'
    raw_data = {
        "message": {
            "role": "assistant",
            "content": json_text,
        },
        "done": True,
        "done_reason": "stop",
    }

    res = provider._parse_generation_response(raw_data)
    assert res.content == json_text
    assert res.tool_calls == []
    assert res.has_tool_calls is False
    assert res.finish_reason == FinishReason.STOP


def test_parse_generation_response_multiple_tool_calls():
    """Verify multiple tool calls are parsed in order."""
    settings = Settings()
    provider = OllamaProvider(settings)

    raw_data = {
        "message": {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "tool_a", "arguments": {"a": 1}}},
                {"id": "call_2", "function": {"name": "tool_b", "arguments": {"b": 2}}},
            ],
        },
        "done": True,
    }

    res = provider._parse_generation_response(raw_data)
    assert len(res.tool_calls) == 2
    assert res.tool_calls[0].id == "call_1"
    assert res.tool_calls[0].function.name == "tool_a"
    assert res.tool_calls[1].id == "call_2"
    assert res.tool_calls[1].function.name == "tool_b"


def test_parse_generation_response_token_counts():
    """Verify missing, present, and calculated total token counts."""
    settings = Settings()
    provider = OllamaProvider(settings)

    # Present counts
    r1 = provider._parse_generation_response({
        "message": {"role": "assistant", "content": "ok"},
        "prompt_eval_count": 100,
        "eval_count": 50,
    })
    assert r1.usage.prompt_tokens == 100
    assert r1.usage.completion_tokens == 50
    assert r1.usage.total_tokens == 150

    # Missing counts default to 0
    r2 = provider._parse_generation_response({
        "message": {"role": "assistant", "content": "ok"},
    })
    assert r2.usage.prompt_tokens == 0
    assert r2.usage.completion_tokens == 0
    assert r2.usage.total_tokens == 0


@pytest.mark.parametrize("done_reason, has_tools, expected_finish_reason", [
    ("stop", False, FinishReason.STOP),
    ("length", False, FinishReason.LENGTH),
    ("stop", True, FinishReason.TOOL_CALLS),
    ("unknown_reason", False, FinishReason.STOP),
    (None, False, FinishReason.STOP),
])
def test_parse_generation_response_finish_reasons(done_reason, has_tools, expected_finish_reason):
    """Verify finish reason mapping follows precedence rules."""
    settings = Settings()
    provider = OllamaProvider(settings)

    msg = {"role": "assistant", "content": "hello"}
    if has_tools:
        msg["tool_calls"] = [{"function": {"name": "my_tool", "arguments": {}}}]

    raw_data = {"message": msg, "done_reason": done_reason, "done": True}
    res = provider._parse_generation_response(raw_data)
    assert res.finish_reason == expected_finish_reason


# -----------------------------------------------------------------------------
# 9. Stage C: Malformed Response Tests
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("invalid_payload", [
    "not a dict",
    ["list", "payload"],
    None,
])
def test_parse_generation_response_non_dict_payload_raises(invalid_payload):
    """Verify non-dictionary payload raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="must be a JSON object"):
        provider._parse_generation_response(invalid_payload)


@pytest.mark.parametrize("bad_message_container", [
    {},
    {"message": None},
    {"message": "not a dict"},
    {"message": [1, 2, 3]},
])
def test_parse_generation_response_missing_or_non_dict_message_raises(bad_message_container):
    """Verify missing or non-dictionary message raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="missing required 'message' object"):
        provider._parse_generation_response(bad_message_container)


def test_parse_generation_response_wrong_role_raises():
    """Verify message role other than assistant raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="Expected message role 'assistant'"):
        provider._parse_generation_response({"message": {"role": "user", "content": "hi"}})


def test_parse_generation_response_invalid_content_type_raises():
    """Verify non-string content raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="Message content must be string or None"):
        provider._parse_generation_response({"message": {"role": "assistant", "content": 12345}})


def test_parse_generation_response_non_list_tool_calls_raises():
    """Verify non-list tool_calls raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="Message tool_calls must be a list"):
        provider._parse_generation_response({
            "message": {"role": "assistant", "tool_calls": "not a list"}
        })


def test_parse_generation_response_invalid_tool_call_entry_raises():
    """Verify non-dictionary tool call item raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="must be a dictionary"):
        provider._parse_generation_response({
            "message": {"role": "assistant", "tool_calls": ["string item"]}
        })


def test_parse_generation_response_missing_function_dict_raises():
    """Verify tool call missing 'function' dictionary raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="missing required 'function' dictionary"):
        provider._parse_generation_response({
            "message": {"role": "assistant", "tool_calls": [{"other": 1}]}
        })


@pytest.mark.parametrize("invalid_fn_name", [None, "", "   ", 123])
def test_parse_generation_response_invalid_function_name_raises(invalid_fn_name):
    """Verify empty or non-string function name raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="invalid or empty function name"):
        provider._parse_generation_response({
            "message": {"role": "assistant", "tool_calls": [{"function": {"name": invalid_fn_name}}]}
        })


def test_parse_generation_response_invalid_arguments_type_raises():
    """Verify arguments type other than dict, str, or None raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="Invalid arguments type for tool call"):
        provider._parse_generation_response({
            "message": {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "test_fn", "arguments": [1, 2, 3]}}],
            }
        })


def test_parse_generation_response_malformed_json_arguments_raises():
    """Verify unparseable JSON argument string raises ModelResponseError with cause."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="invalid JSON in tool arguments") as exc_info:
        provider._parse_generation_response({
            "message": {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "test_fn", "arguments": "{malformed json"}}]
            }
        })
    assert isinstance(exc_info.value.cause, json.JSONDecodeError)


@pytest.mark.parametrize("non_dict_json", [
    '["item1", "item2"]',
    '"just a string"',
    '42',
    'true',
    'null',
])
def test_parse_generation_response_arguments_json_not_a_dict_raises(non_dict_json):
    """Verify JSON argument string decoding to non-dict raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)
    with pytest.raises(ModelResponseError, match="must decode to a dictionary"):
        provider._parse_generation_response({
            "message": {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "test_fn", "arguments": non_dict_json}}]
            }
        })


@pytest.mark.parametrize("field_name", ["prompt_eval_count", "eval_count"])
@pytest.mark.parametrize("invalid_count", [-1, -10, "ten", True, False, [1]])
def test_parse_generation_response_invalid_token_counts_raises(field_name, invalid_count):
    """Verify negative, boolean, or non-integer token counts raise ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    with pytest.raises(ModelResponseError, match=f"Invalid {field_name} value"):
        provider._parse_generation_response({
            "message": {"role": "assistant", "content": "ok"},
            field_name: invalid_count,
        })


# -----------------------------------------------------------------------------
# 10. Stage C: Generation Execution & Error Handling Tests (generate)
# -----------------------------------------------------------------------------

def test_generate_end_to_end_success():
    """Verify generate() executes POST /api/chat with correct payload and returns response."""
    settings = Settings(model_name="qwen2.5-coder:3b", request_timeout=60.0)
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={
            "model": "qwen2.5-coder:3b",
            "message": {"role": "assistant", "content": "File created."},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 50,
            "eval_count": 10,
        },
    )
    provider._client = mock_client

    request = GenerationRequest(
        messages=[Message(role=Role.USER, content="Create file")],
        temperature=0.3,
    )

    response = provider.generate(request)
    assert response.content == "File created."
    assert response.finish_reason == FinishReason.STOP
    assert response.usage.total_tokens == 60

    # Verify HTTP request details
    mock_client.post.assert_called_once()
    args, kwargs = mock_client.post.call_args
    assert args[0] == "http://localhost:11434/api/chat"
    assert kwargs["timeout"] == 60.0
    assert kwargs["json"]["model"] == "qwen2.5-coder:3b"
    assert kwargs["json"]["stream"] is False
    assert kwargs["json"]["options"] == {"temperature": 0.3}


def test_generate_connection_failure_raises_provider_connection_error():
    """Verify network connection failure raises ProviderConnectionError with cause."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.ConnectError("Daemon unreachable")
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ProviderConnectionError) as exc_info:
        provider.generate(request)
    assert isinstance(exc_info.value.cause, httpx.ConnectError)


def test_generate_timeout_raises_provider_error():
    """Verify request timeout raises ProviderError with cause."""
    settings = Settings(request_timeout=30.0)
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.TimeoutException("Read timed out")
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ProviderError) as exc_info:
        provider.generate(request)
    assert isinstance(exc_info.value.cause, httpx.TimeoutException)


def test_generate_http_404_model_not_found_raises_model_response_error():
    """Verify HTTP 404 with missing model message raises ModelResponseError."""
    settings = Settings(model_name="missing-model:latest")
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        404, text='{"error": "model \'missing-model:latest\' not found"}'
    )
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ModelResponseError, match="not found on Ollama server"):
        provider.generate(request)


def test_generate_http_404_other_endpoint_error_raises_provider_error():
    """Verify HTTP 404 for missing endpoint raises ProviderError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(404, text="404 page not found")
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ProviderError, match="Ollama endpoint not found"):
        provider.generate(request)


def test_generate_http_500_raises_provider_error():
    """Verify HTTP 500 server crash raises ProviderError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(500, text="GPU crashed")
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ProviderError, match="Ollama server error"):
        provider.generate(request)


def test_generate_malformed_response_json_raises_model_response_error():
    """Verify malformed JSON from API raises ModelResponseError."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(200, content=b"invalid { json")
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ModelResponseError, match="malformed non-JSON payload"):
        provider.generate(request)


def test_generate_parsing_domain_exception_not_rewrapped():
    """Verify ModelResponseError from response parsing propagates directly."""
    settings = Settings()
    provider = OllamaProvider(settings)

    mock_client = MagicMock()
    mock_client.post.return_value = make_response(
        200,
        json={"message": {"role": "assistant", "tool_calls": [{"function": {"name": "test", "arguments": "{bad"}}]}},
    )
    provider._client = mock_client

    request = GenerationRequest(messages=[Message(role=Role.USER, content="Hello")])
    with pytest.raises(ModelResponseError, match="invalid JSON in tool arguments"):
        provider.generate(request)




