# Phase 2 — Milestone 2.2.3: LLM Provider Interface and Ollama Integration Design (Final Specification)

---

## 1. Design Objectives

Milestone 2.2.3 establishes the foundation for model communication in YOK AI. The core design objectives are:

1. **Provider Independence**: Decouple agent reasoning and execution from specific LLM vendors. The agent core interacts exclusively with an abstract provider interface.
2. **Strict Schema Normalization**: Standardize messages, requests, responses, and tool declarations using Pydantic v2.
3. **Structured Tool Calling Distinction**: Explicitly distinguish between native, structured API tool calls (emitted via provider-level function calling) and plain assistant text that happens to contain JSON or markdown code blocks.
4. **Resilient Ollama Integration**: Implement a direct, lightweight HTTP adapter for Ollama (`/api/chat`, `/api/tags`, and `/api/show`) via `httpx`, avoiding external monolithic agent frameworks.
5. **Config-Driven Factory**: Provide a pluggable registry/factory that instantiates the configured provider on demand based on `yok_ai.config.Settings`.
6. **Defensive Error Handling**: Inspect HTTP response payloads and map low-level HTTP and JSON failures into the domain exception taxonomy established in Milestone 2.2.2 (`ProviderError`, `ProviderConnectionError`, `ModelResponseError`), preserving underlying exception chains while letting unexpected programming errors surface naturally.
7. **Empirical Capability Verification**: Never assume model capabilities (such as context window length or structured tool calling); verify them through Ollama metadata APIs (`/api/show`, `/api/tags`) and dedicated integration test fixtures.
8. **Lifecycle & Resource Management**: Ensure clean HTTP client cleanup via explicit `close()` and Python context-manager support (`__enter__` / `__exit__`).
9. **Test Suite Compatibility**: Maintain compatibility with the existing flat test structure in `tests/` without reorganizing established test suites.

---

## 2. Architecture & Data Flow

```
                                    +-----------------------+
                                    |     Agent Core        |
                                    | (Future Milestone)    |
                                    +-----------------------+
                                                |
                                                v
                               +---------------------------------+
                               |     Provider Factory            |
                               |  get_llm_provider(settings)     |
                               +---------------------------------+
                                                |
                                                v
+----------------------------------------------------------------------------------------------------+
|                                  LLM Provider Subsystem                                            |
|                                                                                                    |
|    +------------------------------------------------------------------------------------------+    |
|    |                             LLMProvider (Abstract Base Class)                            |    |
|    |   + check_health() -> HealthStatus                                                       |    |
|    |   + check_generation() -> GenerationHealthStatus                                         |    |
|    |   + get_capabilities() -> ModelCapabilities                                              |    |
|    |   + generate(request: GenerationRequest) -> GenerationResponse                           |    |
|    |   + close() -> None                                                                      |    |
|    |   + __enter__() / __exit__()                                                             |    |
|    +------------------------------------------------------------------------------------------+    |
|                                                ▲                                                   |
|                                                │ implements                                        |
|                     +--------------------------+--------------------------+                        |
|                     |                                                     | (Future Providers)     |
|    +----------------------------------+                 +-------------------------------------+    |
|    |          OllamaProvider          |                 |     OpenAIProvider / GeminiProvider |    |
|    |  - httpx.Client (managed lifecycle)|               +-------------------------------------+    |
|    |  - Request Serializer            |                                                            |
|    |  - Response Parser & Normalizer  |                                                            |
|    +----------------------------------+                                                            |
+----------------------------------------------------------------------------------------------------+
                      |
                      | HTTP REST (POST /api/chat, GET /api/tags, POST /api/show)
                      v
       +------------------------------+
       |   Ollama Local Service       |
       |   (http://localhost:11434)   |
       +------------------------------+
                      |
                      v
       +------------------------------+
       | Model: qwen2.5-coder:3b      |
       +------------------------------+
```

---

## 3. Minimal Compatible File Structure

The project currently uses a flat test layout in `tests/` (`test_config.py` and `test_exceptions.py`). To prevent unnecessary file churn or breaking existing test discovery, the new tests reside directly in `tests/`:

```text
src/yok_ai/
├── config.py                        # Existing: Settings class
├── exceptions.py                    # Existing: YokAIError hierarchy
│
└── llm/                             # LLM Subsystem
    ├── __init__.py                  # Exposes get_llm_provider and main schemas
    ├── base.py                      # LLMProvider Abstract Base Class with lifecycle
    ├── types.py                     # Pydantic schemas (Message, ToolCall, GenerationResponse, etc.)
    ├── factory.py                   # Provider registry and instantiation factory
    └── providers/                   # Specific provider implementations
        ├── __init__.py
        └── ollama.py                # Ollama HTTP implementation via httpx

tests/
├── test_config.py                   # Existing configuration unit tests
├── test_exceptions.py               # Existing exception unit tests
├── test_llm_types.py                # Unit tests for schema validation & serialization
├── test_llm_factory.py              # Unit tests for provider factory
├── test_ollama_provider.py          # Mocked unit tests for Ollama HTTP adapter
└── test_ollama_live.py              # Live integration tests against running Ollama daemon
```

---

## 4. Architectural Decisions & Interface Specification

### 4.1 Interface Choice: `abc.ABC` vs. `typing.Protocol`
`abc.ABC` is chosen because:
- It enforces method implementation at instantiation time (`TypeError` if `generate` or `close` is missing).
- It provides built-in context manager implementation (`__enter__` returns `self`, `__exit__` calls `self.close()`).
- It guarantees that all providers implement lifecycle cleanup.

### 4.2 Abstract Base Class Contract (`src/yok_ai/llm/base.py`)

```python
from abc import ABC, abstractmethod
from types import TracebackType
from typing import Optional, Type
from yok_ai.config import Settings
from yok_ai.llm.types import (
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    ModelCapabilities,
)


class LLMProvider(ABC):
    """Abstract Base Class defining the contract for all LLM backends."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    def check_health(self) -> HealthStatus:
        """Perform a lightweight service-reachability and model-installation check.
        
        Does NOT invoke text generation. Safe for high-frequency or startup checks.
        
        Returns:
            HealthStatus: Service reachability and local model installation status.
        """
        pass

    @abstractmethod
    def check_generation(self) -> GenerationHealthStatus:
        """Perform an optional end-to-end inference verification check.
        
        Dispatches a minimal prompt to verify model load, execution, and memory allocation.
        
        Returns:
            GenerationHealthStatus: Result of the test generation cycle.
        """
        pass

    @abstractmethod
    def get_capabilities(self) -> ModelCapabilities:
        """Query and return model metadata and functional support.
        
        Inspects provider metadata endpoints (/api/show, /api/tags) rather than
        relying on hardcoded assumptions.
        
        Returns:
            ModelCapabilities: Discovered and verified model metadata.
        """
        pass

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute a completion request against the LLM provider.
        
        Args:
            request: Standardized generation request containing messages, tools, and options.
            
        Returns:
            GenerationResponse: Standardized response with text and/or structured tool calls.
            
        Raises:
            ProviderConnectionError: If network connection to provider fails.
            ProviderError: If request times out or returns unhandled HTTP errors.
            ModelResponseError: If response is malformed, model not found, or JSON invalid.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Release underlying HTTP client resources and close open network connections."""
        pass

    def __enter__(self) -> "LLMProvider":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        self.close()
```

---

## 5. Standardized Schemas & Validation Rules (`src/yok_ai/llm/types.py`)

All schemas are constructed using **Pydantic v2** (`BaseModel`) with strict type validation.

### 5.1 Role Enum & Message Validation Rules
Validation rules strictly govern each role:
1. **Tool Calls Restriction**:
   - `tool_calls` is strictly reserved for the `ASSISTANT` role.
   - Any non-assistant message supplying `tool_calls`—**including an explicitly supplied empty list `tool_calls=[]`**—is rejected with a `ValueError`.
2. **`SYSTEM` & `USER` Messages**:
   - Must contain non-empty text in `content`.
   - Cannot contain `tool_calls`, `tool_call_id`, or `tool_name`.
3. **`ASSISTANT` Messages**:
   - Must contain either non-empty text in `content` OR a non-empty list of `tool_calls` (or both).
   - An assistant message with `content=""` or `content=None` is **explicitly valid** when `tool_calls` contains at least one structured tool call.
   - Cannot contain `tool_call_id` or `tool_name`.
4. **`TOOL` Messages**:
   - Represents the execution output of a tool.
   - Must contain string `content` (the stringified output or error message).
   - **Empty string content is permitted** (e.g. commands producing no output or reading an empty file), but `content=None` is rejected.
   - Must contain a non-empty `tool_name` identifying the executed tool.
   - Can optionally contain `tool_call_id`.
   - Cannot contain `tool_calls`.

```python
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FunctionCall(BaseModel):
    """Structured representation of a function call invocation."""
    name: str = Field(..., description="Name of the function to invoke")
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parsed JSON arguments conforming to function parameter schema",
    )


class ToolCall(BaseModel):
    """Represents an API-level structured tool invocation."""
    id: Optional[str] = Field(
        default=None,
        description="Unique identifier for the tool call (optional; preserved if provider returns it, generated internally if absent)",
    )
    type: Literal["function"] = Field(
        default="function",
        description="Type of tool call, strictly restricted to 'function'",
    )
    function: FunctionCall


class Message(BaseModel):
    """Standardized message schema across conversation history."""
    role: Role
    content: Optional[str] = Field(
        default=None,
        description="Text content of the message",
    )
    tool_calls: Optional[List[ToolCall]] = Field(
        default=None,
        description="Structured tool calls emitted by the assistant (only valid for ASSISTANT role)",
    )
    tool_call_id: Optional[str] = Field(
        default=None,
        description="Identifier of the tool call this message responds to (only valid for TOOL role)",
    )
    tool_name: Optional[str] = Field(
        default=None,
        description="Name of the tool that generated this output (required for TOOL role)",
    )

    @model_validator(mode="after")
    def validate_message_rules(self) -> "Message":
        # Rule 1: tool_calls are strictly forbidden on non-assistant messages (even empty list [])
        if self.role != Role.ASSISTANT:
            if self.tool_calls is not None:
                raise ValueError(
                    f"tool_calls cannot be specified on {self.role.value} messages (must be None)"
                )

        # Rule 2: tool_call_id and tool_name belong only to TOOL role
        if self.role != Role.TOOL:
            if self.tool_call_id is not None:
                raise ValueError(f"tool_call_id cannot be specified on {self.role.value} messages")
            if self.tool_name is not None:
                raise ValueError(f"tool_name cannot be specified on {self.role.value} messages")

        # Rule 3: TOOL messages must specify non-empty tool_name and string content (empty string allowed, None rejected)
        if self.role == Role.TOOL:
            if not self.tool_name or not self.tool_name.strip():
                raise ValueError("TOOL messages must specify a non-empty 'tool_name'")
            if self.content is None:
                raise ValueError("TOOL messages must specify string 'content' (empty string allowed, None rejected)")

        # Rule 4: SYSTEM and USER messages must have non-empty content
        if self.role in (Role.SYSTEM, Role.USER):
            if self.content is None or self.content.strip() == "":
                raise ValueError(f"{self.role.value.capitalize()} messages must contain non-empty content")

        # Rule 5: ASSISTANT must have either non-empty content or non-empty tool_calls
        if self.role == Role.ASSISTANT:
            has_text = self.content is not None and self.content.strip() != ""
            has_tools = self.tool_calls is not None and len(self.tool_calls) > 0
            if not has_text and not has_tools:
                raise ValueError(
                    "ASSISTANT messages must have either non-empty text content or at least one structured tool call"
                )

        return self
```

### 5.2 Tool Definitions & Declarations

```python
class FunctionDefinition(BaseModel):
    """Specification of an invokable function conforming to JSON Schema."""
    name: str = Field(..., description="Unique name of the function")
    description: str = Field(..., description="Detailed description of function behavior")
    parameters: Dict[str, Any] = Field(
        ...,
        description="JSON Schema object defining accepted parameters and types",
    )


class ToolDefinition(BaseModel):
    """Tool wrapper declaring capabilities to the LLM."""
    type: Literal["function"] = "function"
    function: FunctionDefinition
```

### 5.3 Request, Response, and Token Usage

```python
class FinishReason(str, Enum):
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    ERROR = "error"


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class GenerationRequest(BaseModel):
    """Standardized input payload for LLMProvider.generate()."""
    messages: List[Message] = Field(..., min_length=1)
    tools: Optional[List[ToolDefinition]] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)


class GenerationResponse(BaseModel):
    """Standardized output returned by LLMProvider.generate()."""
    content: Optional[str] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)
    finish_reason: FinishReason = FinishReason.STOP
    usage: TokenUsage = Field(default_factory=TokenUsage)
    raw_response: Optional[Dict[str, Any]] = None

    @property
    def has_tool_calls(self) -> bool:
        """Determines if the response contains genuine structured tool calls."""
        return len(self.tool_calls) > 0
```

---

## 6. Capability Reporting & Context-Window Metadata

### 6.1 Three Distinct Context-Window Concepts
To prevent ambiguity and avoid unverified claims, three separate context-window metrics are modeled:
1. **`architecture_context_length`**: Maximum context length supported by the underlying model architecture, parsed from GGUF metadata in `/api/show` `model_info` (e.g. `qwen2.context_length`).
2. **`configured_context_window`**: Context window configured in the model's Modelfile, parsed from the `parameters` string in `/api/show` (e.g. `num_ctx 4096`).
3. **`effective_runtime_context_window`**: The actual runtime context window in effect during active generation. If unspecified or unknown, it **must remain `None`**. The provider never assumes or asserts a universal default.

### 6.2 Structured Tool Capability Status
Structured tool calling capability is reported as a tri-state outcome:
- **`OBSERVED`**: A structured tool call was successfully observed and parsed in an empirical test.
- **`NOT_OBSERVED`**: The test completed successfully (model responded), but the model chose not to emit a structured tool call. *(Crucial: A single plain-text response does NOT permanently classify the model as unsupported).*
- **`INCONCLUSIVE`**: The test could not be evaluated due to a network timeout, connection failure, model loading failure, or malformed server response.

```python
class ToolSupportStatus(str, Enum):
    OBSERVED = "observed"
    NOT_OBSERVED = "not_observed"
    INCONCLUSIVE = "inconclusive"
    UNTESTED = "untested"


class ModelCapabilities(BaseModel):
    """Capabilities of the active model, distinguishing discovered from verified traits."""
    model_name: str
    is_installed: bool
    architecture_context_length: Optional[int] = Field(
        default=None,
        description="Architecture limit from GGUF model_info (e.g. qwen2.context_length), or None if unknown",
    )
    configured_context_window: Optional[int] = Field(
        default=None,
        description="Configured context length from Modelfile parameters (num_ctx), or None if unspecified",
    )
    effective_runtime_context_window: Optional[int] = Field(
        default=None,
        description="Actual runtime context window active during generation, or None if unknown",
    )
    advertised_tools: Optional[bool] = Field(
        default=None,
        description="Whether Ollama advertises tool capability for this model family/tag, or None if unknown",
    )
    structured_tool_status: ToolSupportStatus = Field(
        default=ToolSupportStatus.UNTESTED,
        description="Empirical structured tool calling evaluation status",
    )
    parameter_size: Optional[str] = Field(
        default=None,
        description="Reported parameter size (e.g. '3.2B') from Ollama /api/show",
    )
    quantization_level: Optional[str] = Field(
        default=None,
        description="Quantization format (e.g. 'Q4_K_M') from Ollama /api/show",
    )
```

---

## 7. Health Checking Specification: Two-Tier Operational Checks

Operational checks are explicitly bifurcated:

```
[Health Check Tiers]
   │
   ├── 1. check_health() -> HealthStatus
   │      - Lightweight, zero inference cost.
   │      - Checks HTTP connection to /api/tags (timeout: 5.0s).
   │      - Checks whether settings.model_name exists in local library.
   │      - Safe for startup and periodic heartbeat checks.
   │
   └── 2. check_generation() -> GenerationHealthStatus
          - Active inference check.
          - Dispatches minimal prompt ("PONG") to /api/chat (timeout: 15.0s).
          - Verifies model weights load into memory and inference engine functions.
          - Used for initial environment validation and diagnostics.
```

```python
class HealthStatus(BaseModel):
    """Result of lightweight service reachability and model presence check."""
    service_reachable: bool = Field(..., description="Ollama daemon is reachable over HTTP")
    model_installed: bool = Field(..., description="Target model is present in local library")
    base_url: str
    model_name: str
    error_message: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_healthy(self) -> bool:
        return self.service_reachable and self.model_installed


class GenerationHealthStatus(BaseModel):
    """Result of active end-to-end inference verification."""
    generation_successful: bool = Field(..., description="Model successfully generated a response")
    response_time_ms: float = Field(default=0.0, description="Latency of the test inference in milliseconds")
    error_message: Optional[str] = None
```

---

## 8. Ollama Provider Implementation Design (`src/yok_ai/llm/providers/ollama.py`)

### 8.1 HTTP Client Lifecycle & Resource Management
`OllamaProvider` manages an internal `httpx.Client` instance:
- Instantiated in `__init__` with connection pooling and timeouts configured from `settings.request_timeout`.
- Cleaned up in `close()`: closes client transport and socket connections.
- Compatible with context managers: `with OllamaProvider(settings) as provider: ...`.

### 8.2 Synthetic Tool-Call ID Management
Ollama's `/api/chat` returns tool calls without unique IDs:
1. **Preserve When Available**: If Ollama or a future update supplies an `id` field in `tool_calls`, the adapter preserves it as `tc.id`.
2. **Generate Unique Non-Colliding IDs**: When `id` is `None` or empty, the adapter generates an internal UUID-based ID: `f"call_{uuid.uuid4().hex[:12]}"`. This prevents collisions across multiple conversation turns.
3. **Never Send Synthetic IDs Outbound**: When serializing `tool` or `assistant` messages to send back to Ollama's `/api/chat`, synthetic IDs are **never sent** unless Ollama explicitly accepts them, preventing rejected requests due to unrecognized schema fields.

### 8.3 Outbound Message Serialization Rules
- **`system`**: `{"role": "system", "content": m.content}`
- **`user`**: `{"role": "user", "content": m.content}`
- **`assistant`**:
  - `{"role": "assistant", "content": m.content or ""}`
  - If `m.tool_calls` present:
    ```python
    "tool_calls": [
        {
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
        }
        for tc in m.tool_calls
    ]
    ```
- **`tool`**:
  - Formatted strictly as: `{"role": "tool", "content": m.content, "tool_name": m.tool_name}`.
  - Does NOT send `tool_call_id` or extra internal metadata.

### 8.4 Generation Options Mapping
Options map strictly without injecting assumed defaults:
- `request.temperature` $\rightarrow$ `options["temperature"]` (only if explicitly set).
- `request.max_tokens` $\rightarrow$ `options["num_predict"]` (only if explicitly set).
- Unspecified options are omitted from the JSON payload.

### 8.5 Ollama `/api/show` Payload Specification
When inspecting model capabilities in `get_capabilities()`:
- Endpoint: `POST {base_url}/api/show`
- Request Payload:
  ```json
  {"model": "qwen2.5-coder:3b"}
  ```
- The field name is explicitly `"model"`, matching Ollama's API specification.

---

## 9. Error-Handling Strategy & Exception Mapping

Error handling intercepts low-level network and protocol failures, converting them to the domain hierarchy while letting unexpected programming bugs (`TypeError`, `AttributeError`, `KeyError`) propagate cleanly:

```python
try:
    response = self.client.post(
        f"{self.base_url}/api/chat",
        json=payload,
        timeout=self.timeout,
    )
    response.raise_for_status()
    raw_json = response.json()

except httpx.ConnectError as err:
    raise ProviderConnectionError(
        f"Could not connect to Ollama at '{self.base_url}'. Ensure Ollama daemon is running.",
        cause=err,
    ) from err

except httpx.TimeoutException as err:
    raise ProviderError(
        f"Request to Ollama at '{self.base_url}' timed out after {self.timeout}s.",
        cause=err,
    ) from err

except httpx.HTTPStatusError as err:
    status_code = err.response.status_code
    error_text = err.response.text.strip()

    if status_code == 404:
        # Inspect body to differentiate missing model from missing endpoint route
        if "model" in error_text.lower() and "not found" in error_text.lower():
            raise ModelResponseError(
                f"Configured model '{self.settings.model_name}' not found on Ollama server. "
                f"Action: Run 'ollama pull {self.settings.model_name}'.",
                cause=err,
            ) from err
        raise ProviderError(
            f"Ollama endpoint not found (HTTP 404): {error_text}",
            cause=err,
        ) from err

    elif status_code >= 500:
        raise ProviderError(
            f"Ollama server error (HTTP {status_code}): {error_text}",
            cause=err,
        ) from err

    raise ProviderError(
        f"Ollama HTTP error {status_code}: {error_text}",
        cause=err,
    ) from err

except (json.JSONDecodeError, ValueError) as err:
    raise ModelResponseError(
        f"Ollama returned malformed non-JSON payload or invalid response structure: {err}",
        cause=err,
    ) from err
```

#### Tool Argument Parsing Guard:
When parsing tool arguments from `message.tool_calls`:
- If `arguments` is a string, wrap `json.loads(args_str)` in a `try...except (json.JSONDecodeError, TypeError)` block and raise `ModelResponseError(f"Model generated invalid JSON in tool arguments for '{name}': {args_str}", cause=err) from err`.

---

## 10. Provider Factory (`src/yok_ai/llm/factory.py`)

A decoupled registry pattern allows registering and instantiating providers without modifying the agent core:

```python
from typing import Dict, Type
from yok_ai.config import Settings
from yok_ai.exceptions import ConfigurationError
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.providers.ollama import OllamaProvider

_PROVIDER_REGISTRY: Dict[str, Type[LLMProvider]] = {
    "ollama": OllamaProvider,
}


def register_provider(name: str, provider_cls: Type[LLMProvider]) -> None:
    """Register a new LLM provider class in the factory."""
    _PROVIDER_REGISTRY[name.lower().strip()] = provider_cls


def get_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate and return the configured LLMProvider based on settings."""
    provider_name = settings.llm_provider.lower().strip()
    provider_cls = _PROVIDER_REGISTRY.get(provider_name)

    if provider_cls is None:
        supported = ", ".join(f"'{k}'" for k in _PROVIDER_REGISTRY.keys())
        raise ConfigurationError(
            f"Unsupported LLM provider '{settings.llm_provider}'. Supported providers are: {supported}"
        )

    return provider_cls(settings=settings)
```

---

## 11. Testing Strategy

### 11.1 Mocked Unit Tests (Flat Structure in `tests/`)
- `tests/test_llm_types.py`:
  - **Tool Call Prohibition**: Verify that setting `tool_calls` (including `tool_calls=[]`) on `USER`, `SYSTEM`, or `TOOL` messages raises `ValueError`.
  - **Assistant Flexibility**: Verify that `ASSISTANT` with `content=None` and `tool_calls=[...]` is accepted as valid.
  - **Empty Assistant Rejection**: Verify that `ASSISTANT` with empty text and `tool_calls=None` or `tool_calls=[]` raises `ValueError`.
  - **Literal Tool Call Type**: Verify that `ToolCall.type` rejects values other than `"function"`.
  - **Optional Tool Call ID**: Verify `ToolCall.id` defaults to `None` and accepts optional strings.
  - **Tool Message Requirements**: Verify that `TOOL` message requires non-empty `tool_name` and string `content`. Verify `content=""` is accepted, while `content=None` is rejected.
  - **Has Tool Calls Property**: Verify `GenerationResponse.has_tool_calls` logic.
- `tests/test_llm_factory.py`:
  - Verify default instantiation returns `OllamaProvider`.
  - Verify unsupported provider name raises `ConfigurationError`.
  - Verify dynamic registration via `register_provider`.
- `tests/test_ollama_provider.py` (via `httpx.MockTransport`):
  - **Lifecycle**: Verify `close()` and context manager cleanup.
  - **Tool Call ID Handling**: Verify provider IDs are preserved when present, and non-colliding `call_<uuid>` IDs are generated when absent.
  - **Outbound Message Formatting**: Verify assistant tool calls and tool result messages are formatted with `tool_name` and no synthetic IDs.
  - **Options Formatting**: Verify options dictionary contains only explicitly specified parameters.
  - **Show Endpoint Payload**: Verify `/api/show` request payload sends `{"model": settings.model_name}`.
  - **Two-Tier Health Checks**: Mock `/api/tags` and verify `check_health()` returns expected reachability and installation flags. Mock generation check.
  - **Capability Metadata Parsing**: Mock `/api/show` returning `model_info` and `parameters`, verify extraction of architecture length and configured context window, leaving unknown runtime context as `None`.
  - **Error Disambiguation**: Verify 404 with missing model raises `ModelResponseError`, 404 with other text raises `ProviderError`.
  - **Transport Errors**: Verify `ConnectError` $\rightarrow$ `ProviderConnectionError`, `TimeoutException` $\rightarrow$ `ProviderError`.

### 11.2 Integration Testing (`tests/test_ollama_live.py`)
- Configured with `@pytest.mark.integration`.
- **Gating Rule**: Only skips tests if the Ollama service is unreachable (`service_reachable is False`). If the service is online, any model failure must **fail the test, not skip it**.
- Test Cases:
  1. `test_live_check_health`: Verifies service reachability and model presence.
  2. `test_live_check_generation`: Dispatches minimal prompt and verifies active inference.
  3. `test_live_get_capabilities`: Queries `/api/show` with `{"model": ...}` and checks that architecture metadata or parameter size is retrieved without inventing values.
  4. `test_live_structured_tool_calling`:
     - Dispatches a synthetic tool call: `get_weather(city: str)`.
     - Prompts model: `"What is the weather in Tokyo? Use the get_weather tool."`.
     - Evaluates outcome into `ToolSupportStatus`:
       - If `tool_calls` present and matches: records `OBSERVED`.
       - If model responds in text without `tool_calls`: records `NOT_OBSERVED` (without permanently classifying the model as unsupported).
       - If request times out, errors, or fails to connect: records `INCONCLUSIVE`.
     - Never fabricates a successful result.

---

## 12. Implementation Sequence for Milestone 2.2.3

Upon approval, implementation proceeds in four discrete steps:

1. **Step 1: Schemas & Data Structures**
   - Implement `src/yok_ai/llm/types.py`
   - Implement `tests/test_llm_types.py`
2. **Step 2: Base Interface, Lifecycle & Factory**
   - Implement `src/yok_ai/llm/base.py`
   - Implement `src/yok_ai/llm/factory.py`
   - Implement `tests/test_llm_factory.py`
3. **Step 3: Ollama Provider & Mocked Unit Tests**
   - Implement `src/yok_ai/llm/providers/ollama.py`
   - Implement `src/yok_ai/llm/__init__.py`
   - Implement `tests/test_ollama_provider.py`
4. **Step 4: Live Integration & Model Capability Verification**
   - Implement `tests/test_ollama_live.py`
   - Execute verification suite with pytest
