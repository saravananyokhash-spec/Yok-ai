"""Ollama LLM provider implementation for local inference and tool calling."""

import contextlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse
import uuid
import httpx

from yok_ai.config import Settings
from yok_ai.exceptions import (
    ConfigurationError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.thinking import separate_thinking
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    ModelCapabilities,
    ProviderTimingMetadata,
    Role,
    TokenUsage,
    ToolCall,
    ToolSupportStatus,
)
from yok_ai.metrics.aggregation import ns_to_seconds

_KNOWN_THINKING_PREFIXES = ("qwen3", "qwq", "deepseek-r1", "deepseek-reasoner")
_KNOWN_NON_THINKING_PREFIXES = (
    "qwen2.5",
    "qwen2",
    "llama",
    "mistral",
    "mixtral",
    "codellama",
    "phi",
    "gemma",
    "starcoder",
)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.IGNORECASE)
_FENCED_TOOL_CALL_RE = re.compile(r"```tool_call\s*([\s\S]*?)\s*```", re.IGNORECASE)
_SINGLE_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


def supports_thinking_parameter(
    model_name: str,
    capabilities: Optional[List[str]] = None,
) -> bool:
    """Return True if the target model is known to support Ollama's `think` parameter."""
    if capabilities is not None:
        return any(
            isinstance(cap, str) and cap.strip().lower() == "thinking"
            for cap in capabilities
        )

    cleaned = (model_name or "").strip().lower()
    if not cleaned:
        return False

    base = cleaned.split("/")[-1].split(":")[0]
    if any(base == pref or base.startswith(f"{pref}-") for pref in _KNOWN_THINKING_PREFIXES):
        return True
    if any(base == pref or base.startswith(f"{pref}-") or base.startswith(f"{pref}.") for pref in _KNOWN_NON_THINKING_PREFIXES):
        return False
    return False


def extract_fallback_tool_calls(
    text: str,
    allowed_tool_names: Optional[Set[str]] = None,
) -> List[ToolCall]:
    """Conservatively extract recognized textual tool calls referencing registered tools.

    Supported formats (only when `allowed_tool_names` is non-empty):
    1. Explicit ``<tool_call>{...}</tool_call>`` tags (multiple tags supported).
    2. Explicit `` ```tool_call ... ``` `` fenced blocks.
    3. Pure standalone JSON / single `` ```json ... ``` `` payload with no surrounding prose.

    Arbitrary JSON inside Markdown examples or conversational text is never promoted.
    """
    if not text or not text.strip() or not allowed_tool_names:
        return []

    extracted: List[ToolCall] = []
    seen_signatures: Set[str] = set()

    def _try_parse_candidate(data: Any) -> None:
        if isinstance(data, list):
            for item in data:
                _try_parse_candidate(item)
            return
        if not isinstance(data, dict):
            return

        fn_block = data.get("function") if isinstance(data.get("function"), dict) else None
        raw_name = data.get("name")
        if raw_name is None and fn_block is not None:
            raw_name = fn_block.get("name")

        if not isinstance(raw_name, str) or not raw_name.strip():
            return
        fn_name = raw_name.strip()
        if fn_name not in allowed_tool_names:
            return

        if "arguments" in data:
            raw_args = data.get("arguments")
        elif fn_block is not None and "arguments" in fn_block:
            raw_args = fn_block.get("arguments")
        elif "parameters" in data:
            raw_args = data.get("parameters")
        else:
            return

        if raw_args is None:
            args_dict: Dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str):
            try:
                decoded = json.loads(raw_args, strict=False)
            except (json.JSONDecodeError, ValueError):
                return
            if not isinstance(decoded, dict):
                return
            args_dict = decoded
        else:
            return

        sig = f"{fn_name}:{json.dumps(args_dict, sort_keys=True, default=str)}"
        if sig in seen_signatures:
            return
        seen_signatures.add(sig)

        extracted.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                type="function",
                function=FunctionCall(name=fn_name, arguments=args_dict),
            )
        )

    def _decode_json_candidate(raw_json: str) -> None:
        cleaned = re.sub(r"\\'", "'", raw_json.strip())
        if not cleaned:
            return
        with contextlib.suppress(json.JSONDecodeError, ValueError):
            _try_parse_candidate(json.loads(cleaned, strict=False))

    # 1. Explicit <tool_call>...</tool_call> tags
    for block in _TOOL_CALL_TAG_RE.findall(text):
        _decode_json_candidate(block)
    if extracted:
        return extracted

    # 2. Explicit ```tool_call ... ``` blocks
    for block in _FENCED_TOOL_CALL_RE.findall(text):
        _decode_json_candidate(block)
    if extracted:
        return extracted

    # 3. Standalone JSON or single ```json ... ``` payload with zero surrounding prose
    stripped = text.strip()
    single_fence = _SINGLE_JSON_FENCE_RE.match(stripped)
    if single_fence:
        _decode_json_candidate(single_fence.group(1))
        return extracted

    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        _decode_json_candidate(stripped)

    return extracted


class OllamaProvider(LLMProvider):
    """LLM provider connecting to the local Ollama REST API.

    Manages a reusable synchronous httpx.Client with explicit and lazy lifecycle
    support, diagnostic timeouts, and structured tool calling.
    """

    def __init__(self, settings: Settings) -> None:
        """Initialize the Ollama provider and validate its base URL.

        Note: Construction performs no network I/O. Connections are established
        only when the client is initialized or first used.

        Args:
            settings: Application configuration settings.

        Raises:
            ConfigurationError: If the configured Ollama base URL is invalid.
        """
        super().__init__(settings)
        self.base_url = self._validate_and_normalize_url(settings.ollama_base_url)
        self._client: Optional[httpx.Client] = None
        self._model_capabilities_cache: Dict[str, List[str]] = {}

    @staticmethod
    def _validate_and_normalize_url(raw_url: str) -> str:
        """Validate that the URL uses http/https with a valid hostname and port, and strip trailing slashes."""
        if not isinstance(raw_url, str) or not raw_url.strip():
            raise ConfigurationError("Ollama base URL must be a non-empty string.")

        try:
            parsed = urlparse(raw_url.strip())
            hostname = parsed.hostname
            port = parsed.port
        except ValueError as err:
            raise ConfigurationError(
                f"Invalid Ollama base URL '{raw_url}': {err}."
            ) from err

        if parsed.scheme.lower() not in ("http", "https") or not hostname:
            raise ConfigurationError(
                f"Invalid Ollama base URL '{raw_url}': must use 'http' or 'https' and include a valid host."
            )

        if any(c.isspace() for c in raw_url.strip()) or any(c.isspace() for c in hostname):
            raise ConfigurationError(
                f"Invalid Ollama base URL '{raw_url}': URL and hostname cannot contain whitespace."
            )

        if port is not None and not (1 <= port <= 65535):
            raise ConfigurationError(
                f"Invalid Ollama base URL '{raw_url}': port {port} is outside valid range (1-65535)."
            )

        return raw_url.strip().rstrip("/")

    def initialize(self) -> None:
        """Initialize the reusable synchronous HTTP client."""
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.settings.request_timeout,
            )

    def close(self) -> None:
        """Close the underlying HTTP client and release resources.

        Safe to invoke multiple times.
        """
        if self._client is not None:
            self._client.close()
            self._client = None

    def _ensure_client(self) -> httpx.Client:
        """Ensure the HTTP client is initialized and return it.

        Supports lazy auto-initialization if methods are called before explicit initialize().
        """
        if self._client is None:
            self.initialize()
        assert self._client is not None
        return self._client

    # -------------------------------------------------------------------------
    # Stubs for Stage B and Stage C
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # Stage B: Health Checks, Diagnostics, and Capabilities
    # -------------------------------------------------------------------------

    @staticmethod
    def _model_matches(candidate_name: str, target_model: str) -> bool:
        """Determine whether a candidate model name matches target model name.

        Rules:
        - If target_model explicitly includes a tag (e.g. 'qwen2.5-coder:3b'),
          require exact match.
        - If target_model has no tag (e.g. 'qwen2.5-coder'), allow exact match
          or the ':latest' tagged variant.
        - Never match a different explicit tag (e.g. '7b' vs '3b').
        """
        candidate = candidate_name.strip()
        target = target_model.strip()
        if ":" in target:
            return candidate == target
        return candidate == target or candidate == f"{target}:latest"

    @staticmethod
    def _parse_architecture_context_length(data: Dict[str, Any]) -> Optional[int]:
        """Extract architectural context length limit from /api/show model_info."""
        model_info = data.get("model_info")
        if not isinstance(model_info, dict):
            return None

        # 1. Lookup via general.architecture
        arch = model_info.get("general.architecture")
        if isinstance(arch, str) and arch.strip():
            val = model_info.get(f"{arch.strip()}.context_length")
            if isinstance(val, int) and val > 0:
                return val
            if isinstance(val, str) and val.isdigit() and int(val) > 0:
                return int(val)

        # 2. Fallback scan for keys ending with .context_length or exactly context_length
        for k, v in model_info.items():
            if isinstance(k, str) and (k.endswith(".context_length") or k == "context_length"):
                if isinstance(v, int) and v > 0:
                    return v
                if isinstance(v, str) and v.isdigit() and int(v) > 0:
                    return int(v)

        return None

    @staticmethod
    def _parse_configured_context_window(data: Dict[str, Any]) -> Optional[int]:
        """Extract configured context window (num_ctx) from parameters string or dict."""
        params = data.get("parameters")
        if isinstance(params, str):
            match = re.search(r"^\s*num_ctx\s+(\d+)", params, re.MULTILINE | re.IGNORECASE)
            if match:
                try:
                    val = int(match.group(1))
                    return val if val > 0 else None
                except ValueError:
                    return None
        elif isinstance(params, dict):
            val = params.get("num_ctx")
            if isinstance(val, int) and val > 0:
                return val
            if isinstance(val, str) and val.isdigit() and int(val) > 0:
                return int(val)
        return None

    @staticmethod
    def _parse_advertised_tools(data: Dict[str, Any]) -> Optional[bool]:
        """Determine whether Ollama explicitly advertises tool capability for this model."""
        capabilities = data.get("capabilities")
        if isinstance(capabilities, list):
            return any(isinstance(c, str) and c.strip().lower() == "tools" for c in capabilities)
        return None

    def _resolve_model(self, model_name: Optional[str] = None) -> str:
        """Resolve an explicit model override or fall back to configured default model."""
        if model_name is not None and model_name.strip():
            return model_name.strip()
        return self.settings.model_name

    def _model_supports_thinking(self, model_name: str) -> bool:
        """Check whether Ollama `think` parameter is supported by the target model."""
        cached = self._model_capabilities_cache.get(model_name)
        return supports_thinking_parameter(model_name, capabilities=cached)

    def check_health(self, model_name: Optional[str] = None) -> HealthStatus:
        """Perform a lightweight service-reachability and model-installation check.

        Queries GET /api/tags with a 5.0s timeout to verify the daemon is reachable
        and the target model (or configured default) exists in the local library.
        """
        target_model = self._resolve_model(model_name)
        client = self._ensure_client()
        try:
            response = client.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as err:
            return HealthStatus(
                service_reachable=False,
                model_installed=False,
                base_url=self.base_url,
                model_name=target_model,
                error_message=f"Could not connect to Ollama at '{self.base_url}': {err}",
                details={"error_type": "ConnectError"},
            )
        except httpx.TimeoutException as err:
            return HealthStatus(
                service_reachable=False,
                model_installed=False,
                base_url=self.base_url,
                model_name=target_model,
                error_message=f"Health check timed out after 5.0s contacting '{self.base_url}': {err}",
                details={"error_type": "TimeoutException"},
            )
        except httpx.HTTPStatusError as err:
            return HealthStatus(
                service_reachable=True,
                model_installed=False,
                base_url=self.base_url,
                model_name=target_model,
                error_message=f"Ollama returned HTTP error {err.response.status_code}: {err.response.text.strip()}",
                details={"status_code": err.response.status_code},
            )
        except (json.JSONDecodeError, ValueError) as err:
            return HealthStatus(
                service_reachable=True,
                model_installed=False,
                base_url=self.base_url,
                model_name=target_model,
                error_message=f"Ollama returned malformed non-JSON payload or invalid response: {err}",
                details={"error_type": "MalformedResponse"},
            )

        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return HealthStatus(
                service_reachable=True,
                model_installed=False,
                base_url=self.base_url,
                model_name=target_model,
                error_message="Ollama returned invalid /api/tags response structure: missing 'models' list.",
                details={"error_type": "InvalidResponseStructure"},
            )

        installed_models: List[str] = []
        for item in data["models"]:
            if isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str) and name.strip():
                    installed_models.append(name.strip())

        is_installed = any(
            self._model_matches(candidate, target_model)
            for candidate in installed_models
        )

        if not is_installed:
            return HealthStatus(
                service_reachable=True,
                model_installed=False,
                base_url=self.base_url,
                model_name=target_model,
                error_message=(
                    f"Configured model '{target_model}' is not installed on Ollama server. "
                    f"Installed models: {installed_models}"
                ),
                details={"installed_models": installed_models},
            )

        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url=self.base_url,
            model_name=target_model,
            error_message=None,
            details={"installed_models": installed_models},
        )

    def check_generation(
        self, model_name: Optional[str] = None
    ) -> GenerationHealthStatus:
        """Perform an active inference diagnostic check.

        Dispatches a minimal prompt ('Reply with exactly: PONG') to POST /api/chat
        with stream=False and a 15.0s timeout to verify model loading and execution.
        """
        target_model = self._resolve_model(model_name)
        client = self._ensure_client()
        payload = {
            "model": target_model,
            "messages": [
                {
                    "role": "user",
                    "content": "Reply with exactly: PONG",
                }
            ],
            "stream": False,
        }
        start_time = time.perf_counter()
        try:
            response = client.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=15.0,
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as err:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message=f"Connection failed during generation check: {err}",
            )
        except httpx.TimeoutException as err:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message=f"Generation check timed out after 15.0s: {err}",
            )
        except httpx.HTTPStatusError as err:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            status_code = err.response.status_code
            error_text = err.response.text.strip()
            if status_code == 404 and "model" in error_text.lower() and "not found" in error_text.lower():
                msg = f"Model '{target_model}' not found on Ollama server (HTTP 404)."
            else:
                msg = f"Ollama returned HTTP error {status_code}: {error_text}"
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message=msg,
            )
        except (json.JSONDecodeError, ValueError) as err:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message=f"Malformed response in generation check: {err}",
            )

        if not isinstance(data, dict):
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message=f"Generation check returned invalid payload type: {type(data).__name__}",
            )

        message = data.get("message")
        if not isinstance(message, dict):
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message="Generation check response missing 'message' object.",
            )

        role = message.get("role")
        content = message.get("content")
        if role != "assistant" or not isinstance(content, str) or not content.strip():
            return GenerationHealthStatus(
                generation_successful=False,
                response_time_ms=elapsed_ms,
                error_message="Generation check response missing valid assistant message content.",
            )

        return GenerationHealthStatus(
            generation_successful=True,
            response_time_ms=elapsed_ms,
            error_message=None,
        )

    def get_capabilities(
        self, model_name: Optional[str] = None
    ) -> ModelCapabilities:
        """Query and return model metadata and functional support.

        Inspects the /api/show endpoint to discover architectural context limits,
        configured parameters, and advertised capabilities.

        Returns:
            ModelCapabilities: Discovered metadata and functional support traits.

        Raises:
            ProviderConnectionError: If network connection to Ollama fails.
            ProviderError: If request times out or returns an HTTP error.
            ModelResponseError: If the model is not found, or response is malformed.
        """
        target_model = self._resolve_model(model_name)
        client = self._ensure_client()
        try:
            response = client.post(
                f"{self.base_url}/api/show",
                json={"model": target_model},
                timeout=self.settings.request_timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as err:
            raise ProviderConnectionError(
                f"Could not connect to Ollama at '{self.base_url}': {err}",
                cause=err,
            ) from err
        except httpx.TimeoutException as err:
            raise ProviderError(
                f"Request to Ollama at '{self.base_url}' timed out after {self.settings.request_timeout}s: {err}",
                cause=err,
            ) from err
        except httpx.HTTPStatusError as err:
            status_code = err.response.status_code
            error_text = err.response.text.strip()
            if status_code == 404:
                if "model" in error_text.lower() and "not found" in error_text.lower():
                    raise ModelResponseError(
                        f"Configured model '{target_model}' not found on Ollama server. "
                        f"Action: Run 'ollama pull {target_model}'.",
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

        if not isinstance(data, dict):
            raise ModelResponseError(
                f"Ollama returned unexpected payload type from /api/show: {type(data).__name__}"
            )

        raw_caps = data.get("capabilities")
        if isinstance(raw_caps, list):
            self._model_capabilities_cache[target_model] = [
                c.strip() for c in raw_caps if isinstance(c, str) and c.strip()
            ]

        arch_ctx = self._parse_architecture_context_length(data)
        conf_ctx = self._parse_configured_context_window(data)
        adv_tools = self._parse_advertised_tools(data)

        details = data.get("details")
        param_size = None
        quant_level = None
        if isinstance(details, dict):
            ps = details.get("parameter_size")
            if isinstance(ps, str) and ps.strip():
                param_size = ps.strip()
            ql = details.get("quantization_level")
            if isinstance(ql, str) and ql.strip():
                quant_level = ql.strip()

        return ModelCapabilities(
            model_name=target_model,
            is_installed=True,
            architecture_context_length=arch_ctx,
            configured_context_window=conf_ctx,
            effective_runtime_context_window=None,
            advertised_tools=adv_tools,
            structured_tool_status=ToolSupportStatus.UNTESTED,
            parameter_size=param_size,
            quantization_level=quant_level,
        )

    # -------------------------------------------------------------------------
    # Stage C: Generation, Serialization, and Structured Tool Call Parsing
    # -------------------------------------------------------------------------

    def _serialize_request(self, request: GenerationRequest) -> Dict[str, Any]:
        """Serialize a GenerationRequest to the Ollama /api/chat payload format.

        Args:
            request: Standardized request containing conversation history and optional tools/options.

        Returns:
            Dictionary matching the Ollama /api/chat JSON specification.
        """
        messages_payload: List[Dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == Role.SYSTEM:
                messages_payload.append({
                    "role": "system",
                    "content": msg.content or "",
                })
            elif msg.role == Role.USER:
                messages_payload.append({
                    "role": "user",
                    "content": msg.content or "",
                })
            elif msg.role == Role.ASSISTANT:
                assistant_dict: Dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content if msg.content is not None else "",
                }
                if msg.tool_calls:
                    assistant_dict["tool_calls"] = [
                        {
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                        }
                        for tc in msg.tool_calls
                    ]
                messages_payload.append(assistant_dict)
            elif msg.role == Role.TOOL:
                messages_payload.append({
                    "role": "tool",
                    "content": msg.content if msg.content is not None else "",
                    "tool_name": msg.tool_name,
                })

        target_model = self._resolve_model(request.model)
        payload: Dict[str, Any] = {
            "model": target_model,
            "messages": messages_payload,
            "stream": False,
        }

        if request.tools:
            payload["tools"] = [
                {
                    "type": td.type,
                    "function": {
                        "name": td.function.name,
                        "description": td.function.description,
                        "parameters": td.function.parameters,
                    },
                }
                for td in request.tools
            ]

        if request.response_format is not None:
            payload["format"] = request.response_format

        if request.think is not None and self._model_supports_thinking(target_model):
            payload["think"] = request.think

        options: Dict[str, Any] = {}
        if request.num_ctx is not None:
            options["num_ctx"] = request.num_ctx
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if options:
            payload["options"] = options

        return payload

    def _parse_generation_response(
        self,
        data: Dict[str, Any],
        *,
        allowed_tool_names: Optional[Set[str]] = None,
        requested_model: Optional[str] = None,
    ) -> GenerationResponse:
        """Parse raw Ollama /api/chat response into a standardized GenerationResponse.

        Args:
            data: Raw dictionary payload returned by the Ollama REST API.
            allowed_tool_names: Registered tool names from the outbound request. When
                supplied and native tool_calls are empty, enables conservative fallback
                parsing for recognized tool-call formats matching registered tools.
            requested_model: Model identifier requested by the caller.

        Returns:
            Standardized GenerationResponse schema.

        Raises:
            ModelResponseError: If the response structure or tool call format is invalid.
        """
        if not isinstance(data, dict):
            raise ModelResponseError(
                f"Ollama response must be a JSON object, got {type(data).__name__}"
            )

        msg = data.get("message")
        if not isinstance(msg, dict):
            raise ModelResponseError("Ollama response missing required 'message' object")

        if msg.get("role") != "assistant":
            raise ModelResponseError(
                f"Expected message role 'assistant', got {msg.get('role')!r}"
            )

        content = msg.get("content")
        if content is not None and not isinstance(content, str):
            raise ModelResponseError(
                f"Message content must be string or None, got {type(content).__name__}"
            )

        raw_thinking = msg.get("thinking")
        actionable_content, extracted_thinking = separate_thinking(
            content, raw_thinking=raw_thinking
        )

        raw_tool_calls = msg.get("tool_calls")
        if raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
            raise ModelResponseError(
                f"Message tool_calls must be a list if present, got {type(raw_tool_calls).__name__}"
            )

        parsed_tool_calls: List[ToolCall] = []
        tool_call_source: str = "none"

        if raw_tool_calls:
            for idx, entry in enumerate(raw_tool_calls):
                if not isinstance(entry, dict):
                    raise ModelResponseError(
                        f"Tool call at index {idx} must be a dictionary, got {type(entry).__name__}"
                    )

                fn = entry.get("function")
                if not isinstance(fn, dict):
                    raise ModelResponseError(
                        f"Tool call at index {idx} missing required 'function' dictionary"
                    )

                fn_name = fn.get("name")
                if not isinstance(fn_name, str) or not fn_name.strip():
                    raise ModelResponseError(
                        f"Tool call at index {idx} has invalid or empty function name: {fn_name!r}"
                    )

                raw_args = fn.get("arguments")
                if raw_args is None:
                    args_dict: Dict[str, Any] = {}
                elif isinstance(raw_args, dict):
                    args_dict = raw_args
                elif isinstance(raw_args, str):
                    try:
                        decoded_args = json.loads(raw_args)
                    except (json.JSONDecodeError, ValueError) as err:
                        raise ModelResponseError(
                            f"Model generated invalid JSON in tool arguments for '{fn_name}': {raw_args}",
                            cause=err,
                        ) from err
                    if not isinstance(decoded_args, dict):
                        raise ModelResponseError(
                            f"Model tool arguments JSON for '{fn_name}' must decode to a dictionary, got {type(decoded_args).__name__}"
                        )
                    args_dict = decoded_args
                else:
                    raise ModelResponseError(
                        f"Invalid arguments type for tool call '{fn_name}': {type(raw_args).__name__}"
                    )

                raw_id = entry.get("id")
                if isinstance(raw_id, str) and raw_id.strip():
                    tool_id = raw_id.strip()
                else:
                    tool_id = f"call_{uuid.uuid4().hex[:12]}"

                parsed_tool_calls.append(
                    ToolCall(
                        id=tool_id,
                        type="function",
                        function=FunctionCall(name=fn_name.strip(), arguments=args_dict),
                    )
                )
            tool_call_source = "native"
        elif allowed_tool_names and actionable_content:
            fallback_calls = extract_fallback_tool_calls(
                actionable_content, allowed_tool_names=allowed_tool_names
            )
            if fallback_calls:
                parsed_tool_calls = fallback_calls
                tool_call_source = "fallback"

        # Finish reason mapping
        if parsed_tool_calls:
            finish_reason = FinishReason.TOOL_CALLS
        else:
            done_reason = data.get("done_reason")
            if done_reason == "length":
                finish_reason = FinishReason.LENGTH
            elif done_reason == "stop" or data.get("done") is True:
                finish_reason = FinishReason.STOP
            else:
                finish_reason = FinishReason.STOP

        # Token usage mapping (never fabricate missing reported counts)
        prompt_eval = data.get("prompt_eval_count")
        if prompt_eval is not None:
            if isinstance(prompt_eval, bool) or not isinstance(prompt_eval, int) or prompt_eval < 0:
                raise ModelResponseError(
                    f"Invalid prompt_eval_count value: {prompt_eval!r} (must be non-negative integer)"
                )
            prompt_tokens = prompt_eval
            prompt_reported: Optional[int] = prompt_eval
        else:
            prompt_tokens = 0
            prompt_reported = None

        eval_count = data.get("eval_count")
        if eval_count is not None:
            if isinstance(eval_count, bool) or not isinstance(eval_count, int) or eval_count < 0:
                raise ModelResponseError(
                    f"Invalid eval_count value: {eval_count!r} (must be non-negative integer)"
                )
            completion_tokens = eval_count
            completion_reported: Optional[int] = eval_count
        else:
            completion_tokens = 0
            completion_reported = None

        total_tokens = prompt_tokens + completion_tokens
        total_reported: Optional[int] = (
            prompt_reported + completion_reported
            if (prompt_reported is not None and completion_reported is not None)
            else None
        )
        usage = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_tokens_reported=prompt_reported,
            completion_tokens_reported=completion_reported,
            total_tokens_reported=total_reported,
        )

        # Validate non-negative Ollama nanosecond timing metadata
        ns_fields: Dict[str, Optional[int]] = {}
        for dur_key in (
            "total_duration",
            "load_duration",
            "prompt_eval_duration",
            "eval_duration",
        ):
            raw_dur = data.get(dur_key)
            if raw_dur is not None:
                if isinstance(raw_dur, bool) or not isinstance(raw_dur, int) or raw_dur < 0:
                    raise ModelResponseError(
                        f"Invalid {dur_key} value: {raw_dur!r} (must be non-negative integer nanoseconds)"
                    )
                ns_fields[dur_key] = raw_dur
            else:
                ns_fields[dur_key] = None

        provider_timing: Optional[ProviderTimingMetadata] = None
        if any(v is not None for v in ns_fields.values()):
            provider_timing = ProviderTimingMetadata(
                total_duration_ns=ns_fields["total_duration"],
                total_duration_seconds=ns_to_seconds(ns_fields["total_duration"]),
                load_duration_ns=ns_fields["load_duration"],
                load_duration_seconds=ns_to_seconds(ns_fields["load_duration"]),
                prompt_eval_duration_ns=ns_fields["prompt_eval_duration"],
                prompt_eval_duration_seconds=ns_to_seconds(ns_fields["prompt_eval_duration"]),
                eval_duration_ns=ns_fields["eval_duration"],
                eval_duration_seconds=ns_to_seconds(ns_fields["eval_duration"]),
            )

        # Preserve reported provider metadata strictly as returned
        metadata: Dict[str, Any] = {}
        for meta_key in (
            "model",
            "created_at",
            "done",
            "done_reason",
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "prompt_eval_duration",
            "eval_count",
            "eval_duration",
        ):
            if meta_key in data and data[meta_key] is not None:
                metadata[meta_key] = data[meta_key]

        raw_model = data.get("model")
        if isinstance(raw_model, str) and raw_model.strip():
            resolved_resp_model: Optional[str] = raw_model.strip()
        elif requested_model is not None and requested_model.strip():
            resolved_resp_model = requested_model.strip()
        else:
            resolved_resp_model = self.settings.model_name

        return GenerationResponse(
            content=actionable_content,
            thinking=extracted_thinking,
            tool_calls=parsed_tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            model=resolved_resp_model,
            provider_timing=provider_timing,
            metadata=metadata,
            tool_call_source=tool_call_source,  # type: ignore[arg-type]
            raw_response=data,
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute a completion request against Ollama.

        Args:
            request: Standardized request containing conversation history and optional tools/options.

        Returns:
            Standardized GenerationResponse with text content, structured tool calls,
            usage metrics, actual model identifier, and measured latency.

        Raises:
            ProviderConnectionError: If network connection to Ollama fails.
            ProviderError: If request times out or Ollama returns an unhandled HTTP error.
            ModelResponseError: If configured model is not found, or response/tool calls are malformed.
        """
        client = self._ensure_client()
        payload = self._serialize_request(request)
        target_model = payload["model"]
        request_timeout = (
            request.timeout if request.timeout is not None else self.settings.request_timeout
        )
        allowed_tool_names: Optional[Set[str]] = (
            {td.function.name for td in request.tools} if request.tools else None
        )

        start_time = time.perf_counter()
        try:
            response = client.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=request_timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.ConnectError as err:
            raise ProviderConnectionError(
                f"Could not connect to Ollama at '{self.base_url}'. Ensure Ollama daemon is running.",
                cause=err,
            ) from err
        except httpx.TimeoutException as err:
            raise ProviderError(
                f"Request to Ollama at '{self.base_url}' timed out after {request_timeout}s.",
                cause=err,
            ) from err
        except httpx.HTTPStatusError as err:
            status_code = err.response.status_code
            error_text = err.response.text.strip()
            if status_code == 404:
                if "model" in error_text.lower() and "not found" in error_text.lower():
                    raise ModelResponseError(
                        f"Configured model '{target_model}' not found on Ollama server. "
                        f"Action: Run 'ollama pull {target_model}'.",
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
                f"Ollama returned malformed non-JSON payload: {err}",
                cause=err,
            ) from err

        elapsed = round(max(0.0, time.perf_counter() - start_time), 6)
        parsed = self._parse_generation_response(
            data,
            allowed_tool_names=allowed_tool_names,
            requested_model=target_model,
        )
        parsed.latency_seconds = elapsed
        return parsed



