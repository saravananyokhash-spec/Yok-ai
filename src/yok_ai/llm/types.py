"""Standardized Pydantic schemas and data structures for LLM provider operations.

Defines provider-agnostic data models for messages, tool definitions, tool calls,
requests, responses, capabilities, and health diagnostic statuses across YOK AI.

Validation Philosophy:
The models intentionally utilize Pydantic's standard validation with targeted field
validators and boundary constraints, rather than a blanket `strict=True`. This design
preserves seamless deserialization of JSON strings into enums (e.g., 'assistant' -> Role.ASSISTANT)
and provider response payloads, while rejecting incompatible or unparseable values, enforcing numeric boundary constraints such as non-negative token counts, and rejecting whitespace-only identifiers.
"""

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator, model_validator


class Role(str, Enum):
    """Supported roles in a model conversation history."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class FunctionCall(BaseModel):
    """Structured representation of a function invocation."""

    name: str = Field(..., description="Name of the function to invoke", min_length=1)
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parsed JSON arguments conforming to function parameter schema",
    )

    @field_validator("name")
    @classmethod
    def validate_name_not_whitespace(cls, v: str) -> str:
        """Reject empty or whitespace-only function names."""
        if not v.strip():
            raise ValueError("Function name cannot be empty or whitespace only")
        return v


class ToolCall(BaseModel):
    """Represents a structured tool invocation emitted by an LLM."""

    id: Optional[str] = Field(
        default=None,
        description="Unique identifier for the tool call (preserved if provider returns it, generated if absent)",
    )
    type: Literal["function"] = Field(
        default="function",
        description="Type of tool call, strictly restricted to 'function'",
    )
    function: FunctionCall = Field(..., description="Function invocation details")


class Message(BaseModel):
    """Standardized message schema across conversation history."""

    role: Role = Field(..., description="Role of the entity sending the message")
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
        """Enforce role-specific message structure and constraints."""
        # Rule 1: Non-assistant roles must reject tool_calls, even if supplied as []
        if self.role != Role.ASSISTANT:
            if self.tool_calls is not None:
                raise ValueError(
                    f"tool_calls cannot be specified on {self.role.value} messages (must be None)"
                )

        # Rule 2: Non-tool roles must reject tool_call_id and tool_name
        if self.role != Role.TOOL:
            if self.tool_call_id is not None:
                raise ValueError(
                    f"tool_call_id cannot be specified on {self.role.value} messages"
                )
            if self.tool_name is not None:
                raise ValueError(
                    f"tool_name cannot be specified on {self.role.value} messages"
                )

        # Rule 3: SYSTEM and USER messages require non-empty text content
        if self.role in (Role.SYSTEM, Role.USER):
            if self.content is None or not self.content.strip():
                raise ValueError(
                    f"{self.role.value.capitalize()} messages must contain non-empty content"
                )

        # Rule 4: ASSISTANT requires either non-empty content or at least one structured tool call
        if self.role == Role.ASSISTANT:
            has_text = self.content is not None and bool(self.content.strip())
            has_tools = self.tool_calls is not None and len(self.tool_calls) > 0
            if not has_text and not has_tools:
                raise ValueError(
                    "ASSISTANT messages must have either non-empty text content or at least one structured tool call"
                )

        # Rule 5: TOOL messages require string content and a non-empty tool_name
        if self.role == Role.TOOL:
            if self.tool_name is None or not self.tool_name.strip():
                raise ValueError("TOOL messages must specify a non-empty 'tool_name'")
            if self.content is None:
                raise ValueError(
                    "TOOL messages must specify string 'content' (empty string is permitted, None is rejected)"
                )

        return self


class FunctionDefinition(BaseModel):
    """Specification of an invokable function conforming to JSON Schema."""

    name: str = Field(..., description="Unique name of the function", min_length=1)
    description: str = Field(..., description="Detailed description of function behavior")
    parameters: Dict[str, Any] = Field(
        ...,
        description="JSON Schema object defining accepted parameters and types",
    )

    @field_validator("name")
    @classmethod
    def validate_name_not_whitespace(cls, v: str) -> str:
        """Reject empty or whitespace-only function definition names."""
        if not v.strip():
            raise ValueError("Function name cannot be empty or whitespace only")
        return v


class ToolDefinition(BaseModel):
    """Tool wrapper declaring capabilities to the LLM."""

    type: Literal["function"] = Field(
        default="function",
        description="Tool type, strictly restricted to 'function'",
    )
    function: FunctionDefinition = Field(..., description="Function specification")


class FinishReason(str, Enum):
    """Reason why generation terminated."""

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    ERROR = "error"


class TokenUsage(BaseModel):
    """Token consumption counts for a generation request."""

    prompt_tokens: int = Field(default=0, ge=0, description="Tokens evaluated in prompt")
    completion_tokens: int = Field(default=0, ge=0, description="Tokens generated in completion")
    total_tokens: int = Field(default=0, ge=0, description="Total tokens processed")
    prompt_tokens_reported: Optional[int] = Field(
        default=None,
        ge=0,
        description="Exact prompt token count reported by provider, or None if unavailable",
    )
    completion_tokens_reported: Optional[int] = Field(
        default=None,
        ge=0,
        description="Exact completion token count reported by provider, or None if unavailable",
    )
    total_tokens_reported: Optional[int] = Field(
        default=None,
        ge=0,
        description="Exact sum of reported prompt and completion tokens only when both are reported",
    )


class ProviderTimingMetadata(BaseModel):
    """Validated provider timing durations reported by local inference backends (e.g. Ollama)."""

    total_duration_ns: Optional[int] = Field(default=None, ge=0)
    total_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    load_duration_ns: Optional[int] = Field(default=None, ge=0)
    load_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    prompt_eval_duration_ns: Optional[int] = Field(default=None, ge=0)
    prompt_eval_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    eval_duration_ns: Optional[int] = Field(default=None, ge=0)
    eval_duration_seconds: Optional[float] = Field(default=None, ge=0.0)


class GenerationRequest(BaseModel):
    """Standardized input payload for LLMProvider.generate()."""

    messages: List[Message] = Field(..., min_length=1, description="Conversation history")
    tools: Optional[List[ToolDefinition]] = Field(
        default=None,
        description="Optional list of tools available for the model to invoke",
    )
    model: Optional[str] = Field(
        default=None,
        description="Optional per-request model override",
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Sampling temperature",
    )
    max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description="Maximum tokens to generate",
    )
    num_ctx: Optional[int] = Field(
        default=None,
        gt=0,
        description="Context window size in tokens",
    )
    response_format: Optional[Union[str, Dict[str, Any]]] = Field(
        default=None,
        description="Optional structured response format ('json' or JSON Schema dictionary)",
    )
    think: Optional[bool] = Field(
        default=None,
        description="Optional model-specific thinking toggle",
    )
    timeout: Optional[float] = Field(
        default=None,
        gt=0,
        description="Optional per-request timeout in seconds",
    )

    @field_validator("model", mode="after")
    @classmethod
    def validate_model_not_whitespace(cls, v: Optional[str]) -> Optional[str]:
        """Reject empty or whitespace-only per-request model names when specified."""
        if v is not None:
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("Model override cannot be empty or whitespace only")
            return cleaned
        return None

    @field_validator("response_format", mode="after")
    @classmethod
    def validate_response_format(
        cls, v: Optional[Union[str, Dict[str, Any]]]
    ) -> Optional[Union[str, Dict[str, Any]]]:
        """Validate response_format when explicitly specified."""
        if v is None:
            return None
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                raise ValueError("response_format string cannot be empty")
            return cleaned
        if isinstance(v, dict):
            if not v:
                raise ValueError("response_format schema dictionary cannot be empty")
            return v
        raise ValueError("response_format must be a non-empty string or JSON Schema dictionary")


class GenerationResponse(BaseModel):
    """Standardized output returned by LLMProvider.generate()."""

    content: Optional[str] = Field(
        default=None,
        description="Actionable text content returned by the model",
    )
    thinking: Optional[str] = Field(
        default=None,
        description="Separated model reasoning/thinking text, if reported",
    )
    tool_calls: List[ToolCall] = Field(
        default_factory=list,
        description="Structured tool calls emitted by the model",
    )
    finish_reason: FinishReason = Field(
        default=FinishReason.STOP,
        description="Termination reason",
    )
    usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token consumption metrics",
    )
    model: Optional[str] = Field(
        default=None,
        description="Actual model identifier used/reported by provider",
    )
    latency_seconds: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Measured wall-clock request latency in seconds",
    )
    provider_timing: Optional[ProviderTimingMetadata] = Field(
        default=None,
        description="Validated provider-reported timing metrics (overlapping internal durations kept separate)",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Provider metadata observed from response payload",
    )
    tool_call_source: Literal["native", "fallback", "none"] = Field(
        default="none",
        description="Origin of extracted tool calls ('native', 'fallback', or 'none')",
    )
    raw_response: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Raw provider response payload for debugging",
    )

    @property
    def has_tool_calls(self) -> bool:
        """Return True only when structured tool_calls contains at least one item."""
        return len(self.tool_calls) > 0


class ToolSupportStatus(str, Enum):
    """Empirical status of structured tool calling capability."""

    OBSERVED = "observed"
    NOT_OBSERVED = "not_observed"
    INCONCLUSIVE = "inconclusive"
    UNTESTED = "untested"


class ModelCapabilities(BaseModel):
    """Capabilities of the active model, distinguishing discovered from verified traits."""

    model_name: str = Field(..., description="Identifier of the model")
    is_installed: bool = Field(..., description="Whether the model is installed locally")
    architecture_context_length: Optional[int] = Field(
        default=None,
        description="Architectural limit from GGUF model_info, or None if unknown",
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


class HealthStatus(BaseModel):
    """Result of lightweight service reachability and model presence check."""

    service_reachable: bool = Field(..., description="Ollama daemon is reachable over HTTP")
    model_installed: bool = Field(..., description="Target model is present in local library")
    base_url: str = Field(..., description="Endpoint URL checked")
    model_name: str = Field(..., description="Target model checked")
    error_message: Optional[str] = Field(default=None, description="Diagnostic error message if unhealthy")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional server details")

    @property
    def is_healthy(self) -> bool:
        """Provider is considered healthy if service is reachable and model is installed."""
        return self.service_reachable and self.model_installed


class GenerationHealthStatus(BaseModel):
    """Result of active end-to-end inference verification."""

    generation_successful: bool = Field(..., description="Model successfully generated a response")
    response_time_ms: float = Field(default=0.0, ge=0.0, description="Latency of test inference in ms")
    error_message: Optional[str] = Field(default=None, description="Diagnostic error message if generation failed")
