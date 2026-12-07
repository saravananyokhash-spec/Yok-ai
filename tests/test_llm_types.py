"""Comprehensive unit tests for LLM provider types and validation rules."""

import pytest
from pydantic import ValidationError

from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    FunctionDefinition,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    ModelCapabilities,
    Role,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolSupportStatus,
)


# -----------------------------------------------------------------------------
# 1. Message Validation Tests across Roles
# -----------------------------------------------------------------------------

def test_valid_system_message():
    """Verify system message with non-empty text content."""
    msg = Message(role=Role.SYSTEM, content="You are a helpful coding assistant.")
    assert msg.role == Role.SYSTEM
    assert msg.content == "You are a helpful coding assistant."
    assert msg.tool_calls is None
    assert msg.tool_call_id is None
    assert msg.tool_name is None


def test_invalid_system_message_empty_content():
    """Verify system message rejects empty or whitespace-only content."""
    with pytest.raises(ValidationError, match="System messages must contain non-empty content"):
        Message(role=Role.SYSTEM, content="")

    with pytest.raises(ValidationError, match="System messages must contain non-empty content"):
        Message(role=Role.SYSTEM, content="   ")

    with pytest.raises(ValidationError, match="System messages must contain non-empty content"):
        Message(role=Role.SYSTEM, content=None)


def test_valid_user_message():
    """Verify user message with non-empty text content."""
    msg = Message(role=Role.USER, content="Please fix the bug in main.py")
    assert msg.role == Role.USER
    assert msg.content == "Please fix the bug in main.py"


def test_invalid_user_message_empty_content():
    """Verify user message rejects empty or whitespace-only content."""
    with pytest.raises(ValidationError, match="User messages must contain non-empty content"):
        Message(role=Role.USER, content="")

    with pytest.raises(ValidationError, match="User messages must contain non-empty content"):
        Message(role=Role.USER, content="   ")

    with pytest.raises(ValidationError, match="User messages must contain non-empty content"):
        Message(role=Role.USER, content=None)


def test_valid_assistant_text_only():
    """Verify assistant message with non-empty text and no tool calls."""
    msg = Message(role=Role.ASSISTANT, content="I will read the file now.")
    assert msg.role == Role.ASSISTANT
    assert msg.content == "I will read the file now."
    assert msg.tool_calls is None


def test_valid_assistant_tool_calls_with_no_text():
    """Verify assistant message with structured tool calls and content=None or content=''."""
    tool_call = ToolCall(function=FunctionCall(name="read_file", arguments={"path": "main.py"}))

    # Test with content=None
    msg1 = Message(role=Role.ASSISTANT, content=None, tool_calls=[tool_call])
    assert msg1.content is None
    assert len(msg1.tool_calls) == 1
    assert msg1.tool_calls[0].function.name == "read_file"

    # Test with content=""
    msg2 = Message(role=Role.ASSISTANT, content="", tool_calls=[tool_call])
    assert msg2.content == ""
    assert len(msg2.tool_calls) == 1


def test_valid_assistant_both_text_and_tool_calls():
    """Verify assistant message with both explanatory text and structured tool calls."""
    tool_call = ToolCall(function=FunctionCall(name="list_dir", arguments={"path": "."}))
    msg = Message(
        role=Role.ASSISTANT,
        content="Let me check the files first.",
        tool_calls=[tool_call],
    )
    assert msg.content == "Let me check the files first."
    assert len(msg.tool_calls) == 1


def test_invalid_assistant_empty_content_and_no_tools():
    """Verify assistant message rejects empty content when no tool calls are present."""
    with pytest.raises(ValidationError, match="ASSISTANT messages must have either non-empty text content"):
        Message(role=Role.ASSISTANT, content=None, tool_calls=None)

    with pytest.raises(ValidationError, match="ASSISTANT messages must have either non-empty text content"):
        Message(role=Role.ASSISTANT, content="", tool_calls=None)

    with pytest.raises(ValidationError, match="ASSISTANT messages must have either non-empty text content"):
        Message(role=Role.ASSISTANT, content="   ", tool_calls=None)

    # Empty list of tool calls with empty text
    with pytest.raises(ValidationError, match="ASSISTANT messages must have either non-empty text content"):
        Message(role=Role.ASSISTANT, content="", tool_calls=[])


# -----------------------------------------------------------------------------
# 2. Tool Calls Rejection on Non-Assistant Roles
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("role", [Role.SYSTEM, Role.USER, Role.TOOL])
def test_reject_tool_calls_on_non_assistant_roles(role):
    """Verify non-assistant roles reject tool_calls, including explicitly supplied empty list []."""
    tc = ToolCall(function=FunctionCall(name="test_tool", arguments={}))

    # Test with populated list
    with pytest.raises(ValidationError, match="tool_calls cannot be specified"):
        if role == Role.TOOL:
            Message(role=role, content="result", tool_name="tool_a", tool_calls=[tc])
        else:
            Message(role=role, content="hello", tool_calls=[tc])

    # Test with explicitly supplied empty list []
    with pytest.raises(ValidationError, match="tool_calls cannot be specified"):
        if role == Role.TOOL:
            Message(role=role, content="result", tool_name="tool_a", tool_calls=[])
        else:
            Message(role=role, content="hello", tool_calls=[])


# -----------------------------------------------------------------------------
# 3. TOOL Role Validation Rules
# -----------------------------------------------------------------------------

def test_valid_tool_message():
    """Verify valid tool message with string content, tool_name, and optional tool_call_id."""
    msg = Message(
        role=Role.TOOL,
        content="file contents: line 1\nline 2",
        tool_name="read_file",
        tool_call_id="call_abc123",
    )
    assert msg.role == Role.TOOL
    assert msg.content == "file contents: line 1\nline 2"
    assert msg.tool_name == "read_file"
    assert msg.tool_call_id == "call_abc123"


def test_tool_message_empty_string_content_is_valid():
    """Verify tool message permits empty string content (e.g., successful touch/silent command)."""
    msg = Message(
        role=Role.TOOL,
        content="",
        tool_name="touch_file",
    )
    assert msg.content == ""
    assert msg.tool_name == "touch_file"


def test_tool_message_none_content_rejected():
    """Verify tool message rejects None content."""
    with pytest.raises(ValidationError, match="TOOL messages must specify string 'content'"):
        Message(role=Role.TOOL, content=None, tool_name="read_file")


def test_tool_message_missing_or_empty_name_rejected():
    """Verify tool message rejects missing or empty tool_name."""
    with pytest.raises(ValidationError, match="TOOL messages must specify a non-empty 'tool_name'"):
        Message(role=Role.TOOL, content="output", tool_name=None)

    with pytest.raises(ValidationError, match="TOOL messages must specify a non-empty 'tool_name'"):
        Message(role=Role.TOOL, content="output", tool_name="")

    with pytest.raises(ValidationError, match="TOOL messages must specify a non-empty 'tool_name'"):
        Message(role=Role.TOOL, content="output", tool_name="   ")


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.USER, Role.ASSISTANT])
def test_non_tool_roles_reject_tool_metadata(role):
    """Verify system, user, and assistant roles reject tool_call_id and tool_name."""
    content = "test message"

    with pytest.raises(ValidationError, match="tool_call_id cannot be specified"):
        Message(role=role, content=content, tool_call_id="call_123")

    with pytest.raises(ValidationError, match="tool_name cannot be specified"):
        Message(role=role, content=content, tool_name="read_file")


# -----------------------------------------------------------------------------
# 4. ToolCall & FunctionCall Schema Tests
# -----------------------------------------------------------------------------

def test_tool_call_defaults_and_ids():
    """Verify ToolCall default ID is None, type is 'function', and accepts explicit string IDs."""
    # Default ID is None
    tc_default = ToolCall(function=FunctionCall(name="calc", arguments={"a": 1}))
    assert tc_default.id is None
    assert tc_default.type == "function"
    assert tc_default.function.name == "calc"
    assert tc_default.function.arguments == {"a": 1}

    # Explicit string ID
    tc_with_id = ToolCall(
        id="call_9988",
        function=FunctionCall(name="calc", arguments={"b": 2}),
    )
    assert tc_with_id.id == "call_9988"


def test_tool_call_type_literal_enforcement():
    """Verify ToolCall rejects any type other than 'function'."""
    with pytest.raises(ValidationError):
        ToolCall(
            type="bash",  # Invalid type
            function=FunctionCall(name="calc", arguments={}),
        )


def test_function_call_empty_and_whitespace_name_rejected():
    """Verify FunctionCall rejects empty and whitespace-only function names."""
    with pytest.raises(ValidationError):
        FunctionCall(name="")

    with pytest.raises(ValidationError, match="Function name cannot be empty or whitespace only"):
        FunctionCall(name="   ")

    with pytest.raises(ValidationError, match="Function name cannot be empty or whitespace only"):
        FunctionCall(name="\t\n")


def test_function_call_empty_arguments_default():
    """Verify FunctionCall defaults arguments to an empty dict."""
    fc = FunctionCall(name="ping")
    assert fc.name == "ping"
    assert fc.arguments == {}


def test_function_definition_and_tool_definition():
    """Verify FunctionDefinition and ToolDefinition construction and validation."""
    fn_def = FunctionDefinition(
        name="read_file",
        description="Reads content from disk",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )
    tool_def = ToolDefinition(function=fn_def)
    assert tool_def.type == "function"
    assert tool_def.function.name == "read_file"

    # Reject invalid tool definition type
    with pytest.raises(ValidationError):
        ToolDefinition(type="unsupported", function=fn_def)


def test_function_definition_whitespace_name_rejected():
    """Verify FunctionDefinition rejects empty or whitespace-only names."""
    params = {"type": "object"}
    with pytest.raises(ValidationError):
        FunctionDefinition(name="", description="desc", parameters=params)

    with pytest.raises(ValidationError, match="Function name cannot be empty or whitespace only"):
        FunctionDefinition(name="   ", description="desc", parameters=params)


# -----------------------------------------------------------------------------
# 5. TokenUsage and Generation Bounds
# -----------------------------------------------------------------------------

def test_token_usage_defaults_and_values():
    """Verify TokenUsage defaults and positive count constraints."""
    usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 30


@pytest.mark.parametrize("invalid_kwargs", [
    {"prompt_tokens": -1},
    {"completion_tokens": -5},
    {"total_tokens": -10},
])
def test_token_usage_negative_counts_rejected(invalid_kwargs):
    """Verify TokenUsage rejects negative token numbers."""
    with pytest.raises(ValidationError):
        TokenUsage(**invalid_kwargs)


def test_finish_reason_values_and_rejection():
    """Verify valid finish reason enum members and rejection of invalid strings."""
    assert FinishReason.STOP == "stop"
    assert FinishReason.TOOL_CALLS == "tool_calls"
    assert FinishReason.LENGTH == "length"
    assert FinishReason.ERROR == "error"

    # Rejection of invalid finish reason in GenerationResponse
    with pytest.raises(ValidationError):
        GenerationResponse(finish_reason="unsupported_finish_reason")


def test_invalid_primitive_types_rejected():
    """Verify inappropriate primitive types are rejected by Pydantic validation."""
    # Token count given an unparseable non-numeric string
    with pytest.raises(ValidationError):
        TokenUsage(prompt_tokens="not_a_number")

    # Temperature given non-numeric string
    with pytest.raises(ValidationError):
        GenerationRequest(
            messages=[Message(role=Role.USER, content="hi")],
            temperature="hot",
        )

    # ModelCapabilities given invalid boolean type
    with pytest.raises(ValidationError):
        ModelCapabilities(model_name="model", is_installed="invalid_bool")


# -----------------------------------------------------------------------------
# 6. GenerationRequest and GenerationResponse
# -----------------------------------------------------------------------------

def test_generation_request_validation():
    """Verify GenerationRequest message requirements and option bounds."""
    msg = Message(role=Role.USER, content="Hello")

    # Valid request
    req = GenerationRequest(
        messages=[msg],
        temperature=0.7,
        max_tokens=256,
    )
    assert len(req.messages) == 1
    assert req.temperature == 0.7
    assert req.max_tokens == 256
    assert req.tools is None

    # Empty messages list rejected
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[])

    # Temperature bounds
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], temperature=-0.1)

    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], temperature=2.5)

    # Max tokens > 0
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], max_tokens=0)

    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], max_tokens=-10)


def test_generation_response_has_tool_calls_property():
    """Verify has_tool_calls accurately reflects presence of structured tool calls."""
    # Text-only response
    resp_text = GenerationResponse(content="Simple answer", tool_calls=[])
    assert resp_text.has_tool_calls is False
    assert resp_text.finish_reason == FinishReason.STOP

    # Response with tool calls
    tc = ToolCall(function=FunctionCall(name="run_cmd", arguments={"cmd": "dir"}))
    resp_tools = GenerationResponse(
        content=None,
        tool_calls=[tc],
        finish_reason=FinishReason.TOOL_CALLS,
    )
    assert resp_tools.has_tool_calls is True
    assert len(resp_tools.tool_calls) == 1

    # Text that contains JSON must NOT be treated as structured tool calls
    pseudo_json_text = '```json\n{"tool": "run_cmd"}\n```'
    resp_pseudo = GenerationResponse(content=pseudo_json_text, tool_calls=[])
    assert resp_pseudo.has_tool_calls is False
    assert resp_pseudo.content == pseudo_json_text


# -----------------------------------------------------------------------------
# 7. Capabilities and Diagnostics
# -----------------------------------------------------------------------------

def test_tool_support_status_enum():
    """Verify ToolSupportStatus values conform to specification."""
    assert ToolSupportStatus.OBSERVED == "observed"
    assert ToolSupportStatus.NOT_OBSERVED == "not_observed"
    assert ToolSupportStatus.INCONCLUSIVE == "inconclusive"
    assert ToolSupportStatus.UNTESTED == "untested"


def test_model_capabilities_defaults():
    """Verify ModelCapabilities defaults unknown runtime context and metadata to None."""
    caps = ModelCapabilities(model_name="qwen2.5-coder:3b", is_installed=True)
    assert caps.model_name == "qwen2.5-coder:3b"
    assert caps.is_installed is True
    assert caps.architecture_context_length is None
    assert caps.configured_context_window is None
    assert caps.effective_runtime_context_window is None
    assert caps.advertised_tools is None
    assert caps.structured_tool_status == ToolSupportStatus.UNTESTED
    assert caps.parameter_size is None
    assert caps.quantization_level is None


def test_health_status_is_healthy_logic():
    """Verify HealthStatus.is_healthy evaluates both reachability and model installation."""
    # Fully healthy
    h1 = HealthStatus(
        service_reachable=True,
        model_installed=True,
        base_url="http://localhost:11434",
        model_name="qwen2.5-coder:3b",
    )
    assert h1.is_healthy is True

    # Reachable but model missing
    h2 = HealthStatus(
        service_reachable=True,
        model_installed=False,
        base_url="http://localhost:11434",
        model_name="missing_model",
        error_message="Model not found",
    )
    assert h2.is_healthy is False

    # Unreachable
    h3 = HealthStatus(
        service_reachable=False,
        model_installed=False,
        base_url="http://localhost:11434",
        model_name="qwen2.5-coder:3b",
        error_message="Connection refused",
    )
    assert h3.is_healthy is False


def test_generation_health_status():
    """Verify GenerationHealthStatus attributes and defaults."""
    ghs = GenerationHealthStatus(generation_successful=True, response_time_ms=124.5)
    assert ghs.generation_successful is True
    assert ghs.response_time_ms == 124.5
    assert ghs.error_message is None


# -----------------------------------------------------------------------------
# 8. Expanded Serialization & Deserialization Tests (Pydantic v2)
# -----------------------------------------------------------------------------

def test_message_roundtrip_serialization():
    """Verify Message serialization and deserialization roundtrip."""
    tc = ToolCall(id="call_01", function=FunctionCall(name="read_file", arguments={"path": "a.txt"}))
    original_msg = Message(role=Role.ASSISTANT, content="Done", tool_calls=[tc])

    json_str = original_msg.model_dump_json()
    reconstructed = Message.model_validate_json(json_str)

    assert reconstructed.role == original_msg.role
    assert reconstructed.content == original_msg.content
    assert len(reconstructed.tool_calls) == 1
    assert reconstructed.tool_calls[0].id == "call_01"
    assert reconstructed.tool_calls[0].function.name == "read_file"
    assert reconstructed.tool_calls[0].function.arguments == {"path": "a.txt"}


def test_generation_request_roundtrip_serialization():
    """Verify GenerationRequest serialization and deserialization roundtrip with tools."""
    tool_def = ToolDefinition(
        function=FunctionDefinition(
            name="write_file",
            description="Write text to file",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}},
        )
    )
    req = GenerationRequest(
        messages=[
            Message(role=Role.SYSTEM, content="System prompt"),
            Message(role=Role.USER, content="User prompt"),
        ],
        tools=[tool_def],
        temperature=0.2,
        max_tokens=1024,
    )

    json_str = req.model_dump_json()
    reconstructed = GenerationRequest.model_validate_json(json_str)

    assert len(reconstructed.messages) == 2
    assert reconstructed.messages[0].role == Role.SYSTEM
    assert reconstructed.messages[1].role == Role.USER
    assert reconstructed.temperature == 0.2
    assert reconstructed.max_tokens == 1024
    assert len(reconstructed.tools) == 1
    assert reconstructed.tools[0].function.name == "write_file"


def test_generation_response_roundtrip_serialization():
    """Verify GenerationResponse roundtrip preserves finish_reason, tool calls, and has_tool_calls."""
    tc = ToolCall(id="call_x", function=FunctionCall(name="get_size", arguments={"file": "test.py"}))
    usage = TokenUsage(prompt_tokens=42, completion_tokens=15, total_tokens=57)
    resp = GenerationResponse(
        content=None,
        tool_calls=[tc],
        finish_reason=FinishReason.TOOL_CALLS,
        usage=usage,
        raw_response={"debug": "val"},
    )

    json_str = resp.model_dump_json()
    reconstructed = GenerationResponse.model_validate_json(json_str)

    assert reconstructed.content is None
    assert reconstructed.finish_reason == FinishReason.TOOL_CALLS
    assert reconstructed.usage.prompt_tokens == 42
    assert reconstructed.usage.total_tokens == 57
    assert reconstructed.raw_response == {"debug": "val"}
    assert reconstructed.has_tool_calls is True
    assert len(reconstructed.tool_calls) == 1
    assert reconstructed.tool_calls[0].id == "call_x"
    assert reconstructed.tool_calls[0].function.name == "get_size"


def test_model_capabilities_roundtrip_serialization():
    """Verify ModelCapabilities roundtrip preserves context window metrics, status enums, and None fields."""
    caps = ModelCapabilities(
        model_name="qwen2.5-coder:3b",
        is_installed=True,
        architecture_context_length=32768,
        configured_context_window=4096,
        effective_runtime_context_window=None,
        advertised_tools=True,
        structured_tool_status=ToolSupportStatus.OBSERVED,
        parameter_size="3.2B",
        quantization_level="Q4_K_M",
    )

    json_str = caps.model_dump_json()
    reconstructed = ModelCapabilities.model_validate_json(json_str)

    assert reconstructed.model_name == "qwen2.5-coder:3b"
    assert reconstructed.is_installed is True
    assert reconstructed.architecture_context_length == 32768
    assert reconstructed.configured_context_window == 4096
    assert reconstructed.effective_runtime_context_window is None
    assert reconstructed.advertised_tools is True
    assert reconstructed.structured_tool_status == ToolSupportStatus.OBSERVED
    assert reconstructed.parameter_size == "3.2B"
    assert reconstructed.quantization_level == "Q4_K_M"


def test_health_status_roundtrip_serialization():
    """Verify HealthStatus roundtrip and is_healthy property."""
    health = HealthStatus(
        service_reachable=True,
        model_installed=True,
        base_url="http://localhost:11434",
        model_name="qwen2.5-coder:3b",
        details={"version": "0.34.2"},
    )

    json_str = health.model_dump_json()
    reconstructed = HealthStatus.model_validate_json(json_str)

    assert reconstructed.service_reachable is True
    assert reconstructed.model_installed is True
    assert reconstructed.base_url == "http://localhost:11434"
    assert reconstructed.model_name == "qwen2.5-coder:3b"
    assert reconstructed.details == {"version": "0.34.2"}
    assert reconstructed.is_healthy is True


def test_generation_health_status_roundtrip_serialization():
    """Verify GenerationHealthStatus roundtrip serialization."""
    ghs = GenerationHealthStatus(
        generation_successful=False,
        response_time_ms=500.0,
        error_message="Inference timeout",
    )

    json_str = ghs.model_dump_json()
    reconstructed = GenerationHealthStatus.model_validate_json(json_str)

    assert reconstructed.generation_successful is False
    assert reconstructed.response_time_ms == 500.0
    assert reconstructed.error_message == "Inference timeout"


def test_generation_request_optional_dual_model_fields():
    """Verify GenerationRequest accepts model, response_format, think, and timeout cleanly."""
    msg = Message(role=Role.USER, content="Plan this feature")
    req = GenerationRequest(
        messages=[msg],
        model="qwen3:4b",
        response_format={"type": "object", "properties": {"objective": {"type": "string"}}},
        think=False,
        timeout=45.0,
    )
    assert req.model == "qwen3:4b"
    assert isinstance(req.response_format, dict)
    assert req.think is False
    assert req.timeout == 45.0

    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], model="   ")
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], response_format={})
    with pytest.raises(ValidationError):
        GenerationRequest(messages=[msg], timeout=0)


def test_generation_response_preserves_reported_metadata_without_fabrication():
    """Verify GenerationResponse preserves missing vs reported usage, latency, model, and thinking."""
    resp = GenerationResponse(content="Done")
    assert resp.model is None
    assert resp.latency_seconds is None
    assert resp.thinking is None
    assert resp.metadata == {}
    assert resp.tool_call_source == "none"
    assert resp.usage.prompt_tokens_reported is None
    assert resp.usage.completion_tokens_reported is None
