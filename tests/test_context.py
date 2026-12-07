"""Comprehensive unit tests for YOK AI Conversation Context Manager."""

import copy
import uuid
import pytest
from pydantic import ValidationError

from yok_ai.agent.context import ConversationContext
from yok_ai.exceptions import ContextError
from yok_ai.llm.types import (
    FunctionCall,
    FunctionDefinition,
    GenerationRequest,
    Message,
    Role,
    ToolCall,
    ToolDefinition,
)


# ============================================================================
# 1. Initialization and Session ID
# ============================================================================

def test_init_defaults():
    """Verify default initialization parameters."""
    ctx = ConversationContext()

    assert ctx.system_prompt is None
    assert ctx.count_messages() == 0
    assert ctx.get_messages() == []
    assert ctx.get_last_message() is None

    # Valid UUID session_id
    parsed_uuid = uuid.UUID(ctx.session_id)
    assert str(parsed_uuid) == ctx.session_id


def test_init_with_system_prompt():
    """Verify initialization with a system prompt."""
    prompt = "You are YOK AI, an expert programming assistant."
    ctx = ConversationContext(system_prompt=prompt)

    assert ctx.system_prompt == prompt
    assert ctx.count_messages() == 1
    messages = ctx.get_messages()
    assert len(messages) == 1
    assert messages[0].role == Role.SYSTEM
    assert messages[0].content == prompt


def test_init_custom_session_id():
    """Verify custom session identifier assignment."""
    custom_id = "session-test-12345"
    ctx = ConversationContext(session_id=custom_id)

    assert ctx.session_id == custom_id


@pytest.mark.parametrize("invalid_id", ["", "   ", None, 123, []])
def test_init_invalid_session_id(invalid_id):
    """Verify rejection of empty or non-string custom session IDs."""
    if invalid_id is None:
        # None is valid (auto-generates UUID)
        ctx = ConversationContext(session_id=None)
        assert ctx.session_id is not None
    else:
        with pytest.raises(ContextError):
            ConversationContext(session_id=invalid_id)


@pytest.mark.parametrize("invalid_max_msg", [0, -1, -50, True, False, 3.5, "ten"])
def test_init_invalid_max_messages(invalid_max_msg):
    """Verify rejection of invalid max_messages boundaries and types."""
    with pytest.raises(ContextError):
        ConversationContext(max_messages=invalid_max_msg)


@pytest.mark.parametrize("invalid_chars", [0, -1, 49, True, False, "8000"])
def test_init_invalid_max_tool_output_chars(invalid_chars):
    """Verify rejection of invalid max_tool_output_chars boundaries and types."""
    with pytest.raises(ContextError):
        ConversationContext(max_tool_output_chars=invalid_chars)


# ============================================================================
# 2. System Prompt Management
# ============================================================================

def test_set_system_prompt_empty_history():
    """Verify set_system_prompt inserts system message at index 0."""
    ctx = ConversationContext()
    msg = ctx.set_system_prompt("Initial instruction")

    assert msg.role == Role.SYSTEM
    assert msg.content == "Initial instruction"
    assert ctx.system_prompt == "Initial instruction"
    assert ctx.count_messages() == 1


def test_set_system_prompt_replaces_existing():
    """Verify set_system_prompt replaces existing system prompt at index 0."""
    ctx = ConversationContext(system_prompt="Old instruction")
    ctx.add_user_message("Hello")

    updated = ctx.set_system_prompt("New instruction")

    assert updated.content == "New instruction"
    assert ctx.system_prompt == "New instruction"
    messages = ctx.get_messages()
    assert len(messages) == 2
    assert messages[0].role == Role.SYSTEM
    assert messages[0].content == "New instruction"
    assert messages[1].role == Role.USER
    assert messages[1].content == "Hello"


@pytest.mark.parametrize("empty_prompt", ["", "   ", "\t\n", None, 123])
def test_set_system_prompt_invalid(empty_prompt):
    """Verify rejection of invalid system prompts."""
    ctx = ConversationContext()
    with pytest.raises(ContextError):
        ctx.set_system_prompt(empty_prompt)


# ============================================================================
# 3. Normal Multi-Turn Conversation
# ============================================================================

def test_normal_multi_turn_flow():
    """Verify standard SYSTEM -> USER -> ASSISTANT -> USER -> ASSISTANT flow."""
    ctx = ConversationContext(system_prompt="System instructions")

    m1 = ctx.add_user_message("What is 2+2?")
    assert m1.role == Role.USER
    assert m1.content == "What is 2+2?"

    m2 = ctx.add_assistant_message("2+2 equals 4.")
    assert m2.role == Role.ASSISTANT
    assert m2.content == "2+2 equals 4."

    m3 = ctx.add_user_message("And 4+4?")
    m4 = ctx.add_assistant_message("4+4 equals 8.")

    assert ctx.count_messages() == 5
    messages = ctx.get_messages()
    assert [m.role for m in messages] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.USER,
        Role.ASSISTANT,
    ]
    assert ctx.get_last_message().content == "4+4 equals 8."


@pytest.mark.parametrize("empty_content", ["", "   ", "\n", None, 42])
def test_add_user_message_invalid_content(empty_content):
    """Verify rejection of empty or non-string user content."""
    ctx = ConversationContext()
    with pytest.raises(ContextError):
        ctx.add_user_message(empty_content)


def test_consecutive_user_messages_rejected():
    """Verify that consecutive user messages without assistant response are rejected."""
    ctx = ConversationContext()
    ctx.add_user_message("First question")

    with pytest.raises(ContextError) as exc_info:
        ctx.add_user_message("Second question")
    assert "assistant response expected" in str(exc_info.value)


def test_assistant_without_user_message_rejected():
    """Verify that assistant cannot respond before any user message."""
    ctx = ConversationContext(system_prompt="System prompt")
    with pytest.raises(ContextError) as exc_info:
        ctx.add_assistant_message("I am responding to nothing.")
    assert "user message expected" in str(exc_info.value)


def test_consecutive_assistant_messages_rejected():
    """Verify that consecutive assistant messages are rejected."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")
    ctx.add_assistant_message("Response 1")

    with pytest.raises(ContextError) as exc_info:
        ctx.add_assistant_message("Response 2")
    assert "following another assistant message" in str(exc_info.value)


# ============================================================================
# 4. Assistant Structured Tool Calls
# ============================================================================

def test_assistant_tool_call_without_text():
    """Verify assistant message with structured tool call and no text content."""
    ctx = ConversationContext()
    ctx.add_user_message("Read the file foo.py")

    tc = ToolCall(
        id="call_read_1",
        function=FunctionCall(name="read_file", arguments={"path": "foo.py"}),
    )
    msg = ctx.add_assistant_message(content=None, tool_calls=[tc])

    assert msg.role == Role.ASSISTANT
    assert msg.content is None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_read_1"
    assert msg.tool_calls[0].function.name == "read_file"


def test_assistant_tool_call_with_text():
    """Verify assistant message with both text explanation and tool calls."""
    ctx = ConversationContext()
    ctx.add_user_message("Search for references to Settings")

    tc = ToolCall(
        id="call_search_1",
        function=FunctionCall(name="search_code", arguments={"query": "Settings"}),
    )
    msg = ctx.add_assistant_message(
        content="I will search the repository for Settings.",
        tool_calls=[tc],
    )

    assert msg.content == "I will search the repository for Settings."
    assert len(msg.tool_calls) == 1


# ============================================================================
# 5. Multiple Tool Calls & Tool Result Matching
# ============================================================================

def test_multiple_tool_calls_resolution_by_id():
    """Verify assistant emitting multiple tool calls and fulfilling them by ID."""
    ctx = ConversationContext()
    ctx.add_user_message("Inspect file1.py and file2.py")

    tc1 = ToolCall(
        id="call_f1",
        function=FunctionCall(name="read_file", arguments={"path": "file1.py"}),
    )
    tc2 = ToolCall(
        id="call_f2",
        function=FunctionCall(name="read_file", arguments={"path": "file2.py"}),
    )

    ctx.add_assistant_message(tool_calls=[tc1, tc2])

    # Fulfill second call first (out of order by ID)
    r2 = ctx.add_tool_result(
        tool_name="read_file",
        content="file2 contents",
        tool_call_id="call_f2",
    )
    assert r2.role == Role.TOOL
    assert r2.tool_call_id == "call_f2"

    # Cannot add user message yet - call_f1 is still pending!
    with pytest.raises(ContextError) as exc_info:
        ctx.add_user_message("What did you find?")
    assert "1 tool call(s) remain unresolved" in str(exc_info.value)

    # Cannot add assistant response yet
    with pytest.raises(ContextError) as exc_info:
        ctx.add_assistant_message("I am thinking...")
    assert "1 tool call(s) remain unresolved" in str(exc_info.value)

    # Fulfill first call
    r1 = ctx.add_tool_result(
        tool_name="read_file",
        content="file1 contents",
        tool_call_id="call_f1",
    )
    assert r1.tool_call_id == "call_f1"

    # Now assistant can respond
    final_assistant = ctx.add_assistant_message("Both files inspected.")
    assert final_assistant.content == "Both files inspected."


def test_tool_result_matching_without_id():
    """Verify matching tool result by tool name when tool_call_id is not supplied."""
    ctx = ConversationContext()
    ctx.add_user_message("Run bash command")

    tc = ToolCall(
        id="call_sh",
        function=FunctionCall(name="execute_bash", arguments={"command": "ls"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    # Add result without specifying tool_call_id
    res = ctx.add_tool_result(tool_name="execute_bash", content="file1\nfile2")
    assert res.role == Role.TOOL
    assert res.tool_name == "execute_bash"
    assert res.tool_call_id == "call_sh"  # Propagated from matched call


def test_unexpected_tool_result_rejected():
    """Verify rejection of tool result when no tool calls are pending."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")
    ctx.add_assistant_message("Hi there!")

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="read_file", content="data")
    assert "no tool calls are pending" in str(exc_info.value)


def test_unknown_tool_call_id_rejected():
    """Verify rejection of tool result with unknown tool_call_id."""
    ctx = ConversationContext()
    ctx.add_user_message("Read file")
    tc = ToolCall(
        id="valid_call_id",
        function=FunctionCall(name="read_file", arguments={"path": "a.txt"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(
            tool_name="read_file",
            content="data",
            tool_call_id="unknown_call_id",
        )
    assert "Unknown tool call id" in str(exc_info.value)


def test_duplicate_tool_result_rejected():
    """Verify rejection of duplicate tool results for the same tool call id."""
    ctx = ConversationContext()
    ctx.add_user_message("Read file")
    tc1 = ToolCall(
        id="call_1",
        function=FunctionCall(name="read_file", arguments={"path": "a.txt"}),
    )
    tc2 = ToolCall(
        id="call_2",
        function=FunctionCall(name="read_file", arguments={"path": "b.txt"}),
    )
    ctx.add_assistant_message(tool_calls=[tc1, tc2])

    ctx.add_tool_result(tool_name="read_file", content="data a", tool_call_id="call_1")

    # Attempting to supply result for call_1 again
    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="read_file", content="data a again", tool_call_id="call_1")
    assert "Duplicate tool result" in str(exc_info.value)


def test_tool_name_mismatch_rejected():
    """Verify rejection when tool_name does not match the requested function name."""
    ctx = ConversationContext()
    ctx.add_user_message("Read file")
    tc = ToolCall(
        id="call_1",
        function=FunctionCall(name="read_file", arguments={"path": "a.txt"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(
            tool_name="execute_bash",
            content="output",
            tool_call_id="call_1",
        )
    assert "Tool name mismatch" in str(exc_info.value)


def test_user_message_immediately_after_tool_rejected():
    """Verify user cannot interrupt immediately following tool result before assistant reply."""
    ctx = ConversationContext()
    ctx.add_user_message("Do task")
    tc = ToolCall(
        id="call_1",
        function=FunctionCall(name="read_file", arguments={"path": "a.txt"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])
    ctx.add_tool_result(tool_name="read_file", content="content", tool_call_id="call_1")

    # All tools are fulfilled, but assistant has not consumed them yet
    with pytest.raises(ContextError) as exc_info:
        ctx.add_user_message("Another command")
    assert "Cannot add user message immediately after tool results" in str(exc_info.value)


# ============================================================================
# 6. Defensive History Isolation
# ============================================================================

def test_defensive_copy_isolation():
    """Verify that external mutation of returned messages cannot corrupt internal state."""
    ctx = ConversationContext(system_prompt="Original system")
    ctx.add_user_message("Original user")

    # Mutating returned list
    messages = ctx.get_messages()
    messages.pop()
    assert ctx.count_messages() == 2

    # Mutating Message object attributes
    messages = ctx.get_messages()
    messages[0].content = "Hacked system"
    messages[1].content = "Hacked user"

    internal_messages = ctx.get_messages()
    assert internal_messages[0].content == "Original system"
    assert internal_messages[1].content == "Original user"

    # Mutating get_last_message()
    last = ctx.get_last_message()
    last.content = "Hacked last"
    assert ctx.get_last_message().content == "Original user"


# ============================================================================
# 7. Output Truncation
# ============================================================================

def test_tool_output_truncation_under_limit():
    """Verify tool output within limit is not modified."""
    ctx = ConversationContext(max_tool_output_chars=1000)
    ctx.add_user_message("Run command")
    tc = ToolCall(
        id="call_1",
        function=FunctionCall(name="test_tool", arguments={}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    content = "Hello world! Short output."
    msg = ctx.add_tool_result(tool_name="test_tool", content=content, tool_call_id="call_1")

    assert msg.content == content
    assert len(msg.content) == len(content)


def test_tool_output_truncation_exceeding_limit():
    """Verify oversized tool output is truncated to exact limit with markers."""
    max_chars = 200
    ctx = ConversationContext(max_tool_output_chars=max_chars)
    ctx.add_user_message("Run big command")
    tc = ToolCall(
        id="call_1",
        function=FunctionCall(name="test_tool", arguments={}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    long_output = "START_" + ("X" * 1000) + "_END"
    msg = ctx.add_tool_result(tool_name="test_tool", content=long_output, tool_call_id="call_1")

    assert len(msg.content) <= max_chars
    assert "output truncated from 1010 to 200 characters" in msg.content
    assert msg.content.startswith("START_")
    assert msg.content.endswith("_END")


# ============================================================================
# 8. History Budgeting & Pruning
# ============================================================================

def test_pruning_complete_conversation_units():
    """Verify sliding-window pruning removes oldest complete conversation units."""
    # Budget of 4 messages.
    # Initial state: SYSTEM + USER1 + ASST1 + USER2 + ASST2 = 5 messages (> 4).
    # Pruning should remove USER1 + ASST1, leaving: SYSTEM + USER2 + ASST2 = 3 messages.
    ctx = ConversationContext(system_prompt="System Prompt", max_messages=4)

    ctx.add_user_message("User turn 1")
    ctx.add_assistant_message("Assistant turn 1")
    assert ctx.count_messages() == 3

    ctx.add_user_message("User turn 2")
    # At this point: SYSTEM, USER1, ASST1, USER2 (4 messages <= 4)
    assert ctx.count_messages() == 4

    ctx.add_assistant_message("Assistant turn 2")
    # Now adding ASST2 would make 5 > 4. Unit 1 (USER1, ASST1) is complete and pruned.
    # Result: SYSTEM, USER2, ASST2 (3 messages)
    assert ctx.count_messages() == 3
    messages = ctx.get_messages()
    assert messages[0].content == "System Prompt"
    assert messages[1].content == "User turn 2"
    assert messages[2].content == "Assistant turn 2"


def test_pruning_preserves_unresolved_tool_call_units():
    """Verify that an active turn with unresolved tool calls is never pruned."""
    # max_messages=3
    ctx = ConversationContext(system_prompt="System Prompt", max_messages=3)
    ctx.add_user_message("User 1")
    tc = ToolCall(
        id="c1",
        function=FunctionCall(name="read_file", arguments={"path": "x"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])
    # Total messages: [SYSTEM, USER1, ASST1(tc)] = 3 messages.

    # Adding tool result makes 4 messages > 3.
    # Unit 1 is NOT complete because assistant hasn't responded yet!
    # Context must retain history rather than corrupting the active tool loop.
    ctx.add_tool_result(tool_name="read_file", content="contents", tool_call_id="c1")

    assert ctx.count_messages() == 4
    messages = ctx.get_messages()
    assert [m.role for m in messages] == [
        Role.SYSTEM,
        Role.USER,
        Role.ASSISTANT,
        Role.TOOL,
    ]


# ============================================================================
# 9. Clear and Reset
# ============================================================================

def test_clear_preserves_system_prompt():
    """Verify clear() purges conversation turns but retains system prompt."""
    ctx = ConversationContext(system_prompt="Permanent system instructions")
    ctx.add_user_message("Question")
    ctx.add_assistant_message("Answer")

    ctx.clear()

    assert ctx.count_messages() == 1
    assert ctx.system_prompt == "Permanent system instructions"
    assert ctx.get_messages()[0].role == Role.SYSTEM


def test_clear_without_system_prompt():
    """Verify clear() resets to completely empty history when no system prompt was set."""
    ctx = ConversationContext()
    ctx.add_user_message("Question")
    ctx.add_assistant_message("Answer")

    ctx.clear()

    assert ctx.count_messages() == 0
    assert ctx.system_prompt is None


def test_reset_purges_all_messages():
    """Verify reset() wipes all messages including system prompt."""
    ctx = ConversationContext(system_prompt="Old system prompt")
    ctx.add_user_message("Question")
    ctx.add_assistant_message("Answer")

    ctx.reset()

    assert ctx.count_messages() == 0
    assert ctx.system_prompt is None


def test_reset_with_new_system_prompt():
    """Verify reset() sets a new system prompt."""
    ctx = ConversationContext(system_prompt="Old system prompt")
    ctx.add_user_message("Question")
    ctx.add_assistant_message("Answer")

    ctx.reset(new_system_prompt="Brand new instructions")

    assert ctx.count_messages() == 1
    assert ctx.system_prompt == "Brand new instructions"


# ============================================================================
# 10. GenerationRequest Integration
# ============================================================================

def test_to_generation_request_basic():
    """Verify to_generation_request produces a valid payload."""
    ctx = ConversationContext(system_prompt="System instructions")
    ctx.add_user_message("Hello")

    req = ctx.to_generation_request(temperature=0.7, max_tokens=256)

    assert isinstance(req, GenerationRequest)
    assert len(req.messages) == 2
    assert req.messages[0].role == Role.SYSTEM
    assert req.messages[1].role == Role.USER
    assert req.temperature == 0.7
    assert req.max_tokens == 256
    assert req.tools is None


def test_to_generation_request_with_tools():
    """Verify to_generation_request attaches tool definitions."""
    ctx = ConversationContext()
    ctx.add_user_message("Run ls")

    tool_def = ToolDefinition(
        function=FunctionDefinition(
            name="execute_bash",
            description="Run command in shell",
            parameters={"type": "object", "properties": {"cmd": {"type": "string"}}},
        )
    )

    req = ctx.to_generation_request(tools=[tool_def])

    assert req.tools is not None
    assert len(req.tools) == 1
    assert req.tools[0].function.name == "execute_bash"


def test_to_generation_request_empty_history_rejected():
    """Verify to_generation_request raises ContextError when history is empty."""
    ctx = ConversationContext()
    with pytest.raises(ContextError) as exc_info:
        ctx.to_generation_request()
    assert "empty conversation history" in str(exc_info.value)


@pytest.mark.parametrize("invalid_temp", [-0.1, 2.1, 5.0])
def test_to_generation_request_invalid_temperature(invalid_temp):
    """Verify to_generation_request rejects temperature outside [0.0, 2.0]."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")
    with pytest.raises(ContextError):
        ctx.to_generation_request(temperature=invalid_temp)


@pytest.mark.parametrize("invalid_max_tok", [0, -1, -100])
def test_to_generation_request_invalid_max_tokens(invalid_max_tok):
    """Verify to_generation_request rejects max_tokens <= 0."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")
    with pytest.raises(ContextError):
        ctx.to_generation_request(max_tokens=invalid_max_tok)


def test_public_package_export():
    """Verify ConversationContext is properly exported from yok_ai.agent."""
    from yok_ai.agent import ConversationContext as ExportedContext

    assert ExportedContext is ConversationContext


def test_tool_output_exact_boundary():
    """Verify exact boundary behavior: content exactly at limit is untouched."""
    limit = 100
    ctx = ConversationContext(max_tool_output_chars=limit)
    ctx.add_user_message("Run tool")
    tc = ToolCall(id="c1", function=FunctionCall(name="t1", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc])

    exact_content = "A" * limit
    msg = ctx.add_tool_result(tool_name="t1", content=exact_content, tool_call_id="c1")
    assert msg.content == exact_content
    assert len(msg.content) == limit


def test_same_tool_name_multiple_calls_reverse_order_fulfillment():
    """Verify multiple calls to same tool name with distinct IDs can be fulfilled in any order."""
    ctx = ConversationContext()
    ctx.add_user_message("Fetch two files")
    tc1 = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "a"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "b"}))
    ctx.add_assistant_message(tool_calls=[tc1, tc2])

    # Fulfill c2 first
    ctx.add_tool_result(tool_name="read_file", content="content b", tool_call_id="c2")
    # Fulfill c1 second
    ctx.add_tool_result(tool_name="read_file", content="content a", tool_call_id="c1")

    # Now assistant can respond
    final = ctx.add_assistant_message("Fetched both")
    assert final.content == "Fetched both"
    assert ctx.count_messages() == 5


def test_ambiguous_tool_call_matching_rejected():
    """Verify ambiguous matching is rejected when multiple pending calls share tool_name and no ID is given."""
    ctx = ConversationContext()
    ctx.add_user_message("Read both files")
    tc1 = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "a"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "b"}))
    ctx.add_assistant_message(tool_calls=[tc1, tc2])

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="read_file", content="some content", tool_call_id=None)
    assert "Ambiguous tool call match" in str(exc_info.value)
    assert "explicit tool_call_id is required" in str(exc_info.value)


def test_ambiguous_tool_call_matching_with_missing_ids():
    """Verify multiple pending calls with identical tool name and missing IDs raise ambiguous error."""
    ctx = ConversationContext()
    ctx.add_user_message("Run commands")
    tc1 = ToolCall(id=None, function=FunctionCall(name="run_cmd", arguments={"c": 1}))
    tc2 = ToolCall(id=None, function=FunctionCall(name="run_cmd", arguments={"c": 2}))
    ctx.add_assistant_message(tool_calls=[tc1, tc2])

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="run_cmd", content="out")
    assert "Ambiguous tool call match" in str(exc_info.value)


def test_assistant_duplicate_tool_call_ids_rejected():
    """Verify duplicate non-empty tool-call IDs in the same assistant message are rejected."""
    ctx = ConversationContext()
    ctx.add_user_message("Run tools")
    tc1 = ToolCall(id="dup_id", function=FunctionCall(name="tool_a", arguments={}))
    tc2 = ToolCall(id="dup_id", function=FunctionCall(name="tool_b", arguments={}))

    with pytest.raises(ContextError) as exc_info:
        ctx.add_assistant_message(tool_calls=[tc1, tc2])
    assert "Duplicate tool call id 'dup_id'" in str(exc_info.value)


def test_assistant_multiple_none_tool_call_ids_allowed():
    """Verify multiple tool calls with id=None are permitted within assistant message."""
    ctx = ConversationContext()
    ctx.add_user_message("Run tools")
    tc1 = ToolCall(id=None, function=FunctionCall(name="tool_a", arguments={}))
    tc2 = ToolCall(id=None, function=FunctionCall(name="tool_b", arguments={}))

    msg = ctx.add_assistant_message(tool_calls=[tc1, tc2])
    assert len(msg.tool_calls) == 2
    assert msg.tool_calls[0].id is None
    assert msg.tool_calls[1].id is None


def test_docstring_sequential_not_thread_safe():
    """Verify ConversationContext docstring clarifies non-thread-safe sequential execution."""
    doc = ConversationContext.__doc__
    assert doc is not None
    assert "synchronous sequential execution" in doc
    assert "not thread-safe" in doc


# ============================================================================
# 11. Serialization Round-Trip
# ============================================================================

def test_serialization_round_trip():
    """Verify to_dict() and from_dict() faithfully preserve state."""
    ctx = ConversationContext(
        system_prompt="Instruction",
        session_id="custom-session-uuid",
        max_messages=10,
        max_tool_output_chars=4000,
    )
    ctx.add_user_message("User query")
    tc = ToolCall(
        id="call_x",
        function=FunctionCall(name="query_db", arguments={"table": "users"}),
    )
    ctx.add_assistant_message(content="Querying...", tool_calls=[tc])
    ctx.add_tool_result(tool_name="query_db", content="[{'id': 1}]", tool_call_id="call_x")
    ctx.add_assistant_message(content="Found 1 user.")

    data = ctx.to_dict()
    restored = ConversationContext.from_dict(data)

    assert restored.session_id == "custom-session-uuid"
    assert restored.system_prompt == "Instruction"
    assert restored.count_messages() == 5
    messages = restored.get_messages()
    assert messages[0].role == Role.SYSTEM
    assert messages[1].role == Role.USER
    assert messages[2].role == Role.ASSISTANT
    assert len(messages[2].tool_calls) == 1
    assert messages[3].role == Role.TOOL
    assert messages[3].tool_name == "query_db"
    assert messages[4].role == Role.ASSISTANT
    assert messages[4].content == "Found 1 user."


def test_serialization_round_trip_with_outstanding_tool_calls():
    """Verify serialization faithfully preserves contexts with active unfulfilled tool calls."""
    ctx = ConversationContext()
    ctx.add_user_message("Run two tools")
    tc1 = ToolCall(id="t1", function=FunctionCall(name="tool_1", arguments={}))
    tc2 = ToolCall(id="t2", function=FunctionCall(name="tool_2", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc1, tc2])
    ctx.add_tool_result(tool_name="tool_1", content="res1", tool_call_id="t1")

    data = ctx.to_dict()
    assert len(data["pending_tool_calls"]) == 1
    assert data["pending_tool_calls"][0]["id"] == "t2"
    assert data["fulfilled_tool_call_ids"] == ["t1"]

    restored = ConversationContext.from_dict(data)
    assert restored.count_messages() == 3
    # Verify remaining tool call can still be fulfilled
    msg = restored.add_tool_result(tool_name="tool_2", content="res2", tool_call_id="t2")
    assert msg.tool_call_id == "t2"
    # Now assistant can respond
    final = restored.add_assistant_message("Done both")
    assert final.content == "Done both"


def test_from_dict_rejects_inconsistent_pending_calls():
    """Verify from_dict rejects when pending_tool_calls does not match trajectory state."""
    ctx = ConversationContext()
    ctx.add_user_message("Fetch data")
    tc = ToolCall(id="t1", function=FunctionCall(name="tool_1", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc])

    data = ctx.to_dict()
    # Tamper with pending_tool_calls (empty it while history still expects t1)
    data["pending_tool_calls"] = []

    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(data)
    assert "Inconsistent pending tool calls" in str(exc_info.value)


def test_from_dict_rejects_inconsistent_fulfilled_ids():
    """Verify from_dict rejects when fulfilled_tool_call_ids contains undeclared IDs."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")
    ctx.add_assistant_message("Hi")

    data = ctx.to_dict()
    data["fulfilled_tool_call_ids"] = ["ghost_call_id"]

    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(data)
    assert "Inconsistent fulfilled_tool_call_ids" in str(exc_info.value)


def test_from_dict_rejects_invalid_trajectory_transitions():
    """Verify from_dict rejects invalid conversation sequences."""
    # Consecutive user messages in serialized data
    bad_data = {
        "session_id": "test",
        "messages": [
            {"role": "user", "content": "Question 1"},
            {"role": "user", "content": "Question 2"},
        ],
    }
    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(bad_data)
    assert "consecutive USER messages" in str(exc_info.value)

    # Tool message without assistant tool-call
    bad_data2 = {
        "session_id": "test",
        "messages": [
            {"role": "user", "content": "Question 1"},
            {"role": "tool", "content": "Result", "tool_name": "tool_x"},
        ],
    }
    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(bad_data2)
    assert "without pending tool calls" in str(exc_info.value)


def test_from_dict_rejects_id_both_pending_and_fulfilled():
    """Verify from_dict rejects when a tool call ID is marked both pending and fulfilled."""
    bad_data = {
        "session_id": "test",
        "messages": [
            {"role": "user", "content": "Run tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f1", "arguments": {}},
                    }
                ],
            },
        ],
        "pending_tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "f1", "arguments": {}},
            }
        ],
        "fulfilled_tool_call_ids": ["c1"],
    }
    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(bad_data)
    assert "Inconsistent state: tool call id 'c1' is both pending and fulfilled" in str(exc_info.value)


def test_from_dict_rejects_duplicate_fulfilled_ids():
    """Verify from_dict rejects duplicate entries in fulfilled_tool_call_ids."""
    bad_data = {
        "session_id": "test",
        "messages": [],
        "fulfilled_tool_call_ids": ["c1", "c1"],
    }
    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(bad_data)
    assert "Duplicate fulfilled tool call id 'c1'" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_tool_calls",
    [
        [123],
        ["string_call"],
        [{"function": "not_a_dict"}],
        [{"type": "invalid_type", "function": {"name": "f"}}],
        "not_a_list",
    ],
)
def test_add_assistant_message_malformed_tool_calls_rejected(bad_tool_calls):
    """Verify add_assistant_message safely converts malformed tool_calls into ContextError."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")
    with pytest.raises(ContextError) as exc_info:
        ctx.add_assistant_message(tool_calls=bad_tool_calls)
    assert isinstance(exc_info.value, ContextError)


def test_from_dict_tool_result_id_consistency_no_id_success():
    """Verify from_dict successfully replays legitimate no-ID tool call workflows."""
    valid_data = {
        "session_id": "test",
        "messages": [
            {"role": "user", "content": "Run tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": None,
                        "type": "function",
                        "function": {"name": "f1", "arguments": {}},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Result",
                "tool_name": "f1",
                "tool_call_id": None,
            },
        ],
        "pending_tool_calls": [],
        "fulfilled_tool_call_ids": [],
    }
    restored = ConversationContext.from_dict(valid_data)
    assert restored.count_messages() == 3


def test_from_dict_tool_result_id_consistency_out_of_order_success():
    """Verify from_dict preserves out-of-order tool fulfillment when explicit IDs are used."""
    ctx = ConversationContext()
    ctx.add_user_message("Run tools")
    tc1 = ToolCall(id="c1", function=FunctionCall(name="f1", arguments={}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="f2", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc1, tc2])
    ctx.add_tool_result(tool_name="f2", content="Result 2", tool_call_id="c2")
    ctx.add_tool_result(tool_name="f1", content="Result 1", tool_call_id="c1")

    data = ctx.to_dict()
    assert set(data["fulfilled_tool_call_ids"]) == {"c1", "c2"}
    assert data["pending_tool_calls"] == []

    restored = ConversationContext.from_dict(data)
    assert restored.count_messages() == 4
    # Verify assistant can now respond
    final = restored.add_assistant_message("Done both")
    assert final.content == "Done both"


def test_from_dict_rejects_missing_tool_id_when_tool_call_had_id():
    """Verify from_dict rejects TOOL message missing tool_call_id when pending call had an ID."""
    bad_data = {
        "session_id": "test",
        "messages": [
            {"role": "user", "content": "Run tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f1", "arguments": {}},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Result",
                "tool_name": "f1",
                "tool_call_id": None,
            },
        ],
    }
    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(bad_data)
    assert "requires tool_call_id 'c1'" in str(exc_info.value)


def test_from_dict_rejects_unrelated_tool_id_when_tool_call_had_no_id():
    """Verify from_dict rejects TOOL message with unrelated tool_call_id when pending call had no ID."""
    bad_data = {
        "session_id": "test",
        "messages": [
            {"role": "user", "content": "Run tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": None,
                        "type": "function",
                        "function": {"name": "f1", "arguments": {}},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Result",
                "tool_name": "f1",
                "tool_call_id": "unrelated_id",
            },
        ],
    }
    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(bad_data)
    assert "Unknown or unexpected tool call id 'unrelated_id'" in str(exc_info.value)


@pytest.mark.parametrize(
    "corrupt_data",
    [
        "not a dict",
        {},
        {"session_id": "abc"},  # missing messages
        {"messages": []},  # missing session_id
        {"session_id": "abc", "messages": [{"role": "system", "content": "s"}, {"role": "system", "content": "s2"}]},
        {"session_id": "abc", "messages": [{"role": "assistant", "content": "asst"}]},  # first non-sys is assistant
        {"session_id": "abc", "messages": [{"role": "user", "content": None}]},  # invalid message
    ],
)
def test_from_dict_rejection_of_corrupt_data(corrupt_data):
    """Verify rejection of malformed or inconsistent serialized state."""
    with pytest.raises(ContextError):
        ConversationContext.from_dict(corrupt_data)


# ============================================================================
# 12. Session Isolation
# ============================================================================

def test_session_isolation():
    """Verify that multiple ConversationContext instances remain strictly isolated."""
    ctx1 = ConversationContext(system_prompt="System 1")
    ctx2 = ConversationContext(system_prompt="System 2")

    assert ctx1.session_id != ctx2.session_id

    ctx1.add_user_message("Message in session 1")
    assert ctx1.count_messages() == 2
    assert ctx2.count_messages() == 1

    ctx2.add_user_message("Message in session 2")
    assert ctx1.get_last_message().content == "Message in session 1"
    assert ctx2.get_last_message().content == "Message in session 2"


# ============================================================================
# 13. Transactional Safety & Whitespace Normalization
# ============================================================================

def test_add_tool_result_transactional_on_name_mismatch():
    """Verify failed tool result on name mismatch mutates no state and leaves context usable."""
    ctx = ConversationContext()
    ctx.add_user_message("Run task")
    tc = ToolCall(id="call_1", function=FunctionCall(name="valid_tool", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc])

    initial_pending = ctx._pending_tool_calls.copy()
    initial_fulfilled = ctx._fulfilled_tool_call_ids.copy()
    initial_messages = ctx.get_messages()

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="wrong_tool", content="out", tool_call_id="call_1")
    assert "Tool name mismatch" in str(exc_info.value)

    # Verify all internal state remained unchanged
    assert ctx._pending_tool_calls == initial_pending
    assert ctx._fulfilled_tool_call_ids == initial_fulfilled
    assert ctx.get_messages() == initial_messages

    # Verify context remains completely usable
    msg = ctx.add_tool_result(tool_name="valid_tool", content="out", tool_call_id="call_1")
    assert msg.role == Role.TOOL
    assert len(ctx._pending_tool_calls) == 0
    assert "call_1" in ctx._fulfilled_tool_call_ids


def test_add_tool_result_transactional_on_ambiguous_match():
    """Verify ambiguous match failure mutates no state and leaves context usable."""
    ctx = ConversationContext()
    ctx.add_user_message("Run two tools")
    tc1 = ToolCall(id="c1", function=FunctionCall(name="dup_name", arguments={}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="dup_name", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc1, tc2])

    initial_pending = ctx._pending_tool_calls.copy()
    initial_fulfilled = ctx._fulfilled_tool_call_ids.copy()
    initial_messages = ctx.get_messages()

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="dup_name", content="out", tool_call_id=None)
    assert "Ambiguous tool call match" in str(exc_info.value)

    # State untouched
    assert ctx._pending_tool_calls == initial_pending
    assert ctx._fulfilled_tool_call_ids == initial_fulfilled
    assert ctx.get_messages() == initial_messages

    # Still usable by providing explicit ID
    ctx.add_tool_result(tool_name="dup_name", content="out1", tool_call_id="c1")
    assert len(ctx._pending_tool_calls) == 1
    ctx.add_tool_result(tool_name="dup_name", content="out2", tool_call_id="c2")
    assert len(ctx._pending_tool_calls) == 0


def test_add_assistant_message_malformed_tool_calls_leaves_state_unmutated():
    """Verify malformed tool_calls does not mutate state and leaves context usable."""
    ctx = ConversationContext()
    ctx.add_user_message("Hello")

    initial_messages = ctx.get_messages()

    with pytest.raises(ContextError):
        ctx.add_assistant_message(tool_calls=[123])

    assert ctx.get_messages() == initial_messages

    # Context remains usable
    msg = ctx.add_assistant_message("Valid reply")
    assert msg.content == "Valid reply"
    assert ctx.count_messages() == 2


@pytest.mark.parametrize("ws_id", [" call_1", "call_1 ", "  call_1  ", "\tcall_1\n"])
def test_assistant_message_rejects_id_with_surrounding_whitespace(ws_id):
    """Verify assistant tool calls with surrounding whitespace in IDs are rejected."""
    ctx = ConversationContext()
    ctx.add_user_message("Run")
    tc = ToolCall(id=ws_id, function=FunctionCall(name="t1", arguments={}))
    with pytest.raises(ContextError) as exc_info:
        ctx.add_assistant_message(tool_calls=[tc])
    assert "leading or trailing whitespace" in str(exc_info.value)


@pytest.mark.parametrize("ws_id", [" call_1", "call_1 ", "  call_1  ", "\tcall_1\n"])
def test_tool_result_rejects_id_with_surrounding_whitespace(ws_id):
    """Verify tool results with surrounding whitespace in tool_call_id are rejected."""
    ctx = ConversationContext()
    ctx.add_user_message("Run")
    tc = ToolCall(id="call_1", function=FunctionCall(name="t1", arguments={}))
    ctx.add_assistant_message(tool_calls=[tc])

    with pytest.raises(ContextError) as exc_info:
        ctx.add_tool_result(tool_name="t1", content="out", tool_call_id=ws_id)
    assert "leading or trailing whitespace" in str(exc_info.value)


# ============================================================================
# 14. Serialization Pending ToolCall Complete Integrity
# ============================================================================

def test_from_dict_rejects_modified_pending_tool_call_arguments():
    """Verify from_dict rejects when pending_tool_calls arguments are modified."""
    ctx = ConversationContext()
    ctx.add_user_message("Inspect file")
    tc = ToolCall(
        id="call_inspect",
        function=FunctionCall(name="read_file", arguments={"path": "main.py"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    data = ctx.to_dict()
    assert len(data["pending_tool_calls"]) == 1
    assert data["pending_tool_calls"][0]["function"]["arguments"] == {"path": "main.py"}

    # Tamper with the arguments while keeping id and function name unchanged
    data["pending_tool_calls"][0]["function"]["arguments"] = {"path": "tampered.py"}

    with pytest.raises(ContextError) as exc_info:
        ConversationContext.from_dict(data)
    assert "Inconsistent pending tool call" in str(exc_info.value)


def test_from_dict_accepts_unchanged_pending_tool_call():
    """Verify from_dict successfully restores an unchanged pending tool call."""
    ctx = ConversationContext()
    ctx.add_user_message("Inspect file")
    tc = ToolCall(
        id="call_inspect",
        function=FunctionCall(name="read_file", arguments={"path": "main.py"}),
    )
    ctx.add_assistant_message(tool_calls=[tc])

    data = ctx.to_dict()
    restored = ConversationContext.from_dict(data)

    assert restored.count_messages() == 2
    assert len(restored._pending_tool_calls) == 1
    assert restored._pending_tool_calls[0].id == "call_inspect"
    assert restored._pending_tool_calls[0].function.arguments == {"path": "main.py"}

    # Fulfill the restored pending tool call
    res = restored.add_tool_result(
        tool_name="read_file",
        content="file contents",
        tool_call_id="call_inspect",
    )
    assert res.role == Role.TOOL
    assert len(restored._pending_tool_calls) == 0
