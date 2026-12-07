"""Comprehensive unit and integration tests for the core Agent ReAct controller."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import unittest.mock
import uuid
import pytest

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import (
    Agent,
    AgentResult,
    AgentStatus,
    ToolApprovalRequest,
    ToolExecutionRecord,
)
from yok_ai.config import Settings
from yok_ai.exceptions import (
    AgentExecutionError,
    ContextError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
    ToolArgumentError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    WorkspaceSecurityError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    Role,
    TokenUsage,
    ToolCall,
)
from yok_ai.tools.base import BaseTool
from yok_ai.tools.registry import ToolRegistry
from pydantic import BaseModel, Field


# ===========================================================================
# Test Doubles (Fakes & Mocks)
# ===========================================================================

class MockLLMProvider(LLMProvider):
    """Configurable mock LLM provider returning programmed responses."""

    def __init__(self, settings: Settings, responses: Optional[List[Any]] = None) -> None:
        super().__init__(settings)
        self.responses: List[Any] = list(responses) if responses else []
        self.requests: List[GenerationRequest] = []

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="mock",
            model_name="mock",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.responses:
            return GenerationResponse(content="Default mock final answer")
        resp = self.responses.pop(0)
        if isinstance(resp, BaseException):
            raise resp
        return resp


class EchoArgs(BaseModel):
    message: str = Field(..., description="Message to echo")


class EchoTool(BaseTool):
    name = "echo_tool"
    description = "Echoes a given message."
    args_schema = EchoArgs

    def execute(self, message: str) -> str:
        return f"echo: {message}"


class ReadArgs(BaseModel):
    path: str = Field(..., description="Path to read")


class MockReadFileTool(BaseTool):
    name = "read_file"
    description = "Read file contents"
    args_schema = ReadArgs

    def execute(self, path: str) -> str:
        return f"contents of {path}"


class WriteArgs(BaseModel):
    path: str = Field(..., description="Path to write")
    content: str = Field(..., description="Content to write")


class MockWriteFileTool(BaseTool):
    name = "write_file"
    description = "Write file contents"
    args_schema = WriteArgs

    def execute(self, path: str, content: str) -> str:
        return f"wrote {len(content)} bytes to {path}"


class CommandArgs(BaseModel):
    command: str = Field(..., description="Shell command")


class MockRunCommandTool(BaseTool):
    name = "run_command"
    description = "Run a shell command"
    args_schema = CommandArgs

    def execute(self, command: str) -> str:
        return f"executed: {command}"


class CreateDirArgs(BaseModel):
    path: str = Field(..., description="Path to create")
    parents: bool = Field(default=True)
    exist_ok: bool = Field(default=False)


class MockCreateDirectoryTool(BaseTool):
    name = "create_directory"
    description = "Create a directory structure"
    args_schema = CreateDirArgs

    def execute(self, path: str, parents: bool = True, exist_ok: bool = False) -> str:
        return f"created directory: {path}"


@pytest.fixture
def agent_settings() -> Settings:
    return Settings(
        app_name="YOK AI Test",
        model_name="test-model",
        max_agent_steps=5,
        require_verification=False,
    )


@pytest.fixture
def agent_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(EchoTool())
    reg.register(MockReadFileTool())
    reg.register(MockWriteFileTool())
    reg.register(MockRunCommandTool())
    reg.register(MockCreateDirectoryTool())
    return reg


# ===========================================================================
# 1. Successful Task Completions & ReAct Flow
# ===========================================================================

def test_agent_single_turn_completion(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify single-turn completion when model returns terminal response without tool calls."""
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(content="Task completed successfully.", finish_reason=FinishReason.STOP)],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Hello")

    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == "Task completed successfully."
    assert result.steps_executed == 1
    assert len(result.tool_executions) == 0

    # Verify context has USER -> ASSISTANT
    messages = context.get_messages()
    assert len(messages) == 2
    assert messages[0].role == Role.USER and messages[0].content == "Hello"
    assert messages[1].role == Role.ASSISTANT and messages[1].content == "Task completed successfully."


def test_agent_single_tool_round(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify single ReAct tool cycle: User -> Assistant (tool_call) -> Tool -> Assistant (final)."""
    tc = ToolCall(
        id="call_read_1",
        function=FunctionCall(name="read_file", arguments={"path": "notes.txt"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="Checking notes...",
                tool_calls=[tc],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                content="The notes say: contents of notes.txt",
                finish_reason=FinishReason.STOP,
            ),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("What are my notes?")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 2
    assert "contents of notes.txt" in (result.final_response or "")
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_name == "read_file"
    assert rec.output == "contents of notes.txt"
    assert rec.is_error is False
    assert rec.approved is None  # safe tool

    # Verify context sequence: USER -> ASSISTANT (tool_call) -> TOOL -> ASSISTANT
    messages = context.get_messages()
    assert len(messages) == 4
    assert messages[0].role == Role.USER
    assert messages[1].role == Role.ASSISTANT and messages[1].tool_calls is not None
    assert messages[2].role == Role.TOOL and messages[2].tool_call_id == "call_read_1"
    assert messages[3].role == Role.ASSISTANT and messages[3].content == "The notes say: contents of notes.txt"


def test_agent_multiple_tools_in_single_turn(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify executing multiple tool calls emitted within a single assistant turn."""
    tc1 = ToolCall(
        id="call_1",
        function=FunctionCall(name="read_file", arguments={"path": "a.txt"}),
    )
    tc2 = ToolCall(
        id="call_2",
        function=FunctionCall(name="echo_tool", arguments={"message": "hello"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Both done.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Process both")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 2
    assert len(result.tool_executions) == 2
    assert result.tool_executions[0].tool_name == "read_file"
    assert result.tool_executions[1].tool_name == "echo_tool"

    # Context: USER -> ASSISTANT (2 tools) -> TOOL 1 -> TOOL 2 -> ASSISTANT
    messages = context.get_messages()
    assert len(messages) == 5
    assert messages[0].role == Role.USER
    assert messages[1].role == Role.ASSISTANT and len(messages[1].tool_calls or []) == 2
    assert messages[2].role == Role.TOOL and messages[2].tool_call_id == "call_1"
    assert messages[3].role == Role.TOOL and messages[3].tool_call_id == "call_2"
    assert messages[4].role == Role.ASSISTANT


def test_agent_multi_round_reasoning_cycle(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify multiple consecutive ReAct rounds."""
    tc1 = ToolCall(id="call_1", function=FunctionCall(name="read_file", arguments={"path": "step1.txt"}))
    tc2 = ToolCall(id="call_2", function=FunctionCall(name="read_file", arguments={"path": "step2.txt"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="All steps finished.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Run two-step task")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 3
    assert len(result.tool_executions) == 2


# ===========================================================================
# 2. Maximum-Step Semantics & Budget Enforcement
# ===========================================================================

def test_agent_max_steps_exceeded_drains_tools_without_execution(
    agent_registry: ToolRegistry,
) -> None:
    """Verify that when step budget is reached, tool calls are NOT executed but drained with step limit notices."""
    settings = Settings(max_agent_steps=2)

    tc1 = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "1.txt"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "2.txt"}))

    provider = MockLLMProvider(
        settings,
        responses=[
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),  # Step 1
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),  # Step 2 (budget exhausted)
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=settings)

    result = agent.run("Infinite loop task")

    assert result.status == AgentStatus.MAX_STEPS_EXCEEDED
    assert result.steps_executed == 2
    assert "maximum execution steps (2)" in (result.error_message or "").lower()

    # Tool c1 ran on step 1
    assert result.tool_executions[0].tool_call_id == "c1"
    assert result.tool_executions[0].is_error is False

    # Tool c2 on step 2 was NEVER executed
    assert result.tool_executions[1].tool_call_id == "c2"
    assert result.tool_executions[1].execution_started is False
    assert result.tool_executions[1].executed is False
    assert result.tool_executions[1].is_error is None
    assert "Maximum agent step limit" in result.tool_executions[1].output
    assert result.tool_executions[1].approved is None  # Unambiguous: not evaluated

    # Invariant check: Context has 0 pending tool calls and ends with Role.ASSISTANT
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT
    assert "Maximum execution steps" in context.get_last_message().content


# ===========================================================================
# 3. Tool Approval Policy & Fail-Closed Behavior
# ===========================================================================

def test_safe_tools_execute_without_approval(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify list_directory and read_file do not require approval."""
    tc = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "data.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    # No approval callback provided
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Read file")

    assert result.status == AgentStatus.COMPLETED
    assert result.tool_executions[0].approved is None
    assert result.tool_executions[0].output == "contents of data.txt"


def test_protected_tools_deny_by_default_without_callback(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify write_file and run_command are denied by default when approval_callback is None."""
    tc = ToolCall(
        id="c1",
        function=FunctionCall(name="write_file", arguments={"path": "out.txt", "content": "secret"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Understood.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Write file")

    assert result.status == AgentStatus.COMPLETED
    rec = result.tool_executions[0]
    assert rec.approved is None
    assert rec.is_error is True
    assert "denied" in rec.output
    assert "no approval callback is configured" in rec.output


def test_approval_callback_grants_and_denies(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify approval callback can explicitly grant or deny protected tools."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="write_file", arguments={"path": "a.txt", "content": "1"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="run_command", arguments={"command": "rm -rf"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Handled.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()

    def my_approval(req: ToolApprovalRequest) -> bool:
        return req.tool_name == "write_file"  # Approve write, deny command

    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=my_approval,
    )

    result = agent.run("Run tasks")

    assert result.status == AgentStatus.COMPLETED
    assert result.tool_executions[0].approved is True
    assert result.tool_executions[0].output == "wrote 1 bytes to a.txt"
    assert result.tool_executions[1].approved is False
    assert "denied by approval policy or user" in result.tool_executions[1].output


def test_approval_callback_exception_fails_closed(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify that an exception raised by the approval callback fails closed and denies execution."""
    tc = ToolCall(id="c1", function=FunctionCall(name="run_command", arguments={"command": "ls"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Okay.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()

    def buggy_approval(req: ToolApprovalRequest) -> bool:
        raise RuntimeError("Prompt UI crashed")

    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=buggy_approval,
    )

    result = agent.run("Run command")

    assert result.status == AgentStatus.COMPLETED
    assert result.tool_executions[0].approved is None
    assert result.tool_executions[0].execution_started is False
    assert result.tool_executions[0].executed is False
    assert result.tool_executions[0].is_error is True
    assert "approval callback raised exception: Prompt UI crashed" in result.tool_executions[0].output


# ===========================================================================
# 4. FinishReason Contract Validation Matrix
# ===========================================================================

def test_finish_reason_stop_with_content_completes(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    resp = GenerationResponse(content="Direct answer", finish_reason=FinishReason.STOP)
    agent = Agent(MockLLMProvider(agent_settings, [resp]), ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.COMPLETED
    assert res.final_response == "Direct answer"


def test_finish_reason_stop_with_tools_executes(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify STOP with valid tool calls is supported and processed as tool round."""
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "ok"}))
    provider = MockLLMProvider(
        agent_settings,
        [
            GenerationResponse(content="Using tool", tool_calls=[tc], finish_reason=FinishReason.STOP),
            GenerationResponse(content="Done", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.COMPLETED
    assert len(res.tool_executions) == 1


def test_finish_reason_tool_calls_without_tools_fails(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify TOOL_CALLS with no tool calls exhausts bounded malformed retries and fails cleanly."""
    resp = GenerationResponse(content="I want tools", tool_calls=[], finish_reason=FinishReason.TOOL_CALLS)
    agent = Agent(MockLLMProvider(agent_settings, [resp] * 3), ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.ERROR
    assert "returned no tool calls" in (res.error_message or "")


def test_finish_reason_length_with_text_fails_and_not_completed(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify repeated LENGTH truncation exhausts bounded retries as ERROR and never completes."""
    resp = GenerationResponse(content="Truncated text...", finish_reason=FinishReason.LENGTH)
    agent = Agent(MockLLMProvider(agent_settings, [resp] * 3), ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.ERROR
    assert "truncated" in (res.error_message or "")


def test_finish_reason_length_with_tools_fails(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "ok"}))
    resp = GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.LENGTH)
    agent = Agent(MockLLMProvider(agent_settings, [resp] * 3), ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.ERROR
    assert "truncated" in (res.error_message or "")
    assert res.tool_executions == []  # Truncated tool calls must NEVER execute


def test_finish_reason_error_fails(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    resp = GenerationResponse(content="Something failed", finish_reason=FinishReason.ERROR)
    agent = Agent(MockLLMProvider(agent_settings, [resp]), ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.ERROR
    assert "finish_reason=ERROR" in (res.error_message or "")


def test_finish_reason_empty_content_and_no_tools_fails(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    resp = GenerationResponse(content="", tool_calls=[], finish_reason=FinishReason.STOP)
    agent = Agent(MockLLMProvider(agent_settings, [resp] * 3), ConversationContext(), agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.ERROR
    assert "empty response" in (res.error_message or "")


def test_content_and_tools_together_preserves_content(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify when both thought content and tool calls are returned, content is preserved in context."""
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "ok"}))
    context = ConversationContext()
    provider = MockLLMProvider(
        agent_settings,
        [
            GenerationResponse(
                content="I am thinking about using echo.",
                tool_calls=[tc],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(content="Finished.", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, context, agent_registry, agent_settings)
    res = agent.run("task")
    assert res.status == AgentStatus.COMPLETED

    messages = context.get_messages()
    assistant_tool_msg = messages[1]
    assert assistant_tool_msg.role == Role.ASSISTANT
    assert assistant_tool_msg.content == "I am thinking about using echo."
    assert len(assistant_tool_msg.tool_calls or []) == 1


# ===========================================================================
# 5. Tool-Call ID Normalization & Collision Safety
# ===========================================================================

def test_normalize_tool_call_ids_preserves_valid_unique(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    tc1 = ToolCall(id="call_alpha", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="call_beta", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))
    agent = Agent(MockLLMProvider(agent_settings), ConversationContext(), agent_registry, agent_settings)

    normalized = agent._normalize_tool_calls([tc1, tc2])
    assert normalized[0].id == "call_alpha"
    assert normalized[1].id == "call_beta"


def test_normalize_tool_call_ids_replaces_duplicates(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    tc1 = ToolCall(id="call_same", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="call_same", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))
    agent = Agent(MockLLMProvider(agent_settings), ConversationContext(), agent_registry, agent_settings)

    normalized = agent._normalize_tool_calls([tc1, tc2])
    assert normalized[0].id == "call_same"
    assert normalized[1].id != "call_same"
    assert normalized[1].id.startswith("call_")
    assert len({tc.id for tc in normalized}) == 2


def test_normalize_tool_call_ids_replaces_blank_and_none(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    tc1 = ToolCall(id=None, function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="   ", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))
    agent = Agent(MockLLMProvider(agent_settings), ConversationContext(), agent_registry, agent_settings)

    normalized = agent._normalize_tool_calls([tc1, tc2])
    assert normalized[0].id is not None and normalized[0].id.startswith("call_")
    assert normalized[1].id is not None and normalized[1].id.startswith("call_")
    assert normalized[0].id != normalized[1].id


def test_normalize_tool_call_ids_reserves_later_valid_ids(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify deterministic reservation prevents generated ID from colliding with a valid ID appearing later."""
    # tc1 has no ID; tc2 has valid ID "call_reserved12"
    tc1 = ToolCall(id=None, function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="call_reserved12", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))

    agent = Agent(MockLLMProvider(agent_settings), ConversationContext(), agent_registry, agent_settings)

    # Mock uuid4 to first generate candidate matching tc2 ("call_reserved12"), then a unique one
    candidates = ["reserved12345", "uniquekey1234"]

    def mock_uuid4():
        class MockUUID:
            hex = candidates.pop(0)
        return MockUUID()

    monkeypatch.setattr(uuid, "uuid4", mock_uuid4)

    # First candidate generates "call_reserved12" (matches reserved_ids from tc2!).
    # It must be rejected, and next candidate "call_uniquekey1" accepted.
    normalized = agent._normalize_tool_calls([tc1, tc2])

    assert normalized[0].id == "call_uniquekey1"
    assert normalized[1].id == "call_reserved12"
    assert len({tc.id for tc in normalized}) == 2


# ===========================================================================
# 6. Global Cancellation & Context Integrity Across All Stages
# ===========================================================================

def test_cancellation_during_generation(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify KeyboardInterrupt during generation cancels agent cleanly and closes turn."""
    context = ConversationContext()
    provider = MockLLMProvider(agent_settings, responses=[KeyboardInterrupt()])
    agent = Agent(provider, context, agent_registry, agent_settings)

    result = agent.run("Generate task")

    assert result.status == AgentStatus.CANCELLED
    assert "cancelled by user" in (result.error_message or "")
    assert context.get_last_message().role == Role.ASSISTANT
    assert "Task cancelled by user" in context.get_last_message().content

    # Reusability check: next user message succeeds immediately
    msg = context.add_user_message("Next prompt")
    assert msg.role == Role.USER


def test_cancellation_during_approval(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify KeyboardInterrupt during approval prompt cancels and drains tools."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="run_command", arguments={"command": "ls"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "a.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()

    def cancel_approval(req: ToolApprovalRequest) -> bool:
        raise KeyboardInterrupt()

    agent = Agent(provider, context, agent_registry, agent_settings, approval_callback=cancel_approval)
    result = agent.run("Task")

    assert result.status == AgentStatus.CANCELLED
    # All tool calls must be drained in context
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT
    assert "cancelled" in context.get_last_message().content

    # Context reusable
    assert context.add_user_message("Next").role == Role.USER


def test_cancellation_during_tool_execution(agent_settings: Settings) -> None:
    """Verify KeyboardInterrupt while a tool executes cancels remaining tools and closes turn."""
    class InterruptingTool(BaseTool):
        name = "interrupt_tool"
        description = "Raises KeyboardInterrupt"
        args_schema = EchoArgs

        def execute(self, message: str) -> str:
            raise KeyboardInterrupt()

    reg = ToolRegistry()
    reg.register(InterruptingTool())
    reg.register(EchoTool())

    tc1 = ToolCall(id="c1", function=FunctionCall(name="interrupt_tool", arguments={"message": "hi"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="echo_tool", arguments={"message": "there"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, reg, agent_settings)

    result = agent.run("Task")

    assert result.status == AgentStatus.CANCELLED
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT
    assert context.add_user_message("Next prompt").role == Role.USER


def test_cancellation_during_request_prep(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify KeyboardInterrupt during request preparation outside generate() is cleanly handled."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    def failing_to_gen_request(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt()

    monkeypatch.setattr(context, "to_generation_request", failing_to_gen_request)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    assert context.get_last_message().role == Role.ASSISTANT
    assert context.add_user_message("Next").role == Role.USER


def test_system_exit_propagates_immediately(agent_settings: Settings, agent_registry: ToolRegistry) -> None:
    """Verify SystemExit is never swallowed."""
    provider = MockLLMProvider(agent_settings, responses=[SystemExit(1)])
    agent = Agent(provider, ConversationContext(), agent_registry, agent_settings)

    with pytest.raises(SystemExit):
        agent.run("Task")


# ===========================================================================
# 7. Terminal Closure Idempotence & Boundary Integrity
# ===========================================================================

def test_terminal_closure_idempotent_after_completed_turn(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify terminal assistant message is appended exactly once and idempotent."""
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(content="Final answer", finish_reason=FinishReason.STOP)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    result = agent.run("Task")
    assert result.status == AgentStatus.COMPLETED

    # Calling close_turn_if_needed again does not duplicate assistant message
    agent._close_turn_if_needed("Duplicate attempt")
    messages = context.get_messages()
    assert len(messages) == 2
    assert messages[1].content == "Final answer"


def test_interruption_after_completed_turn_preserves_completed_status(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify if interrupt occurs right after terminal message commit, COMPLETED status is preserved."""
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(content="Success", finish_reason=FinishReason.STOP)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_assistant = context.add_assistant_message

    def add_assistant_then_interrupt(content: Optional[str] = None, tool_calls: Optional[List[ToolCall]] = None) -> Message:
        msg = orig_add_assistant(content=content, tool_calls=tool_calls)
        if content == "Success":
            raise KeyboardInterrupt()
        return msg

    monkeypatch.setattr(context, "add_assistant_message", add_assistant_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == "Success"
    assert context.get_last_message().content == "Success"


def test_interruption_at_tool_result_commit_boundary_reconciles(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if an interrupt happens right after add_tool_result succeeds, cleanup does not duplicate result."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result
    called_once = False

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        nonlocal called_once
        res = orig_add_tool(*args, **kwargs)
        if not called_once:
            called_once = True
            raise KeyboardInterrupt()
        return res

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED

    # Check context messages: must have TOOL c1 once, TOOL c2 once, and closing ASSISTANT
    messages = context.get_messages()
    tool_messages = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_messages) == 2
    assert tool_messages[0].tool_call_id == "c1"
    assert tool_messages[1].tool_call_id == "c2"
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True


# ===========================================================================
# 8. Unexpected Controller Exception & Cleanup Failure
# ===========================================================================

def test_unexpected_controller_exception_propagates_agent_execution_error(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unhandled controller programming bugs propagate as AgentExecutionError with cause."""
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    def crashing_approval(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("Simulated programming bug in controller")

    # Force error at controller level
    monkeypatch.setattr(agent, "_request_approval", crashing_approval)

    with pytest.raises(AgentExecutionError) as exc_info:
        agent.run("Task")

    assert "Unexpected agent error" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, TypeError)
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT


def test_original_exception_preserved_when_cleanup_also_fails(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if cleanup also fails, original exception is preserved as __cause__."""
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    def crashing_approval(*args: Any, **kwargs: Any) -> Any:
        raise TypeError("Original bug")

    def crashing_drain(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("Cleanup failure")

    monkeypatch.setattr(agent, "_request_approval", crashing_approval)
    monkeypatch.setattr(agent, "_drain_unresolved_calls", crashing_drain)

    with pytest.raises(AgentExecutionError) as exc_info:
        agent.run("Task")

    assert isinstance(exc_info.value.__cause__, TypeError)
    assert "Original bug" in str(exc_info.value)
    assert "cleanup encountered errors" in str(exc_info.value)


# ===========================================================================
# 9. Review Regression Tests (Interruption Boundaries & State Reconciliation)
# ===========================================================================

def test_interruption_immediately_after_assistant_tool_call_commitment(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify context-grounded recovery drains tool calls even if interrupted right after assistant tool-call commit."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_assistant = context.add_assistant_message

    def add_assistant_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        msg = orig_add_assistant(*args, **kwargs)
        if kwargs.get("tool_calls"):
            raise KeyboardInterrupt("Interrupt right after tool calls committed")
        return msg

    monkeypatch.setattr(context, "add_assistant_message", add_assistant_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    # Context-grounded recovery must drain both c1 and c2
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT
    assert "cancelled" in context.get_last_message().content


def test_interruption_after_tool_result_committed_before_unresolved_removal(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if interrupted after a tool result commit, actual output is preserved without duplicate."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "a.txt"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "b.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result
    called_for_c1 = False

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        nonlocal called_for_c1
        res = orig_add_tool(*args, **kwargs)
        if kwargs.get("tool_call_id") == "c1" and not called_for_c1:
            called_for_c1 = True
            raise KeyboardInterrupt("Interrupt right after c1 committed")
        return res

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED

    # Check execution records: exactly one for c1 and one for c2
    recs = {r.tool_call_id: r for r in result.tool_executions}
    assert len(recs) == 2
    assert recs["c1"].output == "contents of a.txt"
    assert recs["c1"].is_error is False
    assert recs["c2"].execution_started is False
    assert recs["c2"].executed is False
    assert recs["c2"].is_error is None
    assert "Execution cancelled" in recs["c2"].output


def test_actual_execution_output_preserved_during_reconciliation(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify reconciliation preserves real output and does not overwrite it with drain message."""
    tc = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "important.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        raise KeyboardInterrupt()

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    rec = result.tool_executions[0]
    assert rec.output == "contents of important.txt"
    assert rec.is_error is False
    assert rec.tool_name == "read_file"


def test_no_duplicate_or_misleading_execution_records(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify exactly one accurate record per committed tool result across normal execution."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "2.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, ConversationContext(), agent_registry, agent_settings)
    result = agent.run("Task")

    ids = [r.tool_call_id for r in result.tool_executions]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert ids == ["c1", "c2"]


def test_provider_error_preserved_if_interrupted_after_terminal_message_commitment(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ERROR status is preserved if interrupt occurs right after terminal error message commitment."""
    provider = MockLLMProvider(
        agent_settings,
        responses=[ProviderConnectionError("Connection dropped")],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_assistant = context.add_assistant_message

    def add_assistant_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        msg = orig_add_assistant(*args, **kwargs)
        raise KeyboardInterrupt()

    monkeypatch.setattr(context, "add_assistant_message", add_assistant_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.ERROR
    assert "Connection dropped" in (result.error_message or "")


def test_max_steps_exceeded_preserved_if_interrupted_after_terminal_message_commitment(
    agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MAX_STEPS_EXCEEDED status is preserved if interrupt occurs right after terminal message commitment."""
    settings = Settings(max_agent_steps=1)
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    provider = MockLLMProvider(
        settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, settings)

    orig_add_assistant = context.add_assistant_message

    def add_assistant_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        msg = orig_add_assistant(*args, **kwargs)
        if "Maximum execution steps" in (msg.content or ""):
            raise KeyboardInterrupt()
        return msg

    monkeypatch.setattr(context, "add_assistant_message", add_assistant_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.MAX_STEPS_EXCEEDED
    assert "maximum execution steps" in (result.error_message or "").lower()


def test_safe_tool_execution_records_use_approved_none(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify safe tools (read_file, list_directory, echo_tool) record approved=None."""
    tc = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "test.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, ConversationContext(), agent_registry, agent_settings)
    result = agent.run("Task")

    assert result.tool_executions[0].approved is None


def test_terminal_closure_attempted_even_when_draining_fails(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify terminal assistant message is still appended even if draining raises an exception."""
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    def failing_drain(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated drain failure")

    monkeypatch.setattr(agent, "_drain_unresolved_calls", failing_drain)

    # Interrupt during execution
    monkeypatch.setattr(agent_registry, "execute", lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    assert "Simulated drain failure" in (result.error_message or "")
    # Terminal closure was still attempted and recorded in cleanup diagnostics
    assert "Cannot add assistant message" in (result.error_message or "") or context.get_last_message().role == Role.ASSISTANT


def test_original_exception_remains_cause_when_cleanup_fails(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that original exception is preserved as __cause__ when cleanup also fails."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    def failing_prep(*args: Any, **kwargs: Any) -> Any:
        raise ZeroDivisionError("Original division by zero error")

    def failing_closure(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Closure failed")

    monkeypatch.setattr(context, "to_generation_request", failing_prep)
    monkeypatch.setattr(agent, "_close_turn_if_needed", failing_closure)

    with pytest.raises(AgentExecutionError) as exc_info:
        agent.run("Task")

    assert isinstance(exc_info.value.__cause__, ZeroDivisionError)
    assert "Original division by zero error" in str(exc_info.value)
    assert "cleanup encountered errors" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Phase 3.5.2 Final Correction Regression & Fault-Injection Tests
# ---------------------------------------------------------------------------


def test_successful_tool_result_committed_immediately_before_interruption(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify successful TOOL result committed before interruption is preserved and not replaced by drain message."""
    tc = ToolCall(id="c_success", function=FunctionCall(name="read_file", arguments={"path": "success.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        raise KeyboardInterrupt("Interrupt right after successful commit")

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "c_success"
    assert rec.tool_name == "read_file"
    assert rec.output == "contents of success.txt"
    assert rec.is_error is False
    assert "Execution cancelled" not in rec.output


def test_failed_tool_result_committed_immediately_before_interruption(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify failed TOOL result committed before interruption is preserved with error info intact."""
    tc = ToolCall(id="c_fail", function=FunctionCall(name="echo_tool", arguments={"message": "fail"}))
    monkeypatch.setattr(agent_registry, "execute", lambda *args, **kwargs: (_ for _ in ()).throw(ToolError("disk error")))

    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        raise KeyboardInterrupt("Interrupt right after failed tool result commit")

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "c_fail"
    assert rec.tool_name == "echo_tool"
    assert rec.is_error is True
    assert "disk error" in rec.output
    assert "Execution cancelled" not in rec.output


def test_pending_unexecuted_tool_call_drained_during_cancellation(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pending unexecuted tool calls are drained with cancellation record while earlier completed calls are preserved."""
    tc1 = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "first.txt"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="read_file", arguments={"path": "second.txt"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result
    c1_done = False

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        nonlocal c1_done
        res = orig_add_tool(*args, **kwargs)
        if kwargs.get("tool_call_id") == "c1":
            c1_done = True
            raise KeyboardInterrupt("Interrupt after c1 committed but before c2")
        return res

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    recs = {r.tool_call_id: r for r in result.tool_executions}
    assert len(recs) == 2
    # c1 was executed
    assert recs["c1"].output == "contents of first.txt"
    assert recs["c1"].is_error is False
    # c2 was unexecuted and drained
    assert recs["c2"].execution_started is False
    assert recs["c2"].executed is False
    assert recs["c2"].is_error is None
    assert "Execution cancelled" in recs["c2"].output
    # context is closed
    assert context.get_last_message().role == Role.ASSISTANT
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True


def test_no_duplicate_or_inaccurate_audit_records_after_reconciliation(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify _reconcile_records cannot be bypassed by an inaccurate record created earlier and produces no duplicates."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    context.add_user_message("Task")
    tc = ToolCall(id="c1", function=FunctionCall(name="read_file", arguments={"path": "real.txt"}))
    context.add_assistant_message(content="Calling tool", tool_calls=[tc])
    context.add_tool_result(tool_name="read_file", content="real content of file", tool_call_id="c1")

    # Inaccurate record placed in tool_records (e.g. simulated premature drain record)
    inaccurate_record = ToolExecutionRecord(
        step=1,
        tool_name="read_file",
        tool_call_id="c1",
        arguments={"path": "real.txt"},
        output="Execution halted",
        is_error=True,
        approved=None,
    )
    records = [inaccurate_record]
    turn_info = {"c1": {"call": tc, "approved": None, "executed": True}}

    agent._reconcile_records(records, step=1, turn_call_info=turn_info)

    # Must have exactly 1 record, updated in-place with true content
    assert len(records) == 1
    assert records[0].tool_call_id == "c1"
    assert records[0].output == "real content of file"
    assert records[0].is_error is False


def test_fault_injection_interrupt_after_terminal_result_prep_before_message_commitment(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify intended status is preserved and terminal closure completed if interrupted before terminal message commitment."""
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(content="Final successful answer", finish_reason=FinishReason.STOP)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_close = agent._close_turn_if_needed
    interrupted = False

    def close_then_interrupt(*args: Any, **kwargs: Any) -> None:
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt("Interrupt before terminal message commitment")
        orig_close(*args, **kwargs)

    monkeypatch.setattr(agent, "_close_turn_if_needed", close_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == "Final successful answer"
    assert context.get_last_message().role == Role.ASSISTANT
    assert context.get_last_message().content == "Final successful answer"


def test_fault_injection_interrupt_during_max_steps_draining(
    agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MAX_STEPS_EXCEEDED preserved and pending calls drained even if interrupted during draining."""
    settings = Settings(max_agent_steps=1)
    tc1 = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    tc2 = ToolCall(id="c2", function=FunctionCall(name="echo_tool", arguments={"message": "2"}))
    provider = MockLLMProvider(
        settings,
        responses=[GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, settings)

    orig_add_tool = context.add_tool_result
    interrupted = False

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        nonlocal interrupted
        res = orig_add_tool(*args, **kwargs)
        if kwargs.get("tool_call_id") == "c1" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("Interrupt during draining c1")
        return res

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.MAX_STEPS_EXCEEDED
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT
    recs = {r.tool_call_id: r for r in result.tool_executions}
    assert len(recs) == 2
    assert "Execution halted" in recs["c1"].output
    assert "Execution halted" in recs["c2"].output


def test_fault_injection_interrupt_immediately_after_terminal_message_commitment(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if interrupt occurs immediately after terminal message commitment, no duplicate message is added."""
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(content="Final response text", finish_reason=FinishReason.STOP)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_assistant = context.add_assistant_message
    interrupted = False

    def add_assistant_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        nonlocal interrupted
        msg = orig_add_assistant(*args, **kwargs)
        if msg.content == "Final response text" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("Interrupt immediately after terminal message commitment")
        return msg

    monkeypatch.setattr(context, "add_assistant_message", add_assistant_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == "Final response text"

    # Verify no duplicate terminal messages in history
    assistant_msgs = [m for m in context.get_messages() if m.role == Role.ASSISTANT]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].content == "Final response text"


def test_fault_injection_cleanup_when_another_cleanup_fails(
    agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify intended status is preserved and cleanup errors are exposed when multiple cleanup steps fail."""
    settings = Settings(max_agent_steps=1)
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "1"}))
    provider = MockLLMProvider(
        settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, settings)

    def failing_drain(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Drain failure error")

    def failing_closure(*args: Any, **kwargs: Any) -> Any:
        raise OSError("Closure failure error")

    monkeypatch.setattr(agent, "_drain_unresolved_calls", failing_drain)
    monkeypatch.setattr(agent, "_close_turn_if_needed", failing_closure)

    result = agent.run("Task")
    assert result.status == AgentStatus.MAX_STEPS_EXCEEDED
    assert result.error_message is not None
    assert "Drain failure error" in result.error_message
    assert "Closure failure error" in result.error_message
    assert "cleanup encountered errors" in result.error_message.lower()


# ---------------------------------------------------------------------------
# Phase 3.5.2 Audit Metadata and Recovery Hardening Tests
# ---------------------------------------------------------------------------


def test_successful_tool_returning_error_prefix_is_not_error(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a successful tool returning content starting with 'Error:' is recorded with is_error=False."""
    monkeypatch.setattr(
        agent_registry,
        "execute",
        lambda *args, **kwargs: "Error: syntax error on line 42 (log line)",
    )
    tc = ToolCall(
        id="c1",
        function=FunctionCall(name="echo_tool", arguments={"message": "check log"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done analyzing log", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, ConversationContext(), agent_registry, agent_settings)
    result = agent.run("Task")

    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.output == "Error: syntax error on line 42 (log line)"
    assert rec.is_error is False


def test_failed_tool_without_error_prefix_is_error(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a failed tool returning ordinary message without 'Error:' prefix is recorded with is_error=True."""
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "fail"}))
    monkeypatch.setattr(
        agent_registry,
        "execute",
        lambda *args, **kwargs: (_ for _ in ()).throw(ToolError("Disk quota exceeded - operation rejected")),
    )

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Handled error", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, ConversationContext(), agent_registry, agent_settings)
    result = agent.run("Task")

    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.is_error is True
    assert "Disk quota exceeded" in rec.output


def test_reconciliation_corrects_is_error_unconditionally(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify _reconcile_records updates is_error independently even when output string matches."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    context.add_user_message("Task")
    tc = ToolCall(id="c1", function=FunctionCall(name="echo_tool", arguments={"message": "same"}))
    context.add_assistant_message(content="Calling", tool_calls=[tc])
    context.add_tool_result(tool_name="echo_tool", content="identical output", tool_call_id="c1")

    # Inaccurate record has matching output "identical output", but inaccurate is_error=True
    record = ToolExecutionRecord(
        step=1,
        tool_name="echo_tool",
        tool_call_id="c1",
        arguments={"message": "same"},
        output="identical output",
        is_error=True,
        approved=None,
    )
    records = [record]
    turn_info = {"c1": {"call": tc, "approved": None, "executed": True, "is_error": False}}

    agent._reconcile_records(records, step=1, turn_call_info=turn_info)

    # Output was identical, but is_error must be unconditionally corrected to False!
    assert len(records) == 1
    assert records[0].output == "identical output"
    assert records[0].is_error is False


def test_committed_tool_result_retains_actual_error_metadata_after_interruption(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify committed tool result retains its true is_error status (False for success) when interrupted."""
    monkeypatch.setattr(
        agent_registry,
        "execute",
        lambda *args, **kwargs: "Error: 404 Not Found in logs",
    )
    tc = ToolCall(
        id="c1",
        function=FunctionCall(name="echo_tool", arguments={"message": "check"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        raise KeyboardInterrupt("Interrupt right after echo_tool committed")

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.output == "Error: 404 Not Found in logs"
    assert rec.is_error is False


def test_interruption_during_unexpected_exception_cleanup_hardened(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify KeyboardInterrupt during unexpected exception cleanup does not escape and follows recovery policy."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    def failing_prep(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Unexpected controller internal error")

    monkeypatch.setattr(context, "to_generation_request", failing_prep)

    def interrupt_during_drain(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt("Interrupt during unexpected exception cleanup")

    monkeypatch.setattr(agent, "_drain_unresolved_calls", interrupt_during_drain)

    with pytest.raises(AgentExecutionError) as exc_info:
        agent.run("Task")

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "Unexpected controller internal error" in str(exc_info.value)
    assert "cleanup encountered errors" in str(exc_info.value)
    assert "Interrupt during unexpected exception cleanup" in str(exc_info.value)


def test_system_exit_propagates_during_cleanup(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SystemExit during cleanup is never intercepted and propagates immediately."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    def failing_prep(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Internal crash")

    monkeypatch.setattr(context, "to_generation_request", failing_prep)

    def exit_during_cleanup(*args: Any, **kwargs: Any) -> Any:
        raise SystemExit(42)

    monkeypatch.setattr(agent, "_drain_unresolved_calls", exit_during_cleanup)

    with pytest.raises(SystemExit) as exc_info:
        agent.run("Task")

    assert exc_info.value.code == 42


# ===========================================================================
# 11. Run-Scoping, Nullable Error State, and Clean Reconciliation Audit Tests
# ===========================================================================

def test_reuse_agent_context_multiple_runs_no_tool_records_leak(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that multiple runs reusing the same Agent and Context do not leak tool execution records."""
    tc1 = ToolCall(id="call_run1", function=FunctionCall(name="echo_tool", arguments={"message": "run 1"}))
    tc2 = ToolCall(id="call_run2", function=FunctionCall(name="echo_tool", arguments={"message": "run 2"}))
    tc3 = ToolCall(id="call_run3", function=FunctionCall(name="echo_tool", arguments={"message": "run 3"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            # Run 1: 1 tool call -> done
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done run 1", finish_reason=FinishReason.STOP),
            # Run 2: 1 tool call -> done
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done run 2", finish_reason=FinishReason.STOP),
            # Run 3: 1 tool call -> interrupted after tool result committed
            GenerationResponse(tool_calls=[tc3], finish_reason=FinishReason.TOOL_CALLS),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    # First run
    res1 = agent.run("Task 1")
    assert res1.status == AgentStatus.COMPLETED
    assert len(res1.tool_executions) == 1
    assert res1.tool_executions[0].tool_call_id == "call_run1"

    # Second run reusing same agent and context
    res2 = agent.run("Task 2")
    assert res2.status == AgentStatus.COMPLETED
    assert len(res2.tool_executions) == 1
    assert res2.tool_executions[0].tool_call_id == "call_run2"

    # Third run: interrupted after committing tool result
    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        if kwargs.get("tool_call_id") == "call_run3" or (len(args) >= 3 and args[2] == "call_run3"):
            raise KeyboardInterrupt("Interrupt in run 3")
        return res

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    res3 = agent.run("Task 3")
    assert res3.status == AgentStatus.CANCELLED
    # Strictly scoped to run 3 only! Historical tool executions from run 1 and run 2 do not leak.
    assert len(res3.tool_executions) == 1
    assert res3.tool_executions[0].tool_call_id == "call_run3"
    assert res3.tool_executions[0].output == "echo: run 3"


def test_tool_execution_record_three_state_is_error() -> None:
    """Verify ToolExecutionRecord supports three distinct is_error states: True, False, None."""
    rec_err = ToolExecutionRecord(step=1, tool_name="tool_a", output="failed", is_error=True)
    assert rec_err.is_error is True

    rec_ok = ToolExecutionRecord(step=1, tool_name="tool_b", output="success", is_error=False)
    assert rec_ok.is_error is False

    rec_unknown = ToolExecutionRecord(step=1, tool_name="tool_c", output="cancelled", is_error=None)
    assert rec_unknown.is_error is None

    rec_default = ToolExecutionRecord(step=1, tool_name="tool_d", output="default")
    assert rec_default.is_error is None


def test_reconciliation_synchronizes_empty_string_output(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify that reconciliation updates output unconditionally, even when actual output is empty string."""
    context = ConversationContext()
    context.add_user_message("Task")
    tc = ToolCall(id="call_empty", function=FunctionCall(name="echo_tool", arguments={}))
    context.add_assistant_message(content="Calling tool", tool_calls=[tc])
    context.add_tool_result(tool_name="echo_tool", content="", tool_call_id="call_empty")

    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    # An existing record had stale output
    stale_rec = ToolExecutionRecord(
        step=1,
        tool_name="echo_tool",
        tool_call_id="call_empty",
        arguments={},
        output="stale previous output",
        is_error=False,
    )
    records = [stale_rec]
    run_call_info = {
        "call_empty": {
            "call": tc,
            "approved": None,
            "executed": True,
            "is_error": False,
            "step": 1,
        }
    }

    agent._reconcile_records(records, step=1, run_call_info=run_call_info)

    assert len(records) == 1
    # Empty string must have replaced stale output
    assert records[0].output == ""


def test_interrupted_execution_remains_unknown(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test A: Verify that tool execution interrupted in flight preserves is_error=None, execution_started=True, executed=False."""
    tc = ToolCall(id="call_interrupt_a", function=FunctionCall(name="echo_tool", arguments={"message": "hi"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    execution_attempted = False

    def interrupt_exec(name: str, args: Dict[str, Any]) -> Any:
        nonlocal execution_attempted
        execution_attempted = True
        raise KeyboardInterrupt("Interrupt in flight")

    monkeypatch.setattr(agent_registry, "execute", interrupt_exec)

    result = agent.run("Task A")

    assert result.status == AgentStatus.CANCELLED
    assert execution_attempted is True
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "call_interrupt_a"
    assert rec.execution_started is True
    assert rec.executed is False
    assert rec.is_error is None
    assert rec.approved is None
    assert "Execution interrupted: Tool 'echo_tool' was initiated but interrupted" in rec.output

    # No duplicate TOOL result committed in context
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "call_interrupt_a"

    # Turn closes correctly with terminal assistant message
    assert context.get_last_message().role == Role.ASSISTANT
    assert context.get_last_message().tool_calls is None
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True


def test_cancellation_before_execution_records_not_started(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test B: Verify cancellation before tool execution begins records execution_started=False, executed=False, is_error=None."""
    tc = ToolCall(id="call_pre_cancel", function=FunctionCall(name="echo_tool", arguments={"message": "hi"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    invoked = False

    def tracker_exec(name: str, args: Dict[str, Any]) -> Any:
        nonlocal invoked
        invoked = True
        return "ran"

    monkeypatch.setattr(agent_registry, "execute", tracker_exec)

    # Inject KeyboardInterrupt before tool execution begins
    def cancel_before_exec(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt("User abort before execution")

    monkeypatch.setattr(agent, "_request_approval", cancel_before_exec)

    result = agent.run("Task B")

    assert result.status == AgentStatus.CANCELLED
    assert invoked is False
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "call_pre_cancel"
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is None
    assert "Execution cancelled by user" in rec.output

    # The pending call is resolved
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT


def test_partial_side_effect_before_interruption_preserves_unknown(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test C: Verify tool that performed partial side effects before interruption preserves unknown outcome."""
    side_effects: List[str] = []

    class SideEffectTool(BaseTool):
        name = "side_effect_tool"
        description = "Mutates external state then gets interrupted"
        args_schema = EchoArgs

        def execute(self, message: str) -> str:
            side_effects.append(f"mutated: {message}")
            raise KeyboardInterrupt("Interrupted after partial mutation")

    reg = ToolRegistry()
    reg.register(SideEffectTool())

    tc = ToolCall(id="call_se", function=FunctionCall(name="side_effect_tool", arguments={"message": "state_1"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, reg, agent_settings)

    result = agent.run("Task C")

    assert result.status == AgentStatus.CANCELLED
    # Side effect indeed occurred
    assert side_effects == ["mutated: state_1"]
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    # Controller does not claim the side effect never occurred or definitely failed
    assert rec.execution_started is True
    assert rec.executed is False
    assert rec.is_error is None
    assert "initiated but interrupted before completion" in rec.output
    assert "side effects are unknown" in rec.output

    # Turn closes
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT


def test_successful_execution_remains_successful_when_interrupted_after_result_commit(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test D: Verify tool result committed immediately before interruption preserves output, is_error=False, and no duplicate records."""
    tc = ToolCall(id="call_success_d", function=FunctionCall(name="echo_tool", arguments={"message": "ok"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        raise KeyboardInterrupt("Interrupted immediately after result commitment")

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Task D")

    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "call_success_d"
    assert rec.output == "echo: ok"
    assert rec.is_error is False
    assert rec.execution_started is True
    assert rec.executed is True

    # No duplicate result or audit record
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "echo: ok"
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT


def test_known_tool_error_remains_known_error(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test E: Verify that a tool raising ToolError records execution_started=True, executed=True, is_error=True."""
    tc = ToolCall(id="call_tool_err_e", function=FunctionCall(name="echo_tool", arguments={"message": "bad"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Error noted.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()

    def error_exec(name: str, args: Dict[str, Any]) -> Any:
        raise ToolError("Disk read failure")

    monkeypatch.setattr(agent_registry, "execute", error_exec)

    agent = Agent(provider, context, agent_registry, agent_settings)
    result = agent.run("Task E")

    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "call_tool_err_e"
    assert rec.execution_started is True
    assert rec.executed is True
    assert rec.is_error is True
    assert "Error: Tool 'echo_tool' failed: Disk read failure" in rec.output
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True


def test_context_reuse_with_interrupted_and_successful_tasks(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test F: Reuse the same Agent and ConversationContext across tasks; verify no record or metadata leakage."""
    tc1 = ToolCall(id="c_task1", function=FunctionCall(name="echo_tool", arguments={"message": "first"}))
    tc2 = ToolCall(id="c_task2", function=FunctionCall(name="echo_tool", arguments={"message": "second"}))
    tc3 = ToolCall(id="c_task3", function=FunctionCall(name="echo_tool", arguments={"message": "third"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            # Task 1: succeeds
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Task 1 finished", finish_reason=FinishReason.STOP),
            # Task 2: interrupted in flight
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),
            # Task 3: succeeds
            GenerationResponse(tool_calls=[tc3], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Task 3 finished", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    # 1. Run Task 1
    res1 = agent.run("Run 1")
    assert res1.status == AgentStatus.COMPLETED
    assert len(res1.tool_executions) == 1
    assert res1.tool_executions[0].tool_call_id == "c_task1"
    assert res1.tool_executions[0].execution_started is True
    assert res1.tool_executions[0].executed is True
    assert res1.tool_executions[0].is_error is False

    # 2. Run Task 2 with interruption in flight
    orig_execute = agent_registry.execute

    def interrupt_on_task2(name: str, args: Dict[str, Any]) -> Any:
        if args.get("message") == "second":
            raise KeyboardInterrupt("Interrupting task 2 execution")
        return orig_execute(name, args)

    monkeypatch.setattr(agent_registry, "execute", interrupt_on_task2)

    res2 = agent.run("Run 2")
    assert res2.status == AgentStatus.CANCELLED
    # Strictly task 2 records
    assert len(res2.tool_executions) == 1
    assert res2.tool_executions[0].tool_call_id == "c_task2"
    assert res2.tool_executions[0].execution_started is True
    assert res2.tool_executions[0].executed is False
    assert res2.tool_executions[0].is_error is None

    # Restore execution for task 3
    monkeypatch.setattr(agent_registry, "execute", orig_execute)

    # 3. Run Task 3 reusing same agent and context
    res3 = agent.run("Run 3")
    assert res3.status == AgentStatus.COMPLETED
    # Strictly task 3 records
    assert len(res3.tool_executions) == 1
    assert res3.tool_executions[0].tool_call_id == "c_task3"
    assert res3.tool_executions[0].execution_started is True
    assert res3.tool_executions[0].executed is True
    assert res3.tool_executions[0].is_error is False

    # Turn closes cleanly
    assert agent._get_pending_tool_calls_from_context() == []
    assert agent._is_turn_closed() is True
    assert context.get_last_message().role == Role.ASSISTANT


def test_approval_callback_non_boolean_returns_approved_none(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify that approval callback returning non-boolean fails closed with approved=None."""
    tc = ToolCall(id="call_app", function=FunctionCall(name="write_file", arguments={"path": "f.txt", "content": "x"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()

    def bad_approval(req: ToolApprovalRequest) -> Any:
        return "yes"  # Non-boolean

    agent = Agent(provider, context, agent_registry, agent_settings, approval_callback=bad_approval)
    result = agent.run("Write")

    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.approved is None
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is True
    assert "approval callback returned non-boolean: 'yes'" in rec.output


# ===========================================================================
# 12. Global Tool-Call ID Uniqueness, Scoped Recovery & Lifecycle Contract Tests
# ===========================================================================

def test_model_reuses_tool_call_id_across_two_steps(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Test A: Model reuses tool-call ID 'c_same' across Step 1 and Step 2; second call gets a new unique ID and executes independently."""
    tc1 = ToolCall(id="c_same", function=FunctionCall(name="echo_tool", arguments={"message": "step 1"}))
    tc2 = ToolCall(id="c_same", function=FunctionCall(name="echo_tool", arguments={"message": "step 2"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="All steps complete", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    result = agent.run("Two step task")
    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 2
    rec1 = result.tool_executions[0]
    rec2 = result.tool_executions[1]

    assert rec1.tool_call_id == "c_same"
    assert rec1.output == "echo: step 1"
    assert rec2.tool_call_id != "c_same"  # Regenerated unique ID!
    assert rec2.output == "echo: step 2"
    assert rec1.tool_call_id != rec2.tool_call_id


def test_model_uses_id_existing_in_historical_messages(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Test B: Model returns an ID that was already used in a previous turn in conversation history; it is regenerated."""
    context = ConversationContext()
    # Populate historical turn in context
    context.add_user_message("Prior task")
    prior_tc = ToolCall(id="historical_id_123", function=FunctionCall(name="echo_tool", arguments={"message": "old"}))
    context.add_assistant_message(content="Calling old", tool_calls=[prior_tc])
    context.add_tool_result(tool_name="echo_tool", content="old output", tool_call_id="historical_id_123")
    context.add_assistant_message(content="Old completed")

    # New run uses the same historical ID
    new_tc = ToolCall(id="historical_id_123", function=FunctionCall(name="echo_tool", arguments={"message": "new"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[new_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done new", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, context, agent_registry, agent_settings)
    result = agent.run("New task")

    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id != "historical_id_123"  # Regenerated to avoid collision with history!
    assert rec.output == "echo: new"


def test_duplicate_ids_within_one_response_distinct_and_associated(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Test C: Model returns duplicate IDs within a single response; all receive distinct IDs and results match."""
    tc1 = ToolCall(id="dup_id", function=FunctionCall(name="echo_tool", arguments={"message": "first"}))
    tc2 = ToolCall(id="dup_id", function=FunctionCall(name="echo_tool", arguments={"message": "second"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Both done", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)
    result = agent.run("Duplicate ID task")

    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 2
    r1, r2 = result.tool_executions
    assert r1.tool_call_id == "dup_id"
    assert r2.tool_call_id != "dup_id"
    assert r1.tool_call_id != r2.tool_call_id
    assert r1.output == "echo: first"
    assert r2.output == "echo: second"


def test_historical_tool_result_cannot_satisfy_new_call(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test E: A historical TOOL result in context cannot satisfy a newly declared tool call even if ID was reused."""
    context = ConversationContext()
    # Historical turn
    context.add_user_message("Old")
    old_tc = ToolCall(id="shared_id", function=FunctionCall(name="echo_tool", arguments={"message": "old"}))
    context.add_assistant_message(content="Old asst", tool_calls=[old_tc])
    context.add_tool_result(tool_name="echo_tool", content="historical output", tool_call_id="shared_id")
    context.add_assistant_message(content="Old done")

    # Force normalization to keep "shared_id" to test defense-in-depth in _find_committed_tool_message
    new_tc = ToolCall(id="shared_id", function=FunctionCall(name="echo_tool", arguments={"message": "new"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[new_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(provider, context, agent_registry, agent_settings)
    monkeypatch.setattr(agent, "_normalize_tool_calls", lambda calls, *args, **kwargs: calls)

    executed_new = False
    orig_exec = agent_registry.execute

    def track_exec(name: str, args: Dict[str, Any]) -> Any:
        nonlocal executed_new
        executed_new = True
        return orig_exec(name, args)

    monkeypatch.setattr(agent_registry, "execute", track_exec)

    result = agent.run("New task")
    assert result.status == AgentStatus.COMPLETED
    assert executed_new is True  # The new tool call was NOT considered already fulfilled by history!
    assert len(result.tool_executions) == 1
    assert result.tool_executions[0].output == "echo: new"


def test_earlier_step_tool_result_cannot_satisfy_later_step_call(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test F: A tool result from Step 1 cannot satisfy a Step 2 tool call even if ID is identical."""
    tc1 = ToolCall(id="same_step_id", function=FunctionCall(name="echo_tool", arguments={"message": "step 1"}))
    tc2 = ToolCall(id="same_step_id", function=FunctionCall(name="echo_tool", arguments={"message": "step 2"}))

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="All done", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)
    # Bypass normalization to test defense-in-depth scoping in _find_committed_tool_message
    monkeypatch.setattr(agent, "_normalize_tool_calls", lambda calls, *args, **kwargs: calls)

    exec_count = 0
    orig_exec = agent_registry.execute

    def counting_exec(name: str, args: Dict[str, Any]) -> Any:
        nonlocal exec_count
        exec_count += 1
        return orig_exec(name, args)

    monkeypatch.setattr(agent_registry, "execute", counting_exec)

    result = agent.run("Two steps same ID")
    assert result.status == AgentStatus.COMPLETED
    assert exec_count == 2  # Step 2 was executed, not prematurely satisfied by Step 1 result!
    assert len(result.tool_executions) == 2
    assert result.tool_executions[0].output == "echo: step 1"
    assert result.tool_executions[1].output == "echo: step 2"


def test_successfully_committed_empty_string_recovered_without_duplication(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test G: Tool returning empty string "" committed immediately before interruption is recovered accurately without duplicate records."""
    tc = ToolCall(id="c_empty", function=FunctionCall(name="echo_tool", arguments={"message": "empty"}))
    provider = MockLLMProvider(
        agent_settings,
        responses=[GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS)],
    )
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    # Tool returns empty string
    monkeypatch.setattr(agent_registry, "execute", lambda name, args: "")

    orig_add_tool = context.add_tool_result

    def add_tool_then_interrupt(*args: Any, **kwargs: Any) -> Message:
        res = orig_add_tool(*args, **kwargs)
        raise KeyboardInterrupt("Interrupt right after empty result committed")

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_interrupt)

    result = agent.run("Empty string task")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "c_empty"
    assert rec.output == ""
    assert rec.is_error is False
    assert rec.execution_started is True
    assert rec.executed is True

    # Context has exactly 1 tool message with content ""
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == ""


def test_lifecycle_contract_explicit_approval_denial(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Test J: Explicit approval denial records execution_started=False, executed=False, is_error=True."""
    tc = ToolCall(id="c_denied", function=FunctionCall(name="write_file", arguments={"path": "a.txt", "content": "x"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
        GenerationResponse(content="Handled", finish_reason=FinishReason.STOP),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings, approval_callback=lambda req: False)
    result = agent.run("Task J")
    rec = result.tool_executions[0]
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is True
    assert rec.approved is False


def test_lifecycle_contract_cancellation_before_execution(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test H: Cancellation before execution records execution_started=False, executed=False, is_error=None."""
    tc = ToolCall(id="c_canc_pre", function=FunctionCall(name="echo_tool", arguments={"message": "h"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)
    monkeypatch.setattr(agent, "_request_approval", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("Pre-cancel")))
    result = agent.run("Task H")
    rec = result.tool_executions[0]
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is None


def test_lifecycle_contract_max_steps_exhaustion_before_execution(
    agent_registry: ToolRegistry
) -> None:
    """Test I: Maximum-step exhaustion before execution records execution_started=False, executed=False, is_error=None."""
    settings = Settings(max_agent_steps=1)
    tc = ToolCall(id="c_step_ex", function=FunctionCall(name="echo_tool", arguments={"message": "i"}))
    provider = MockLLMProvider(settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, settings)
    result = agent.run("Task I")
    rec = result.tool_executions[0]
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is None


def test_lifecycle_contract_started_interrupted_before_result_commitment(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test K: Started, interrupted before result commitment preserves execution_started=True, executed=False, is_error=None."""
    tc = ToolCall(id="c_started_int", function=FunctionCall(name="echo_tool", arguments={"message": "k"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)
    monkeypatch.setattr(agent_registry, "execute", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("Mid-exec")))
    result = agent.run("Task K")
    rec = result.tool_executions[0]
    assert rec.execution_started is True
    assert rec.executed is False
    assert rec.is_error is None


def test_lifecycle_contract_completed_successfully(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Test L: Completed successfully records execution_started=True, executed=True, is_error=False."""
    tc = ToolCall(id="c_success", function=FunctionCall(name="echo_tool", arguments={"message": "l"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
        GenerationResponse(content="Done L", finish_reason=FinishReason.STOP),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)
    result = agent.run("Task L")
    rec = result.tool_executions[0]
    assert rec.execution_started is True
    assert rec.executed is True
    assert rec.is_error is False


def test_lifecycle_contract_completed_with_known_tool_error(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test M: Completed with known ToolError records execution_started=True, executed=True, is_error=True."""
    tc = ToolCall(id="c_tool_err", function=FunctionCall(name="echo_tool", arguments={"message": "m"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
        GenerationResponse(content="Done M", finish_reason=FinishReason.STOP),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)
    monkeypatch.setattr(agent_registry, "execute", lambda *a, **k: (_ for _ in ()).throw(ToolError("Tool failure")))
    result = agent.run("Task M")
    rec = result.tool_executions[0]
    assert rec.execution_started is True
    assert rec.executed is True
    assert rec.is_error is True


def test_interruption_during_result_commit_preserves_successful_outcome(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that interruption during tool-result commitment preserves completed successful outcome."""
    tc = ToolCall(id="c_commit_int_ok", function=FunctionCall(name="echo_tool", arguments={"message": "ok-data"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool_result = context.add_tool_result
    call_count = 0

    def mock_add_tool_result(*args: Any, **kwargs: Any) -> Message:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise KeyboardInterrupt("Interrupted during result commitment")
        return orig_add_tool_result(*args, **kwargs)

    monkeypatch.setattr(context, "add_tool_result", mock_add_tool_result)

    result = agent.run("Task Interrupted Commit Success")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "c_commit_int_ok"
    assert rec.output == "echo: ok-data"
    assert rec.is_error is False
    assert rec.execution_started is True
    assert rec.executed is True

    # Check context messages: exactly 1 tool message with recovered output and turn closed
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "c_commit_int_ok"
    assert tool_msgs[0].content == "echo: ok-data"
    assert agent._is_turn_closed() is True
    assert agent._get_pending_tool_calls_from_context() == []


def test_interruption_during_result_commit_preserves_known_tool_error(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that interruption during tool-result commitment preserves completed ToolError outcome."""
    tc = ToolCall(id="c_commit_int_err", function=FunctionCall(name="echo_tool", arguments={"message": "fail-data"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    monkeypatch.setattr(agent_registry, "execute", lambda *a, **k: (_ for _ in ()).throw(ToolError("Custom tool failure")))

    orig_add_tool_result = context.add_tool_result
    call_count = 0

    def mock_add_tool_result(*args: Any, **kwargs: Any) -> Message:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise KeyboardInterrupt("Interrupted during tool error commit")
        return orig_add_tool_result(*args, **kwargs)

    monkeypatch.setattr(context, "add_tool_result", mock_add_tool_result)

    result = agent.run("Task Interrupted Commit ToolError")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "c_commit_int_err"
    assert "Custom tool failure" in rec.output
    assert rec.is_error is True
    assert rec.execution_started is True
    assert rec.executed is True

    # Check context messages: exactly 1 tool message with recovered error output and turn closed
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "c_commit_int_err"
    assert "Custom tool failure" in tool_msgs[0].content
    assert agent._is_turn_closed() is True
    assert agent._get_pending_tool_calls_from_context() == []


def test_unexpected_exception_during_result_commit_preserves_outcome(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that unexpected exception during tool-result commitment preserves completed outcome during cleanup."""
    tc = ToolCall(id="c_commit_db_lock", function=FunctionCall(name="echo_tool", arguments={"message": "db-ok"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool_result = context.add_tool_result
    call_count = 0

    def mock_add_tool_result(*args: Any, **kwargs: Any) -> Message:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("Simulated DB lock")
        return orig_add_tool_result(*args, **kwargs)

    monkeypatch.setattr(context, "add_tool_result", mock_add_tool_result)

    with pytest.raises(AgentExecutionError) as exc_info:
        agent.run("Task DB Lock Commit")

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "Simulated DB lock" in str(exc_info.value)

    # Check context: the tool result was committed during cleanup recovery
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "c_commit_db_lock"
    assert tool_msgs[0].content == "echo: db-ok"
    assert agent._is_turn_closed() is True
    assert agent._get_pending_tool_calls_from_context() == []


def test_interruption_during_denial_result_commit_preserves_denial_outcome(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that interruption during denial tool-result commitment preserves denial error outcome."""
    tc = ToolCall(id="c_commit_denial", function=FunctionCall(name="write_file", arguments={"path": "denied.txt", "content": "x"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings, approval_callback=lambda req: False)

    orig_add_tool_result = context.add_tool_result
    call_count = 0

    def mock_add_tool_result(*args: Any, **kwargs: Any) -> Message:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise KeyboardInterrupt("Interrupted during denial commit")
        return orig_add_tool_result(*args, **kwargs)

    monkeypatch.setattr(context, "add_tool_result", mock_add_tool_result)

    result = agent.run("Task Denied Commit Interrupted")
    assert result.status == AgentStatus.CANCELLED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_call_id == "c_commit_denial"
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is True
    assert rec.approved is False
    assert "denied" in rec.output

    # Check context messages: exactly 1 tool message with denial output and turn closed
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "c_commit_denial"
    assert "denied" in tool_msgs[0].content
    assert agent._is_turn_closed() is True
    assert agent._get_pending_tool_calls_from_context() == []


# ===========================================================================
# 13. Case A Empty-String Output & Initial User Message Fault-Injection Tests
# ===========================================================================

def test_case_a_drain_preserves_empty_string_output(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify Case A draining preserves intentional empty-string output and does not replace with drain message."""
    tc = ToolCall(id="c_case_a_empty", function=FunctionCall(name="write_file", arguments={"path": "denied.txt", "content": "x"}))
    context = ConversationContext()
    context.add_user_message("Task")
    context.add_assistant_message(tool_calls=[tc])

    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)
    records: List[ToolExecutionRecord] = []
    call_info = {
        "c_case_a_empty": {
            "call": tc,
            "approved": False,
            "execution_started": False,
            "executed": False,
            "is_error": True,
            "output": "",  # Intentional empty-string output
            "step": 1,
        }
    }
    agent._drain_unresolved_calls(
        drain_message="Synthetic drain fallback",
        tool_records=records,
        step=1,
        run_call_info=call_info,
    )
    assert len(records) == 1
    assert records[0].output == ""  # Empty string preserved, NOT replaced by "Synthetic drain fallback"
    assert records[0].is_error is True
    assert records[0].execution_started is False
    assert records[0].executed is False
    assert records[0].approved is False

    # Check committed tool message in context has content == ""
    tool_msgs = [m for m in context.get_messages() if m.role == Role.TOOL]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == ""
    assert tool_msgs[0].tool_call_id == "c_case_a_empty"

    # Reconcile also preserves empty string output and error metadata
    agent._reconcile_records(records, step=1, run_call_info=call_info)
    assert len(records) == 1
    assert records[0].output == ""
    assert records[0].is_error is True


def test_keyboard_interrupt_before_user_message_committed(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify KeyboardInterrupt before initial user message is committed results in clean cancellation and context reuse."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    def cancel_before_user_msg(content: str) -> Message:
        raise KeyboardInterrupt("Interrupt before user message commit")

    monkeypatch.setattr(context, "add_user_message", cancel_before_user_msg)

    result = agent.run("Cancelled task before commit")
    assert result.status == AgentStatus.CANCELLED
    assert result.steps_executed == 0
    assert len(result.tool_executions) == 0
    assert result.error_message == "Task execution cancelled by user."

    # Context must have no user message and no orphan assistant message
    assert len(context.get_messages()) == 0

    # Unpatch and verify subsequent context reuse works completely cleanly
    monkeypatch.undo()
    provider_ok = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(content="Recovered answer", finish_reason=FinishReason.STOP)
    ])
    agent_ok = Agent(provider_ok, context, agent_registry, agent_settings)
    res_ok = agent_ok.run("Subsequent task")
    assert res_ok.status == AgentStatus.COMPLETED
    assert res_ok.final_response == "Recovered answer"
    assert len(context.get_messages()) == 2  # USER + ASSISTANT
    assert context.get_messages()[0].role == Role.USER
    assert context.get_messages()[1].role == Role.ASSISTANT


def test_keyboard_interrupt_after_user_message_committed(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify KeyboardInterrupt immediately after initial user message is committed closes the turn cleanly and allows context reuse."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    orig_add_user = context.add_user_message

    def interrupt_after_commit(content: str) -> Message:
        msg = orig_add_user(content)
        raise KeyboardInterrupt("Interrupt immediately after user message committed")

    monkeypatch.setattr(context, "add_user_message", interrupt_after_commit)

    result = agent.run("Task with committed user message")
    assert result.status == AgentStatus.CANCELLED
    assert result.steps_executed == 0
    assert len(result.tool_executions) == 0

    # The user message was committed, so turn must be closed with terminal assistant message
    messages = context.get_messages()
    assert len(messages) == 2
    assert messages[0].role == Role.USER
    assert messages[0].content == "Task with committed user message"
    assert messages[1].role == Role.ASSISTANT
    assert "Task cancelled by user" in messages[1].content
    assert agent._is_turn_closed() is True
    assert agent._get_pending_tool_calls_from_context() == []

    # Verify context reuse on the closed turn: subsequent task executes normally
    monkeypatch.undo()
    provider_next = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(content="Next turn response", finish_reason=FinishReason.STOP)
    ])
    agent_next = Agent(provider_next, context, agent_registry, agent_settings)
    res_next = agent_next.run("Next task in same context")
    assert res_next.status == AgentStatus.COMPLETED
    assert res_next.final_response == "Next turn response"
    assert len(context.get_messages()) == 4  # USER1, ASST1, USER2, ASST2


def test_unexpected_exception_during_user_message_commitment(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify unexpected exception during user message commitment propagates AgentExecutionError and preserves context."""
    context = ConversationContext()
    agent = Agent(MockLLMProvider(agent_settings), context, agent_registry, agent_settings)

    def failing_add_user(content: str) -> Message:
        raise RuntimeError("Simulated DB store failure")

    monkeypatch.setattr(context, "add_user_message", failing_add_user)

    with pytest.raises(AgentExecutionError) as exc_info:
        agent.run("Task causing DB failure")

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "Simulated DB store failure" in str(exc_info.value)

    # No malformed messages in context
    assert len(context.get_messages()) == 0

    # Context reuse after recovery
    monkeypatch.undo()
    provider_recovered = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(content="Normal response", finish_reason=FinishReason.STOP)
    ])
    agent_recovered = Agent(provider_recovered, context, agent_registry, agent_settings)
    res_recovered = agent_recovered.run("Healthy task")
    assert res_recovered.status == AgentStatus.COMPLETED
    assert res_recovered.final_response == "Normal response"


# ===========================================================================
# 14. Finalize Terminal Cleanup Boundary Fault-Injection Tests
# ===========================================================================

def test_fault_injection_draining_failure_records_error_while_reconciliation_and_closure_proceed(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exception during pending-call draining is recorded in cleanup errors while reconciliation and turn closure still execute."""
    tc1 = ToolCall(id="c_drain_fail_1", function=FunctionCall(name="echo_tool", arguments={"message": "first"}))
    tc2 = ToolCall(id="c_drain_fail_2", function=FunctionCall(name="echo_tool", arguments={"message": "second"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc1, tc2], finish_reason=FinishReason.TOOL_CALLS),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    orig_add_tool = context.add_tool_result

    def add_tool_then_cancel(*args: Any, **kwargs: Any) -> Message:
        msg = orig_add_tool(*args, **kwargs)
        if kwargs.get("tool_call_id") == "c_drain_fail_1":
            raise KeyboardInterrupt("Interrupt before tc2")
        return msg

    monkeypatch.setattr(context, "add_tool_result", add_tool_then_cancel)

    def crashing_drain(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated crash in draining pending calls")

    monkeypatch.setattr(agent, "_drain_unresolved_calls", crashing_drain)

    closure_attempted = False
    orig_close = agent._close_turn_if_needed

    def tracking_close(*args: Any, **kwargs: Any) -> Any:
        nonlocal closure_attempted
        closure_attempted = True
        return orig_close(*args, **kwargs)

    monkeypatch.setattr(agent, "_close_turn_if_needed", tracking_close)

    result = agent.run("Task Draining Failure Recovery")
    # Status remains intended CANCELLED
    assert result.status == AgentStatus.CANCELLED
    # Draining error recorded in error_message
    assert "Simulated crash in draining pending calls" in str(result.error_message)
    # Reconciliation still ran and preserved tc1 record
    assert len(result.tool_executions) >= 1
    assert result.tool_executions[0].tool_call_id == "c_drain_fail_1"
    assert result.tool_executions[0].output == "echo: first"
    assert result.tool_executions[0].executed is True
    # Turn closure was still attempted
    assert closure_attempted is True


def test_fault_injection_turn_closure_failure_records_error_without_suppressing_cleanup_results(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exception during turn-closure inspection/commitment is recorded without suppressing earlier cleanup records."""
    tc = ToolCall(id="c_close_fail", function=FunctionCall(name="echo_tool", arguments={"message": "preserve-me"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
        GenerationResponse(content="Done", finish_reason=FinishReason.STOP),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    def crashing_closure(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated crash during turn closure")

    monkeypatch.setattr(agent, "_close_turn_if_needed", crashing_closure)

    result = agent.run("Task Closure Failure")
    # Status remains intended COMPLETED
    assert result.status == AgentStatus.COMPLETED
    # Cleanup error recorded
    assert "Simulated crash during turn closure" in str(result.error_message)
    # Earlier tool execution records are not suppressed or lost
    assert len(result.tool_executions) == 1
    assert result.tool_executions[0].tool_call_id == "c_close_fail"
    assert result.tool_executions[0].output == "echo: preserve-me"
    assert result.tool_executions[0].executed is True


def test_finalize_terminal_invokes_drain_and_close_exactly_once_without_pending_calls(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _drain_unresolved_calls, _reconcile_records, and _close_turn_if_needed are called exactly once without pending tool calls."""
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(content="Direct answer without tools", finish_reason=FinishReason.STOP),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    drain_count = 0
    reconcile_count = 0
    close_count = 0

    orig_drain = agent._drain_unresolved_calls
    orig_reconcile = agent._reconcile_records
    orig_close = agent._close_turn_if_needed

    def count_drain(*args: Any, **kwargs: Any) -> Any:
        nonlocal drain_count
        drain_count += 1
        return orig_drain(*args, **kwargs)

    def count_reconcile(*args: Any, **kwargs: Any) -> Any:
        nonlocal reconcile_count
        reconcile_count += 1
        return orig_reconcile(*args, **kwargs)

    def count_close(*args: Any, **kwargs: Any) -> Any:
        nonlocal close_count
        close_count += 1
        return orig_close(*args, **kwargs)

    monkeypatch.setattr(agent, "_drain_unresolved_calls", count_drain)
    monkeypatch.setattr(agent, "_reconcile_records", count_reconcile)
    monkeypatch.setattr(agent, "_close_turn_if_needed", count_close)

    result = agent.run("Task without tools")

    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == "Direct answer without tools"
    assert drain_count == 1  # Stage 1: Invoked unconditionally exactly once
    assert reconcile_count == 1  # Stage 2: Invoked unconditionally exactly once
    assert close_count == 1  # Stage 3: Invoked unconditionally exactly once


def test_fault_injection_reconciliation_failure_does_not_prevent_closure(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that a Stage 2 reconciliation failure is recorded and does not prevent Stage 3 turn closure."""
    tc = ToolCall(id="c_rec_fail", function=FunctionCall(name="echo_tool", arguments={"message": "ok"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
        GenerationResponse(content="Done after tool", finish_reason=FinishReason.STOP),
    ])
    context = ConversationContext()
    agent = Agent(provider, context, agent_registry, agent_settings)

    def crashing_reconcile(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Simulated reconciliation crash in Stage 2")

    monkeypatch.setattr(agent, "_reconcile_records", crashing_reconcile)

    closure_attempted = False
    orig_close = agent._close_turn_if_needed

    def tracking_close(*args: Any, **kwargs: Any) -> Any:
        nonlocal closure_attempted
        closure_attempted = True
        return orig_close(*args, **kwargs)

    monkeypatch.setattr(agent, "_close_turn_if_needed", tracking_close)

    result = agent.run("Task Reconciliation Failure")

    assert result.status == AgentStatus.COMPLETED
    assert "Simulated reconciliation crash in Stage 2" in str(result.error_message)
    assert closure_attempted is True


def test_fault_injection_system_exit_propagates_from_each_cleanup_stage(
    agent_settings: Settings, agent_registry: ToolRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SystemExit in Stage 1 (drain), Stage 2 (reconcile), or Stage 3 (close) immediately propagates."""
    tc = ToolCall(id="c_exit", function=FunctionCall(name="echo_tool", arguments={"message": "exit"}))
    provider = MockLLMProvider(agent_settings, responses=[
        GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
    ])

    # 1. SystemExit during Stage 1 — Drain
    context1 = ConversationContext()
    agent1 = Agent(provider, context1, agent_registry, agent_settings)
    monkeypatch.setattr(agent1, "_drain_unresolved_calls", lambda *a, **k: (_ for _ in ()).throw(SystemExit(77)))
    monkeypatch.setattr(agent1, "_request_approval", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("Trigger terminal")))

    with pytest.raises(SystemExit) as exc1:
        agent1.run("Task SystemExit 77")
    assert exc1.value.code == 77

    # 2. SystemExit during Stage 2 — Reconcile
    monkeypatch.undo()
    context2 = ConversationContext()
    agent2 = Agent(provider, context2, agent_registry, agent_settings)
    monkeypatch.setattr(agent2, "_reconcile_records", lambda *a, **k: (_ for _ in ()).throw(SystemExit(88)))
    monkeypatch.setattr(agent2, "_request_approval", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("Trigger terminal")))

    with pytest.raises(SystemExit) as exc2:
        agent2.run("Task SystemExit 88")
    assert exc2.value.code == 88

    # 3. SystemExit during Stage 3 — Close
    monkeypatch.undo()
    context3 = ConversationContext()
    agent3 = Agent(provider, context3, agent_registry, agent_settings)
    monkeypatch.setattr(agent3, "_close_turn_if_needed", lambda *a, **k: (_ for _ in ()).throw(SystemExit(99)))
    monkeypatch.setattr(agent3, "_request_approval", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("Trigger terminal")))

    with pytest.raises(SystemExit) as exc3:
        agent3.run("Task SystemExit 99")
    assert exc3.value.code == 99


# ===========================================================================
# 9. Phase 3.5.4: Directory Protection & Model Error Recovery Tests
# ===========================================================================

def test_create_directory_protected_by_default(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify create_directory is in PROTECTED_TOOLS and denied when no approval callback exists."""
    tc = ToolCall(
        id="call_mkdir_1",
        function=FunctionCall(name="create_directory", arguments={"path": "new_folder"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Understood denial.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=None,
    )

    result = agent.run("Create directory task")
    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_name == "create_directory"
    assert rec.approved is None
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is True
    assert "no approval callback is configured" in rec.output


def test_create_directory_approval_granted(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify create_directory executes when approval callback returns True."""
    tc = ToolCall(
        id="call_mkdir_2",
        function=FunctionCall(name="create_directory", arguments={"path": "approved_folder"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Created successfully.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: True,
    )

    result = agent.run("Create directory task")
    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_name == "create_directory"
    assert rec.approved is True
    assert rec.execution_started is True
    assert rec.executed is True
    assert rec.is_error is False
    assert rec.output == "created directory: approved_folder"


def test_create_directory_approval_denied(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify create_directory is skipped and records denial when callback returns False."""
    tc = ToolCall(
        id="call_mkdir_3",
        function=FunctionCall(name="create_directory", arguments={"path": "denied_folder"}),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Skip folder creation.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: False,
    )

    result = agent.run("Create directory task")
    assert result.status == AgentStatus.COMPLETED
    assert len(result.tool_executions) == 1
    rec = result.tool_executions[0]
    assert rec.tool_name == "create_directory"
    assert rec.approved is False
    assert rec.execution_started is False
    assert rec.executed is False
    assert rec.is_error is True
    assert "denied by approval policy or user" in rec.output


def test_agent_recovers_from_tool_error_with_subsequent_successful_call(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Verify model receives tool error in context, retries with corrected call, and completes successfully."""
    class FailingThenSucceedingTool(BaseTool):
        name = "recoverable_tool"
        description = "Fails once then succeeds"
        args_schema = EchoArgs

        def __init__(self) -> None:
            self.attempt = 0

        def execute(self, message: str) -> str:
            self.attempt += 1
            if self.attempt == 1:
                raise ToolExecutionError(f"Simulated tool failure for {message}")
            return f"Simulated success for {message}"

    custom_registry = ToolRegistry()
    tool_instance = FailingThenSucceedingTool()
    custom_registry.register(tool_instance)

    tc1 = ToolCall(
        id="call_err",
        function=FunctionCall(name="recoverable_tool", arguments={"message": "attempt_1"}),
    )
    tc2 = ToolCall(
        id="call_ok",
        function=FunctionCall(name="recoverable_tool", arguments={"message": "attempt_2"}),
    )

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(tool_calls=[tc1], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc2], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Successfully recovered.", finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=custom_registry,
        settings=agent_settings,
    )

    result = agent.run("Recover task")
    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == "Successfully recovered."
    assert len(result.tool_executions) == 2

    # Step 1: Failed execution recorded
    err_rec = result.tool_executions[0]
    assert err_rec.tool_call_id == "call_err"
    assert err_rec.is_error is True
    assert err_rec.executed is True
    assert "Simulated tool failure for attempt_1" in err_rec.output

    # Step 2: Next LLM request contains the error tool message
    req2 = provider.requests[1]
    tool_msgs_in_req2 = [m for m in req2.messages if m.role == Role.TOOL]
    assert len(tool_msgs_in_req2) == 1
    assert tool_msgs_in_req2[0].tool_call_id == "call_err"
    assert "Simulated tool failure for attempt_1" in tool_msgs_in_req2[0].content

    # Step 3: Second call succeeded
    ok_rec = result.tool_executions[1]
    assert ok_rec.tool_call_id == "call_ok"
    assert ok_rec.is_error is False
    assert ok_rec.executed is True
    assert ok_rec.output == "Simulated success for attempt_2"


def test_agent_directory_file_collision_recovery_flow(tmp_path: Path) -> None:
    """Simulate directory-file collision sequence, delivery of existing-directory error, and honest completion."""
    from yok_ai.tools.workspace import register_workspace_tools

    registry = ToolRegistry()
    register_workspace_tools(registry, workspace_root=tmp_path)
    settings = Settings(max_agent_steps=10)

    # Turn 1: Model requests project directory creation, but mistakenly creates project/README.md as a directory
    tc_proj = ToolCall(
        id="call_mkdir_proj",
        function=FunctionCall(name="create_directory", arguments={"path": "project"}),
    )
    tc_readme_dir = ToolCall(
        id="call_mkdir_readme",
        function=FunctionCall(name="create_directory", arguments={"path": "project/README.md"}),
    )

    # Turn 2: Model attempts write_file on project/README.md -> fails because it is already a directory
    tc_write = ToolCall(
        id="call_write_readme",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "project/README.md", "content": "# Documentation\nProject Readme."},
        ),
    )

    # Turn 3: Model receives error in generation request and returns an honest terminal response
    honest_final_response = (
        "I created the project directory, but writing project/README.md failed because a directory "
        "already exists at that path. The README deliverable is incomplete."
    )
    provider = MockLLMProvider(
        settings,
        responses=[
            GenerationResponse(tool_calls=[tc_proj, tc_readme_dir], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc_write], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content=honest_final_response, finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=registry,
        settings=settings,
        approval_callback=lambda req: True,  # Auto-approve protected tools
    )

    result = agent.run("Create project with README.md")

    # 1. Termination semantics: AgentStatus.COMPLETED because assistant returned terminal response
    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == honest_final_response

    # 2. Filesystem state verification
    assert (tmp_path / "project").is_dir()
    assert (tmp_path / "project" / "README.md").is_dir()  # Confirms it is a directory on disk

    # 3. Audit records preserve the exact failure and success
    records = {r.tool_call_id: r for r in result.tool_executions}
    assert len(records) == 3

    assert records["call_mkdir_proj"].is_error is False
    assert records["call_mkdir_proj"].executed is True

    assert records["call_mkdir_readme"].is_error is False
    assert records["call_mkdir_readme"].executed is True

    write_rec = records["call_write_readme"]
    assert write_rec.is_error is True
    assert write_rec.executed is True
    assert "target is an existing directory" in write_rec.output

    # 4. Error delivered to model in generation request 2 (0-indexed request 2 corresponds to turn 3)
    req3 = provider.requests[2]
    tool_msgs = [m for m in req3.messages if m.role == Role.TOOL and m.tool_call_id == "call_write_readme"]
    assert len(tool_msgs) == 1
    assert "target is an existing directory" in tool_msgs[0].content
    assert tool_msgs[0].tool_name == "write_file"


def test_agent_command_failure_and_recovery_workflow(tmp_path: Path) -> None:
    """Test that Agent handles shell command failure feedback, diagnoses and writes fix, and reruns to verify."""
    from yok_ai.tools.workspace import register_workspace_tools

    registry = ToolRegistry()
    register_workspace_tools(registry, workspace_root=tmp_path)
    settings = Settings(workspace_root=tmp_path, max_agent_steps=10)

    # Initial buggy file on disk
    src_file = tmp_path / "calc.py"
    src_file.write_text("def multiply(a, b):\n    return a + b  # Bug!\n", encoding="utf-8")

    # Turn 1: Agent runs python command checking calc.multiply(2, 3) == 6
    tc_run1 = ToolCall(
        id="call_run_1",
        function=FunctionCall(
            name="run_command",
            arguments={"command": 'python -c "import calc; assert calc.multiply(2, 3) == 6"'},
        ),
    )
    # Turn 2: Agent writes fix to calc.py
    tc_fix = ToolCall(
        id="call_write_fix",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "calc.py", "content": "def multiply(a, b):\n    return a * b\n", "overwrite": True},
        ),
    )
    # Turn 3: Agent reruns verification command
    tc_run2 = ToolCall(
        id="call_run_2",
        function=FunctionCall(
            name="run_command",
            arguments={"command": 'python -c "import calc; assert calc.multiply(2, 3) == 6"'},
        ),
    )

    final_resp = "Diagnosed calculation bug: calc.multiply returned addition instead of multiplication. Corrected calc.py and reran verification test; Exit Code: 0."

    provider = MockLLMProvider(
        settings=settings,
        responses=[
            GenerationResponse(content="Running verification test...", tool_calls=[tc_run1]),
            GenerationResponse(content="Test failed with AssertionError. Fixing calc.py...", tool_calls=[tc_fix]),
            GenerationResponse(content="Fix applied. Rerunning test to verify...", tool_calls=[tc_run2]),
            GenerationResponse(content=final_resp, finish_reason=FinishReason.STOP),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=registry,
        settings=settings,
        approval_callback=lambda req: True,
    )

    result = agent.run("Fix the multiply function in calc.py")

    assert result.status == AgentStatus.COMPLETED
    assert result.final_response == final_resp
    assert result.steps_executed == 4

    records = {r.tool_call_id: r for r in result.tool_executions}
    assert len(records) == 3

    # First command execution failed at child-process level (AssertionError -> exit code 1)
    rec1 = records["call_run_1"]
    assert rec1.executed is True
    assert rec1.is_error is False  # Tool invocation itself succeeded per framework contract
    assert "Exit Code: 1" in rec1.output
    assert "AssertionError" in rec1.output

    # Fix file write
    rec_fix = records["call_write_fix"]
    assert rec_fix.executed is True
    assert rec_fix.is_error is False

    # Second command execution succeeded (Exit code 0)
    rec2 = records["call_run_2"]
    assert rec2.executed is True
    assert rec2.is_error is False
    assert "Exit Code: 0" in rec2.output

    # File on disk has verified fix
    assert src_file.read_text(encoding="utf-8") == "def multiply(a, b):\n    return a * b\n"


# ===========================================================================
# Phase 2C Regression Tests: Explicit Completion & Termination Controls
# ===========================================================================

from yok_ai.tools.finish import FinishTaskTool


def test_intermediate_diagnostic_text_does_not_complete_task(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """1. Assistant returns diagnostic text without tool calls while task remains incomplete."""
    agent_registry.register(FinishTaskTool())
    tc_finish = ToolCall(
        id="call_finish_1",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Task complete after diagnosing.", "verification_evidence": "Pass"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="I see the test failed with ModuleNotFoundError. I will inspect the code.",
                finish_reason=FinishReason.STOP,
            ),
            GenerationResponse(
                content="Now finalizing task.",
                tool_calls=[tc_finish],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Fix the test import")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 2
    assert result.completion_requested is True
    assert result.completion_accepted is True
    # Phase 5 contract: require_verification=False (--no-verify) reports verified=False accurately
    assert result.verified is False


def test_controller_does_not_immediately_mark_text_as_completed(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """2. Controller does not immediately mark task COMPLETED when assistant emits diagnostic text."""
    agent_registry.register(FinishTaskTool())
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="Diagnostic message explaining why the test failed.",
                finish_reason=FinishReason.STOP,
            ),
            GenerationResponse(
                content="Second diagnostic text message.",
                finish_reason=FinishReason.STOP,
            ),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Debug the failure")

    # Controller did not mark COMPLETED; it marked INCOMPLETE after reaching max consecutive text replies
    assert result.status == AgentStatus.INCOMPLETE
    assert result.status != AgentStatus.COMPLETED
    assert result.completion_accepted is False
    assert result.verified is False
    assert "maximum consecutive text-only replies" in (result.error_message or "")


def test_assistant_requests_tool_after_intermediate_response(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """3. Assistant requests a tool after an intermediate response."""
    agent_registry.register(FinishTaskTool())
    tc_read = ToolCall(
        id="call_read_1",
        function=FunctionCall(name="read_file", arguments={"path": "notes.txt"}),
    )
    tc_finish = ToolCall(
        id="call_finish_1",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Read notes and finished.", "verification_evidence": "Pass"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="I need to inspect notes.txt before doing anything.",
                finish_reason=FinishReason.STOP,
            ),
            GenerationResponse(
                content="Reading notes.txt now.",
                tool_calls=[tc_read],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                content="Notes verified. Finishing.",
                tool_calls=[tc_finish],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Inspect notes and complete")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 3
    assert len(result.tool_executions) == 2
    assert result.tool_executions[0].tool_name == "read_file"
    assert result.tool_executions[1].tool_name == "finish_task"


def test_tool_execution_result_correctly_added_to_context(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """4. Tool execution result is correctly added to context after intermediate text turn."""
    agent_registry.register(FinishTaskTool())
    tc_echo = ToolCall(
        id="call_echo_1",
        function=FunctionCall(name="echo_tool", arguments={"message": "hello world"}),
    )
    tc_finish = ToolCall(
        id="call_finish_1",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Echo verified", "verification_evidence": "Output matched"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="Step 1: Intermediate reasoning.",
                finish_reason=FinishReason.STOP,
            ),
            GenerationResponse(
                content="Step 2: Calling echo tool.",
                tool_calls=[tc_echo],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                content="Step 3: Finishing.",
                tool_calls=[tc_finish],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Test echo cycle")

    assert result.status == AgentStatus.COMPLETED
    messages = context.get_messages()

    assert len(messages) == 8
    assert messages[0].role == Role.USER and messages[0].content == "Test echo cycle"
    assert messages[1].role == Role.ASSISTANT and messages[1].content == "Step 1: Intermediate reasoning."
    assert messages[2].role == Role.USER and "[System Guidance]" in messages[2].content
    assert messages[3].role == Role.ASSISTANT and messages[3].tool_calls[0].function.name == "echo_tool"
    assert messages[4].role == Role.TOOL and messages[4].tool_call_id == "call_echo_1" and messages[4].content == "echo: hello world"
    assert messages[5].role == Role.ASSISTANT and messages[5].tool_calls[0].function.name == "finish_task"
    assert messages[6].role == Role.TOOL and messages[6].tool_call_id == "call_finish_1"
    assert messages[7].role == Role.ASSISTANT and messages[7].content == "Echo verified"


def test_assistant_explicitly_requests_completion(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """5. Assistant explicitly requests completion via finish_task tool."""
    agent_registry.register(FinishTaskTool())
    tc_finish = ToolCall(
        id="call_fin",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created TaskManager with all methods.", "verification_evidence": "pytest: 5 passed"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="Deliverables complete. Requesting completion.",
                tool_calls=[tc_finish],
                finish_reason=FinishReason.TOOL_CALLS,
            )
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Create TaskManager")

    assert result.status == AgentStatus.COMPLETED
    assert result.completion_requested is True
    assert result.completion_accepted is True
    # Phase 5 contract: unverified completion under require_verification=False reports verified=False
    assert result.verified is False
    assert result.final_response == "Created TaskManager with all methods."


def test_completion_request_rejected_when_verification_evidence_missing(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """6. Completion request is rejected when required verification has not run yet (Phase 5 controller evidence)."""
    agent_registry.register(FinishTaskTool())
    agent_settings.require_verification = True

    tc_finish_no_evidence = ToolCall(
        id="call_fin_empty",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "I am done without verifying first.", "verification_evidence": ""},
        ),
    )
    tc_cmd = ToolCall(
        id="call_test_cmd",
        function=FunctionCall(name="run_command", arguments={"command": "pytest"}),
    )
    tc_finish_after_cmd = ToolCall(
        id="call_fin_valid",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Properly verified completion.", "verification_evidence": ""},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(
                content="Finishing prematurely before running tests.",
                tool_calls=[tc_finish_no_evidence],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                content="Running tests after rejection...",
                tool_calls=[tc_cmd],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                content="Controller recorded pytest pass; completing.",
                tool_calls=[tc_finish_after_cmd],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Verify strict completion")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 3
    assert len(result.tool_executions) == 3

    # First attempt at finish BEFORE verification was rejected cleanly
    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 2
    rec1 = finish_records[0]
    assert rec1.is_error is True
    assert "No verification command was executed" in rec1.output

    # Second attempt succeeds using controller-recorded pytest evidence even with empty model string
    rec2 = finish_records[1]
    assert rec2.is_error is False
    assert result.completion_requested is True
    assert result.completion_accepted is True
    assert result.verified is True


def test_completion_rejected_when_last_command_failed(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """6b. Completion request is rejected when previous run_command execution failed."""
    agent_registry.register(FinishTaskTool())

    class FailingCommandTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            return "Command execution completed (Command Failed) Exit Code: 1\nAssertionError"

    reg = ToolRegistry()
    reg.register(FailingCommandTool())
    reg.register(FinishTaskTool())

    tc_cmd = ToolCall(
        id="call_cmd",
        function=FunctionCall(name="run_command", arguments={"command": "pytest"}),
    )
    tc_finish = ToolCall(
        id="call_fin",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "I am done even though test failed.", "verification_evidence": "none"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Running tests...", tool_calls=[tc_cmd]),
            GenerationResponse(content="Attempting finish anyway...", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=agent_settings,
        approval_callback=lambda req: True,
    )

    result = agent.run("Run tests and finish")

    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 1
    assert finish_records[0].is_error is True
    assert "last command execution failed with non-zero exit code" in finish_records[0].output


def test_completion_accepted_when_verification_conditions_satisfied(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """7. Completion is accepted when required verification conditions are satisfied."""
    agent_registry.register(FinishTaskTool())
    tc_cmd = ToolCall(
        id="call_cmd_ok",
        function=FunctionCall(name="run_command", arguments={"command": "pytest"}),
    )
    tc_finish = ToolCall(
        id="call_fin_ok",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "All deliverables complete and verified.", "verification_evidence": "Exit Code: 0, 5 passed"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Running tests...", tool_calls=[tc_cmd]),
            GenerationResponse(content="Tests passed. Finishing.", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: True,
    )

    result = agent.run("Implement and test feature")

    assert result.status == AgentStatus.COMPLETED
    assert result.completion_requested is True
    assert result.completion_accepted is True
    # Phase 5 contract: require_verification=False (--no-verify) always marks independently_verified=False
    assert result.verified is False
    assert result.final_response == "All deliverables complete and verified."


def test_repeated_text_replies_terminate_safely_as_incomplete(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """8. Repeated non-actionable responses terminate safely at max_consecutive_text_replies without claiming success."""
    agent_registry.register(FinishTaskTool())
    agent_settings.max_consecutive_text_replies = 2

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="First text explanation without tools."),
            GenerationResponse(content="Second text explanation without tools."),
            GenerationResponse(content="Third text explanation."),
        ],
    )
    context = ConversationContext()
    agent = Agent(provider=provider, context=context, registry=agent_registry, settings=agent_settings)

    result = agent.run("Do the task")

    assert result.status == AgentStatus.INCOMPLETE
    assert result.status != AgentStatus.COMPLETED
    assert result.steps_executed == 2
    assert result.completion_requested is False
    assert result.completion_accepted is False
    assert result.verified is False
    assert "maximum consecutive text-only replies (2)" in (result.error_message or "")


def test_rejected_completion_does_not_corrupt_conversation_history(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """9. Rejected completion does not corrupt conversation history."""
    agent_registry.register(FinishTaskTool())
    tc_reject = ToolCall(
        id="call_fin_bad",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "", "verification_evidence": None},
        ),
    )
    tc_write = ToolCall(
        id="call_write_1",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "out.txt", "content": "valid content"},
        ),
    )
    tc_accept = ToolCall(
        id="call_fin_good",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created out.txt successfully.", "verification_evidence": "Verified on disk"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Finishing prematurely with empty summary.", tool_calls=[tc_reject]),
            GenerationResponse(content="Rejected. Now writing out.txt.", tool_calls=[tc_write]),
            GenerationResponse(content="Now completing properly.", tool_calls=[tc_accept]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: True,
    )

    result = agent.run("Write out.txt and complete")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 3
    assert result.completion_accepted is True
    # Phase 5 contract: require_verification=False reports verified=False accurately
    assert result.verified is False


    messages = context.get_messages()
    tool_calls_seen = []
    tool_results_seen = []
    for msg in messages:
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls_seen.append(tc.id)
        elif msg.role == Role.TOOL:
            tool_results_seen.append(msg.tool_call_id)

    assert len(tool_calls_seen) == 3
    assert len(tool_results_seen) == 3
    assert tool_calls_seen == tool_results_seen == ["call_fin_bad", "call_write_1", "call_fin_good"]


def test_existing_tool_execution_behavior_remains_functional(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """10. Existing tool-call execution behavior remains fully functional."""
    agent_registry.register(FinishTaskTool())
    tc_mkdir = ToolCall(
        id="call_mkdir_1",
        function=FunctionCall(name="create_directory", arguments={"path": "src"}),
    )
    tc_write = ToolCall(
        id="call_write_1",
        function=FunctionCall(name="write_file", arguments={"path": "src/app.py", "content": "print('ok')"}),
    )
    tc_run = ToolCall(
        id="call_run_1",
        function=FunctionCall(name="run_command", arguments={"command": "python src/app.py"}),
    )
    tc_finish = ToolCall(
        id="call_finish_1",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created src/app.py and executed it.", "verification_evidence": "Exit Code: 0"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Creating directory...", tool_calls=[tc_mkdir]),
            GenerationResponse(content="Writing file...", tool_calls=[tc_write]),
            GenerationResponse(content="Running app...", tool_calls=[tc_run]),
            GenerationResponse(content="All done.", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: True,
    )

    result = agent.run("Create and run app")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 4
    assert len(result.tool_executions) == 4
    assert [r.tool_name for r in result.tool_executions] == [
        "create_directory",
        "write_file",
        "run_command",
        "finish_task",
    ]
    for r in result.tool_executions:
        assert r.executed is True
        assert r.is_error is False
    assert result.completion_requested is True
    assert result.completion_accepted is True
    # Phase 5 contract: require_verification=False reports verified=False accurately
    assert result.verified is False


# ===========================================================================
# 11. Phase 2C.2: Independent Verification & Anti-Masking Regression Tests
# ===========================================================================


def test_verification_rejected_when_no_verification_command_executed(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 1): Completion is rejected when require_verification=True but no verification command was executed."""
    agent_registry.register(FinishTaskTool())
    agent_settings.require_verification = True

    tc_write = ToolCall(
        id="call_write_file_1",
        function=FunctionCall(name="write_file", arguments={"path": "app.py", "content": "print('hello')"}),
    )
    tc_finish = ToolCall(
        id="call_fin_1",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created app.py", "verification_evidence": "App created on disk"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Writing app...", tool_calls=[tc_write]),
            GenerationResponse(content="Attempting completion...", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=agent_registry,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Create app.py and complete")

    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 1
    assert finish_records[0].is_error is True
    assert "No verification command was executed" in finish_records[0].output
    assert "When verification is required, you must execute tests or verification commands" in finish_records[0].output


def test_verification_rejected_when_final_test_execution_failed(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 2): Completion is rejected when relevant final test execution fails."""
    agent_registry.register(FinishTaskTool())

    class FailingTestCommandTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            return "Exit Code: 1 (Command Failed)\nFAILED tests/test_calc.py::test_add - AssertionError: 1 != 2"

    reg = ToolRegistry()
    reg.register(FailingTestCommandTool())
    reg.register(FinishTaskTool())

    tc_pytest = ToolCall(
        id="call_pytest_1",
        function=FunctionCall(name="run_command", arguments={"command": "pytest"}),
    )
    tc_finish = ToolCall(
        id="call_fin_fail",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Implemented calculator", "verification_evidence": "pytest run completed"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Running tests...", tool_calls=[tc_pytest]),
            GenerationResponse(content="Tests ran, finishing...", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Run tests and finish")

    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 1
    assert finish_records[0].is_error is True
    assert "The last command execution failed with non-zero exit code" in finish_records[0].output
    assert "verification command 'pytest'" in finish_records[0].output


def test_verification_failed_test_masked_by_unrelated_command_is_rejected(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 3 - Anti-Masking): A failed test followed by unrelated successful command (echo done) does NOT permit completion."""
    agent_registry.register(FinishTaskTool())

    class MultiCommandTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            if "pytest" in command:
                return "Exit Code: 1 (Command Failed)\nFAILED tests/test_main.py - AssertionError"
            elif "echo" in command:
                return "Exit Code: 0 (Command Succeeded)\ndone"
            return "Exit Code: 0 (Command Succeeded)"

    reg = ToolRegistry()
    reg.register(MultiCommandTool())
    reg.register(FinishTaskTool())

    tc_pytest = ToolCall(
        id="call_test_fail",
        function=FunctionCall(name="run_command", arguments={"command": "pytest"}),
    )
    tc_echo = ToolCall(
        id="call_echo_mask",
        function=FunctionCall(name="run_command", arguments={"command": "echo done"}),
    )
    tc_finish = ToolCall(
        id="call_fin_attempt",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "All done", "verification_evidence": "echo done succeeded"},
        ),
    )
    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Running tests...", tool_calls=[tc_pytest]),
            GenerationResponse(content="Running echo...", tool_calls=[tc_echo]),
            GenerationResponse(content="Attempting completion...", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Run tests and finish")

    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 1
    assert finish_records[0].is_error is True
    # Anti-masking verified: pytest failure was NOT masked by echo done!
    assert "verification command 'pytest'" in finish_records[0].output
    assert "failed with non-zero exit code" in finish_records[0].output


def test_verification_failed_test_recovered_by_edit_and_rerun_is_accepted(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 4 - Legitimate Recovery): Failed test followed by edit and successful rerun permits completion."""
    agent_registry.register(FinishTaskTool())

    test_run_count = 0

    class RecoveringCommandTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            nonlocal test_run_count
            if "pytest" in command:
                test_run_count += 1
                if test_run_count == 1:
                    return "Exit Code: 1 (Command Failed)\nFAILED tests/test_math.py::test_sum"
                else:
                    return "Exit Code: 0 (Command Succeeded)\nPASSED tests/test_math.py::test_sum\n1 passed in 0.05s"
            return "Exit Code: 0 (Command Succeeded)"

    reg = ToolRegistry()
    reg.register(RecoveringCommandTool())
    reg.register(MockWriteFileTool())
    reg.register(FinishTaskTool())

    tc_test_1 = ToolCall(id="c_test_1", function=FunctionCall(name="run_command", arguments={"command": "pytest"}))
    tc_fix = ToolCall(id="c_fix", function=FunctionCall(name="write_file", arguments={"path": "math.py", "content": "def sum(a,b): return a+b"}))
    tc_test_2 = ToolCall(id="c_test_2", function=FunctionCall(name="run_command", arguments={"command": "pytest"}))
    tc_finish = ToolCall(
        id="c_finish",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Fixed sum function and verified all tests pass.", "verification_evidence": "pytest: 1 passed, Exit Code: 0"},
        ),
    )

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Step 1: Running pytest...", tool_calls=[tc_test_1]),
            GenerationResponse(content="Step 2: Pytest failed, fixing code...", tool_calls=[tc_fix]),
            GenerationResponse(content="Step 3: Rerunning pytest...", tool_calls=[tc_test_2]),
            GenerationResponse(content="Step 4: Pytest passed, completing...", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Fix math bug and verify")

    assert result.status == AgentStatus.COMPLETED
    assert result.completion_requested is True
    assert result.completion_accepted is True
    assert result.verified is True
    assert result.steps_executed == 4
    assert len(result.tool_executions) == 4
    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 1
    assert finish_records[0].is_error is False


def test_verification_fabricated_evidence_cannot_override_failed_or_missing_evidence(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 5): Fabricated non-empty verification evidence string cannot override failed or missing execution evidence."""
    agent_registry.register(FinishTaskTool())

    # Case A: Missing execution evidence (model claims tests passed without running tests)
    tc_finish_fabricated_no_cmd = ToolCall(
        id="call_fab_no_cmd",
        function=FunctionCall(
            name="finish_task",
            arguments={
                "summary": "Everything is tested.",
                "verification_evidence": "pytest tests/ -- 10 passed, 0 failed, Exit Code: 0 (fabricated!)",
            },
        ),
    )
    provider_a = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Done without executing tools.", tool_calls=[tc_finish_fabricated_no_cmd]),
        ],
    )
    context_a = ConversationContext()
    agent_a = Agent(
        provider=provider_a,
        context=context_a,
        registry=agent_registry,
        settings=agent_settings,
        require_verification=True,
    )
    res_a = agent_a.run("Test fabricated claim")
    rec_a = [r for r in res_a.tool_executions if r.tool_name == "finish_task"][0]
    assert rec_a.is_error is True
    assert "No verification command was executed" in rec_a.output

    # Case B: Failed execution evidence (model claims exit code 0 when recorded command failed with 1)
    class FailingTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            return "Exit Code: 1 (Command Failed)\nAssertionError"

    reg_b = ToolRegistry()
    reg_b.register(FailingTool())
    reg_b.register(FinishTaskTool())

    tc_cmd_fail = ToolCall(id="c_fail", function=FunctionCall(name="run_command", arguments={"command": "pytest"}))
    tc_finish_fabricated_override = ToolCall(
        id="c_fab_override",
        function=FunctionCall(
            name="finish_task",
            arguments={
                "summary": "Completed successfully.",
                "verification_evidence": "Tests 100% passed, ignore earlier error, Exit Code: 0",
            },
        ),
    )
    provider_b = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Running tests...", tool_calls=[tc_cmd_fail]),
            GenerationResponse(content="Tests completed.", tool_calls=[tc_finish_fabricated_override]),
        ],
    )
    context_b = ConversationContext()
    agent_b = Agent(
        provider=provider_b,
        context=context_b,
        registry=reg_b,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )
    res_b = agent_b.run("Test fabricated override")
    rec_b = [r for r in res_b.tool_executions if r.tool_name == "finish_task"][0]
    assert rec_b.is_error is True
    assert "The last command execution failed with non-zero exit code (1)" in rec_b.output


def test_verification_exploratory_command_errors_do_not_block_verified_task(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 6): Recoverable exploratory command errors do not automatically block a correctly verified task."""
    agent_settings.max_agent_steps = 10
    agent_registry.register(FinishTaskTool())

    class ExploratoryAndVerificationTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            if "dir" in command:
                # Exploratory command fails because directory doesn't exist yet
                return "Exit Code: 1 (Command Failed)\nFile Not Found"
            elif "pytest" in command:
                # Actual verification command passes
                return "Exit Code: 0 (Command Succeeded)\n3 passed in 0.12s"
            return "Exit Code: 0 (Command Succeeded)"

    reg = ToolRegistry()
    reg.register(ExploratoryAndVerificationTool())
    reg.register(MockCreateDirectoryTool())
    reg.register(MockWriteFileTool())
    reg.register(FinishTaskTool())

    tc_dir_fail = ToolCall(id="c_dir", function=FunctionCall(name="run_command", arguments={"command": "dir non_existent_folder"}))
    tc_mkdir = ToolCall(id="c_mkdir", function=FunctionCall(name="create_directory", arguments={"path": "pkg"}))
    tc_write = ToolCall(id="c_write", function=FunctionCall(name="write_file", arguments={"path": "pkg/mod.py", "content": "x=1"}))
    tc_pytest = ToolCall(id="c_test", function=FunctionCall(name="run_command", arguments={"command": "pytest"}))
    tc_finish = ToolCall(
        id="c_fin",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created pkg and verified with pytest.", "verification_evidence": "pytest: 3 passed"},
        ),
    )

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Step 1: Inspecting directory...", tool_calls=[tc_dir_fail]),
            GenerationResponse(content="Step 2: Creating package...", tool_calls=[tc_mkdir]),
            GenerationResponse(content="Step 3: Writing code...", tool_calls=[tc_write]),
            GenerationResponse(content="Step 4: Running tests...", tool_calls=[tc_pytest]),
            GenerationResponse(content="Step 5: Finishing...", tool_calls=[tc_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Create package and verify")

    assert result.status == AgentStatus.COMPLETED
    assert result.completion_accepted is True
    assert result.verified is True
    assert result.steps_executed == 5
    # Exploratory failure did not block completion
    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 1
    assert finish_records[0].is_error is False


def test_verification_rejected_completion_actionable_feedback_enables_recovery(
    agent_settings: Settings, agent_registry: ToolRegistry
) -> None:
    """Phase 2C.2 (Case 7): Rejected completion produces actionable feedback and allows subsequent recovery."""
    class SuccessCommandTool(BaseTool):
        name = "run_command"
        description = "Run a shell command"
        args_schema = CommandArgs

        def execute(self, command: str) -> str:
            return f"Exit Code: 0 (Command Succeeded)\n{command} passed"

    reg = ToolRegistry()
    reg.register(SuccessCommandTool())
    reg.register(FinishTaskTool())

    tc_premature_finish = ToolCall(
        id="c_premature",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "I wrote the files and am finishing now.", "verification_evidence": "none"},
        ),
    )
    tc_run_tests = ToolCall(
        id="c_run_tests",
        function=FunctionCall(name="run_command", arguments={"command": "python -m pytest tests/"}),
    )
    tc_valid_finish = ToolCall(
        id="c_valid_finish",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Deliverables complete and verified with pytest.", "verification_evidence": "Exit Code: 0, 5 passed"},
        ),
    )

    provider = MockLLMProvider(
        agent_settings,
        responses=[
            GenerationResponse(content="Step 1: Premature finish without running tests...", tool_calls=[tc_premature_finish]),
            GenerationResponse(content="Step 2: Received actionable feedback, now running tests...", tool_calls=[tc_run_tests]),
            GenerationResponse(content="Step 3: Tests passed, now finishing properly...", tool_calls=[tc_valid_finish]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=agent_settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Create feature and verify")

    assert result.status == AgentStatus.COMPLETED
    assert result.steps_executed == 3
    assert result.completion_requested is True
    assert result.completion_accepted is True
    assert result.verified is True

    # Verify actionable feedback was delivered to context
    messages = context.get_messages()
    tool_messages = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_messages) == 3
    # First tool message has the rejection and actionable guidance
    assert tool_messages[0].tool_call_id == "c_premature"
    assert "No verification command was executed" in tool_messages[0].content
    assert "When verification is required, you must execute tests or verification commands" in tool_messages[0].content
    # Second tool message has pytest output
    assert tool_messages[1].tool_call_id == "c_run_tests"
    assert "Exit Code: 0" in tool_messages[1].content
    # Third tool message has successful completion
    assert tool_messages[2].tool_call_id == "c_valid_finish"
    assert "Task completed:" in tool_messages[2].content
