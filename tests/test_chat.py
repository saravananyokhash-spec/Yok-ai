"""Comprehensive tests for ChatSession multi-turn interactive conversation."""

import io
from typing import Any, List, Optional
import pytest

from yok_ai.agent.chat import ChatSession
from yok_ai.agent.context import ConversationContext
from yok_ai.config import Settings
from yok_ai.exceptions import (
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.types import (
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Role,
    ToolCall,
)


class MockLLMProvider(LLMProvider):
    """Mock LLMProvider that records requests and returns pre-configured responses."""

    def __init__(
        self,
        settings: Settings,
        responses: Optional[List[Any]] = None,
    ) -> None:
        super().__init__(settings)
        self.responses: List[Any] = list(responses) if responses else []
        self.requests: List[GenerationRequest] = []
        self.initialized: bool = False
        self.closed: bool = False

    def initialize(self) -> None:
        self.initialized = True

    def close(self) -> None:
        self.closed = True

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            is_healthy=True,
            service_reachable=True,
            model_installed=True,
            status_message="Healthy",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(
            is_healthy=True,
            test_prompt="ping",
            response_time_ms=5.0,
            status_message="OK",
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.responses:
            return GenerationResponse(content="Default mock response")
        resp = self.responses.pop(0)
        if isinstance(resp, BaseException):
            raise resp
        return resp


@pytest.fixture
def default_settings() -> Settings:
    return Settings(
        app_name="YOK AI",
        model_name="qwen2.5:3b",
        ollama_base_url="http://localhost:11434",
    )


def test_welcome_banner(default_settings: Settings) -> None:
    """Test that ChatSession displays welcome banner with app name, model and endpoint."""
    provider = MockLLMProvider(default_settings)
    in_stream = io.StringIO("/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "YOK AI - Interactive Chat" in output
    assert "qwen2.5:3b" in output
    assert "http://localhost:11434" in output
    assert "/help" in output
    assert "Goodbye!" in output


def test_single_turn_success(default_settings: Settings) -> None:
    """Test a simple one-turn conversational exchange."""
    provider = MockLLMProvider(
        default_settings,
        responses=[GenerationResponse(content="Hello! How can I help you today?")],
    )
    in_stream = io.StringIO("Hello there\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "yok> Hello! How can I help you today?" in output

    messages = session.context.get_messages()
    assert len(messages) == 2
    assert messages[0].role == Role.USER
    assert messages[0].content == "Hello there"
    assert messages[1].role == Role.ASSISTANT
    assert messages[1].content == "Hello! How can I help you today?"


def test_multi_turn_history_preservation(default_settings: Settings) -> None:
    """Test that multiple turns accumulate history and include past messages in subsequent requests."""
    provider = MockLLMProvider(
        default_settings,
        responses=[
            GenerationResponse(content="Nice to meet you, Alice!"),
            GenerationResponse(content="Your name is Alice."),
        ],
    )
    in_stream = io.StringIO("My name is Alice\nWhat is my name?\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    # Verify requests sent to provider
    assert len(provider.requests) == 2

    # Request 1: Only turn 1 user message
    assert len(provider.requests[0].messages) == 1
    assert provider.requests[0].messages[0].role == Role.USER
    assert provider.requests[0].messages[0].content == "My name is Alice"

    # Request 2: Turn 1 (USER + ASSISTANT) + Turn 2 USER
    assert len(provider.requests[1].messages) == 3
    assert provider.requests[1].messages[0].role == Role.USER
    assert provider.requests[1].messages[0].content == "My name is Alice"
    assert provider.requests[1].messages[1].role == Role.ASSISTANT
    assert provider.requests[1].messages[1].content == "Nice to meet you, Alice!"
    assert provider.requests[1].messages[2].role == Role.USER
    assert provider.requests[1].messages[2].content == "What is my name?"

    # Context history has all 4 messages
    messages = session.context.get_messages()
    assert len(messages) == 4


def test_system_prompt_preservation(default_settings: Settings) -> None:
    """Test that system prompt is preserved across turns and prepended to all requests."""
    provider = MockLLMProvider(
        default_settings,
        responses=[GenerationResponse(content="Understood.")],
    )
    context = ConversationContext(system_prompt="You are a senior python developer.")
    in_stream = io.StringIO("Review my code\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        context=context,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    assert len(provider.requests) == 1
    req_msgs = provider.requests[0].messages
    assert len(req_msgs) == 2
    assert req_msgs[0].role == Role.SYSTEM
    assert req_msgs[0].content == "You are a senior python developer."
    assert req_msgs[1].role == Role.USER
    assert req_msgs[1].content == "Review my code"


def test_empty_and_whitespace_responses_rejected(default_settings: Settings) -> None:
    """Test that empty or whitespace-only assistant responses are rejected without committing to history."""
    provider = MockLLMProvider(
        default_settings,
        responses=[
            GenerationResponse(content=""),
            GenerationResponse(content="   \n\t  "),
        ],
    )
    in_stream = io.StringIO("turn 1\nturn 2\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert output.count("Error: Model returned an empty response") == 2
    # Neither turn should have modified context
    assert len(session.context.get_messages()) == 0


def test_unexpected_tool_calls_rejected(default_settings: Settings) -> None:
    """Test that unexpected tool calls in chat mode are rejected without modifying history."""
    tc = ToolCall(
        id="call-123",
        function=FunctionCall(name="bash", arguments={"command": "ls"}),
    )
    provider = MockLLMProvider(
        default_settings,
        responses=[
            GenerationResponse(
                content="Let me run that for you",
                tool_calls=[tc],
            )
        ],
    )
    in_stream = io.StringIO("Run bash command\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Error: Model returned unexpected tool calls in chat mode." in output
    assert len(session.context.get_messages()) == 0


def test_slash_help(default_settings: Settings) -> None:
    """Test that /help outputs available commands without invoking the provider."""
    provider = MockLLMProvider(default_settings)
    in_stream = io.StringIO("/help\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Available commands:" in output
    assert "/help" in output
    assert "/clear" in output
    assert "/exit" in output
    assert "/quit" in output
    # Provider was never called
    assert len(provider.requests) == 0


def test_slash_clear(default_settings: Settings) -> None:
    """Test that /clear purges turns while preserving the system prompt."""
    provider = MockLLMProvider(
        default_settings,
        responses=[GenerationResponse(content="Response before clear")],
    )
    context = ConversationContext(system_prompt="System instructions")
    in_stream = io.StringIO("Message 1\n/clear\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        context=context,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Conversation history cleared." in output

    messages = session.context.get_messages()
    assert len(messages) == 1
    assert messages[0].role == Role.SYSTEM
    assert messages[0].content == "System instructions"


def test_slash_exit_and_quit(default_settings: Settings) -> None:
    """Test that /exit and /quit terminate the session cleanly."""
    for cmd in ("/exit", "/quit"):
        provider = MockLLMProvider(default_settings)
        in_stream = io.StringIO(f"{cmd}\n")
        out_stream = io.StringIO()

        session = ChatSession(
            provider=provider,
            settings=default_settings,
            input_stream=in_stream,
            output_stream=out_stream,
        )
        session.run()
        assert "Goodbye!" in out_stream.getvalue()


def test_unknown_slash_command(default_settings: Settings) -> None:
    """Test that unknown slash commands display an error without calling the LLM."""
    provider = MockLLMProvider(default_settings)
    in_stream = io.StringIO("/unknown_cmd\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Unknown command '/unknown_cmd'. Type /help for available commands." in output
    assert len(provider.requests) == 0


def test_provider_connection_error(default_settings: Settings) -> None:
    """Test that ProviderConnectionError is handled gracefully and context is unaffected."""
    provider = MockLLMProvider(
        default_settings,
        responses=[ProviderConnectionError("Connection refused to 127.0.0.1:11434")],
    )
    in_stream = io.StringIO("Hello\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Error: Could not connect to provider" in output
    assert "Please verify that the configured LLM provider is available." in output
    assert len(session.context.get_messages()) == 0


def test_model_response_error(default_settings: Settings) -> None:
    """Test that ModelResponseError is handled gracefully."""
    provider = MockLLMProvider(
        default_settings,
        responses=[ModelResponseError("Malformed JSON in model response")],
    )
    in_stream = io.StringIO("Hello\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Error: Model response error" in output
    assert len(session.context.get_messages()) == 0


def test_provider_error(default_settings: Settings) -> None:
    """Test that generic ProviderError is handled gracefully."""
    provider = MockLLMProvider(
        default_settings,
        responses=[ProviderError("Request timed out after 120s")],
    )
    in_stream = io.StringIO("Hello\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Error: Provider error" in output
    assert len(session.context.get_messages()) == 0


def test_recovery_after_failed_turn(default_settings: Settings) -> None:
    """Test recovery after a failed turn, explicitly verifying that the failed message is absent from request 2."""
    provider = MockLLMProvider(
        default_settings,
        responses=[
            ProviderConnectionError("Temporary network glitch"),
            GenerationResponse(content="I am back online!"),
        ],
    )
    in_stream = io.StringIO("failed question\nsuccessful question\n/exit\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Error: Could not connect to provider" in output
    assert "yok> I am back online!" in output

    assert len(provider.requests) == 2
    # Request 1 contained the failed message
    assert len(provider.requests[0].messages) == 1
    assert provider.requests[0].messages[0].content == "failed question"

    # Crucial transactional recovery check:
    # Request 2 must NOT contain "failed question" in its history snapshot!
    assert len(provider.requests[1].messages) == 1
    assert provider.requests[1].messages[0].content == "successful question"

    # Context history must only contain the second turn
    messages = session.context.get_messages()
    assert len(messages) == 2
    assert messages[0].content == "successful question"
    assert messages[1].content == "I am back online!"


def test_eof_handling(default_settings: Settings) -> None:
    """Test that EOF on input stream terminates the session cleanly."""
    provider = MockLLMProvider(default_settings)
    in_stream = io.StringIO("")  # Immediate EOF
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Goodbye!" in output


def test_keyboard_interrupt_during_input(default_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that KeyboardInterrupt during input reading terminates session cleanly."""
    provider = MockLLMProvider(default_settings)

    class InterruptingStream:
        def readline(self) -> str:
            raise KeyboardInterrupt()

    out_stream = io.StringIO()
    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=InterruptingStream(),  # type: ignore[arg-type]
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Session interrupted. Exiting." in output


def test_keyboard_interrupt_during_generation(default_settings: Settings) -> None:
    """Test that KeyboardInterrupt during generation aborts the turn without modifying context."""
    provider = MockLLMProvider(
        default_settings,
        responses=[KeyboardInterrupt()],
    )
    in_stream = io.StringIO("Compute complex problem\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    session.run()

    output = out_stream.getvalue()
    assert "Session interrupted. Exiting." in output
    assert len(session.context.get_messages()) == 0


def test_unexpected_programming_exception_propagates(default_settings: Settings) -> None:
    """Test that unexpected programming exceptions from provider.generate() propagate instead of being swallowed."""
    provider = MockLLMProvider(
        default_settings,
        responses=[RuntimeError("Unexpected internal bug in provider")],
    )
    in_stream = io.StringIO("Trigger bug\n")
    out_stream = io.StringIO()

    session = ChatSession(
        provider=provider,
        settings=default_settings,
        input_stream=in_stream,
        output_stream=out_stream,
    )
    with pytest.raises(RuntimeError, match="Unexpected internal bug in provider"):
        session.run()

    # Verify context history is untouched
    assert len(session.context.get_messages()) == 0

