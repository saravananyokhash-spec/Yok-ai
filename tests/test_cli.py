"""Tests for YOK AI Click CLI interface and entry points."""

import ast
import builtins
import inspect
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Optional
from click.testing import CliRunner
import pytest

from yok_ai import __version__
from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
from yok_ai.cli import DEFAULT_CODING_AGENT_SYSTEM_PROMPT, main
from yok_ai.config import Settings
from yok_ai.exceptions import (
    ProviderConnectionError,
    ProviderError,
    WorkspaceSecurityError,
    YokAIError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.types import (
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    ToolCall,
)


@pytest.fixture(autouse=True)
def _cli_test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("YOK_REQUIRE_VERIFICATION", "false")


class DummyCliProvider(LLMProvider):
    """Dummy provider for CLI unit testing without Ollama network dependency."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.initialized = False
        self.closed = False
        self.requests: List[GenerationRequest] = []

    def initialize(self) -> None:
        self.initialized = True

    def close(self) -> None:
        self.closed = True

    def check_health(self) -> HealthStatus:
        return HealthStatus(is_healthy=True, service_reachable=True, model_installed=True)

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(is_healthy=True, response_time_ms=1.0)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if request.tools and any(t.function.name == "finish_task" for t in request.tools):
            return GenerationResponse(
                content="Task completed.",
                tool_calls=[
                    ToolCall(
                        id="call_cli_finish",
                        function=FunctionCall(
                            name="finish_task",
                            arguments={"summary": "Dummy response", "verification_evidence": "verified"},
                        ),
                    )
                ],
            )
        return GenerationResponse(content="Dummy response")


class LifecycleTrackingProvider(LLMProvider):
    """Instrumented LLMProvider tracking initialize/close calls and controlling generation."""

    def __init__(
        self,
        settings: Settings,
        responses: Optional[List[GenerationResponse]] = None,
    ) -> None:
        super().__init__(settings)
        self.init_count = 0
        self.close_count = 0
        self.generate_count = 0
        self.requests: List[GenerationRequest] = []
        self.responses: List[GenerationResponse] = list(responses) if responses else []
        self.fail_init_error: Optional[Exception] = None
        self.fail_close_error: Optional[Exception] = None
        self.fail_generate_error: Optional[Exception] = None

    def initialize(self) -> None:
        self.init_count += 1
        if self.fail_init_error:
            raise self.fail_init_error

    def close(self) -> None:
        self.close_count += 1
        if self.fail_close_error:
            raise self.fail_close_error

    def check_health(self) -> HealthStatus:
        return HealthStatus(is_healthy=True, service_reachable=True, model_installed=True)

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(is_healthy=True, response_time_ms=1.0)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.generate_count += 1
        self.requests.append(request)
        if self.fail_generate_error:
            raise self.fail_generate_error
        if self.responses:
            resp = self.responses.pop(0)
            if (
                request.tools
                and any(t.function.name == "finish_task" for t in request.tools)
                and not resp.has_tool_calls
                and resp.content
            ):
                return GenerationResponse(
                    content=resp.content,
                    tool_calls=[
                        ToolCall(
                            id="call_cli_finish",
                            function=FunctionCall(
                                name="finish_task",
                                arguments={"summary": resp.content, "verification_evidence": "verified"},
                            ),
                        )
                    ],
                )
            return resp
        if request.tools and any(t.function.name == "finish_task" for t in request.tools):
            return GenerationResponse(
                content="Task executed successfully.",
                tool_calls=[
                    ToolCall(
                        id="call_cli_finish",
                        function=FunctionCall(
                            name="finish_task",
                            arguments={"summary": "Task executed successfully.", "verification_evidence": "verified"},
                        ),
                    )
                ],
            )
        return GenerationResponse(content="Task executed successfully.")


# ===========================================================================
# 1. Existing Root and Chat Command Tests
# ===========================================================================

def test_cli_root_help() -> None:
    """Test that 'yok --help' displays description and available commands."""
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "YOK AI - An autonomous, native Python AI coding agent." in result.output
    assert "chat" in result.output
    assert "run" in result.output
    assert "--version" in result.output


def test_cli_version() -> None:
    """Test that 'yok --version' outputs the correct prog_name and version."""
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "YOK AI" in result.output
    assert __version__ in result.output


def test_chat_help() -> None:
    """Test that 'yok chat --help' documents all supported options."""
    runner = CliRunner()
    result = runner.invoke(main, ["chat", "--help"])
    assert result.exit_code == 0
    assert "-m, --model" in result.output
    assert "-s, --system-prompt" in result.output
    assert "--base-url" in result.output


def test_cli_invalid_command() -> None:
    """Test that unknown command produces error and non-zero exit code."""
    runner = CliRunner()
    result = runner.invoke(main, ["invalid-subcommand"])
    assert result.exit_code != 0
    assert "No such command" in result.output


def test_module_execution_help() -> None:
    """Test executing python -m yok_ai --help in a subprocess."""
    result = subprocess.run(
        [sys.executable, "-m", "yok_ai", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "YOK AI - An autonomous, native Python AI coding agent." in result.stdout
    assert "chat" in result.stdout
    assert "run" in result.stdout


def test_module_execution_chat_help() -> None:
    """Test executing python -m yok_ai chat --help in a subprocess."""
    result = subprocess.run(
        [sys.executable, "-m", "yok_ai", "chat", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--model" in result.stdout
    assert "--system-prompt" in result.stdout
    assert "--base-url" in result.stdout


def test_cli_chat_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test running chat with default settings and verify banner and cleanup."""
    captured_provider: List[DummyCliProvider] = []

    def mock_create_provider(settings: Settings) -> DummyCliProvider:
        prov = DummyCliProvider(settings)
        captured_provider.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["chat"], input="/exit\n")
    assert result.exit_code == 0
    assert "YOK AI - Interactive Chat" in result.output
    assert "qwen2.5:3b" in result.output
    assert "http://localhost:11434" in result.output
    assert "Goodbye!" in result.output

    assert len(captured_provider) == 1
    assert captured_provider[0].initialized is True
    assert captured_provider[0].closed is True
    assert captured_provider[0].settings.model_name == "qwen2.5:3b"
    assert captured_provider[0].settings.ollama_base_url == "http://localhost:11434"


def test_cli_chat_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that -m/--model overrides the default model."""
    captured_provider: List[DummyCliProvider] = []

    def mock_create_provider(settings: Settings) -> DummyCliProvider:
        prov = DummyCliProvider(settings)
        captured_provider.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["chat", "-m", "qwen2.5-coder:3b"], input="/exit\n")
    assert result.exit_code == 0
    assert "qwen2.5-coder:3b" in result.output
    assert captured_provider[0].settings.model_name == "qwen2.5-coder:3b"


def test_cli_chat_base_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that --base-url overrides the default Ollama base URL."""
    captured_provider: List[DummyCliProvider] = []

    def mock_create_provider(settings: Settings) -> DummyCliProvider:
        prov = DummyCliProvider(settings)
        captured_provider.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["chat", "--base-url", "http://remote-server:11434"], input="/exit\n")
    assert result.exit_code == 0
    assert "http://remote-server:11434" in result.output
    assert captured_provider[0].settings.ollama_base_url == "http://remote-server:11434"


def test_cli_chat_system_prompt_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that -s/--system-prompt configures initial system instructions."""
    from yok_ai.agent.chat import ChatSession

    captured_sessions: List[ChatSession] = []
    original_init = ChatSession.__init__

    def spy_init(self: ChatSession, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        captured_sessions.append(self)

    monkeypatch.setattr(ChatSession, "__init__", spy_init)
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: DummyCliProvider(s))

    runner = CliRunner()
    result = runner.invoke(main, ["chat", "-s", "You are an expert engineer"], input="/exit\n")
    assert result.exit_code == 0
    assert len(captured_sessions) == 1
    assert captured_sessions[0].context.system_prompt == "You are an expert engineer"


def test_cli_chat_provider_initialization_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that provider initialization failure raises a clean ClickException."""
    class FailingInitProvider(DummyCliProvider):
        def initialize(self) -> None:
            raise ProviderConnectionError("Failed to connect to local Ollama daemon")

    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: FailingInitProvider(s))

    runner = CliRunner()
    result = runner.invoke(main, ["chat"])
    assert result.exit_code == 1
    assert "Error: Failed to connect to local Ollama daemon" in result.output


def test_cli_chat_provider_cleanup_on_exceptional_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that provider is properly cleaned up even if ChatSession raises an error."""
    captured_provider: List[DummyCliProvider] = []

    def mock_create_provider(settings: Settings) -> DummyCliProvider:
        prov = DummyCliProvider(settings)
        captured_provider.append(prov)
        return prov

    def mock_run(self: Any) -> None:
        raise YokAIError("Simulated session failure")

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)
    monkeypatch.setattr("yok_ai.agent.chat.ChatSession.run", mock_run)

    runner = CliRunner()
    result = runner.invoke(main, ["chat"])
    assert result.exit_code == 1
    assert "Error: Simulated session failure" in result.output
    assert len(captured_provider) == 1
    assert captured_provider[0].closed is True


def test_cli_chat_configuration_error() -> None:
    """Test that invalid base URL configuration causes clean Click error."""
    runner = CliRunner()
    result = runner.invoke(main, ["chat", "--base-url", "ftp://invalid-scheme"])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "must use 'http' or 'https'" in result.output


# ===========================================================================
# 2. Phase 3.5.3: Command & Configuration Tests
# ===========================================================================

def test_cli_run_help() -> None:
    """Test that 'yok run --help' documents all supported options and security disclosures."""
    runner = CliRunner()
    result = runner.invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "Execute an autonomous task in the workspace using the ReAct agent." in result.output
    assert "-w, --workspace" in result.output
    assert "-m, --model" in result.output
    assert "--base-url" in result.output
    assert "--max-steps" in result.output
    assert "-y, --yes, --auto-approve" in result.output
    assert "-s, --system-prompt" in result.output
    normalized_help = " ".join(result.output.split())
    assert "Additional system instructions to compose with the default coding agent prompt." in normalized_help
    assert "Override default system instructions" not in result.output
    assert "WARNING: Shell commands" in result.output
    assert "current user permissions without" in result.output
    assert "sandboxing" in result.output


def test_cli_run_missing_task_argument() -> None:
    """Test that invoking 'yok run' without TASK argument produces standard Click usage error."""
    runner = CliRunner()
    result = runner.invoke(main, ["run"])
    assert result.exit_code != 0
    assert "Missing argument 'TASK'" in result.output


def test_cli_run_workspace_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that -w/--workspace configures the canonical workspace root."""
    custom_ws = tmp_path / "custom_workspace"
    custom_ws.mkdir()
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect workspace", "-w", str(custom_ws)])
    assert result.exit_code == 0
    assert len(captured_providers) == 1
    assert captured_providers[0].settings.workspace_root == custom_ws.resolve()
    assert str(custom_ws.resolve()) in result.output


def test_cli_run_default_workspace_displays_current_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that invoking yok run without --workspace displays and uses the resolved cwd."""
    monkeypatch.delenv("YOK_WORKSPACE_ROOT", raising=False)

    captured_settings: List[Settings] = []
    from yok_ai.config import load_settings as orig_load_settings

    def mock_load_settings(**kwargs: Any) -> Settings:
        s = orig_load_settings(**kwargs).model_copy(update={"workspace_root": None})
        captured_settings.append(s)
        return s

    monkeypatch.setattr("yok_ai.cli.load_settings", mock_load_settings)

    captured_registries: List[Any] = []
    orig_agent_init = Agent.__init__

    def spy_agent_init(self: Agent, *args: Any, **kwargs: Any) -> None:
        orig_agent_init(self, *args, **kwargs)
        captured_registries.append(self.registry)

    monkeypatch.setattr(Agent, "__init__", spy_agent_init)
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s))

    expected_cwd = Path.cwd().resolve()

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Default workspace task"])
    assert result.exit_code == 0
    # 1. Explicitly verify settings.workspace_root was None
    assert len(captured_settings) == 1
    assert captured_settings[0].workspace_root is None
    # 2. & 3. The banner displays the correct absolute resolved current working directory
    assert f"Workspace:      {expected_cwd}" in result.output
    # 4. Workspace tools receive the same effective workspace root
    assert len(captured_registries) == 1
    registry = captured_registries[0]
    list_tool = registry.get("list_directory")
    assert list_tool.validator.workspace_root == expected_cwd
    read_tool = registry.get("read_file")
    assert read_tool.validator.workspace_root == expected_cwd


def test_cli_run_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that -m/--model overrides configured model name."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect task", "-m", "qwen2.5-coder:7b"])
    assert result.exit_code == 0
    assert len(captured_providers) == 1
    assert captured_providers[0].settings.model_name == "qwen2.5-coder:7b"
    assert "qwen2.5-coder:7b" in result.output


def test_cli_run_base_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that --base-url overrides Ollama endpoint."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect task", "--base-url", "http://ollama-remote:11434"])
    assert result.exit_code == 0
    assert len(captured_providers) == 1
    assert captured_providers[0].settings.ollama_base_url == "http://ollama-remote:11434"
    assert "http://ollama-remote:11434" in result.output


def test_cli_run_max_steps_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that --max-steps overrides max_agent_steps."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect task", "--max-steps", "15"])
    assert result.exit_code == 0
    assert len(captured_providers) == 1
    assert captured_providers[0].settings.max_agent_steps == 15
    assert "Max Steps:      15" in result.output


def test_cli_run_invalid_max_steps_rejected() -> None:
    """Test that non-positive max-steps values are rejected with Click error and exit code 2."""
    runner = CliRunner()
    res_zero = runner.invoke(main, ["run", "Inspect task", "--max-steps", "0"])
    assert res_zero.exit_code == 2
    assert "max_steps must be greater than 0" in res_zero.output

    res_neg = runner.invoke(main, ["run", "Inspect task", "--max-steps", "-3"])
    assert res_neg.exit_code == 2
    assert "max_steps must be greater than 0" in res_neg.output


def test_cli_run_system_prompt_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that -s/--system-prompt passes custom system instructions composed with default prompt."""
    captured_contexts: List[ConversationContext] = []
    orig_init = ConversationContext.__init__

    def spy_ctx_init(self: ConversationContext, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        captured_contexts.append(self)

    monkeypatch.setattr(ConversationContext, "__init__", spy_ctx_init)
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect task", "-s", "Expert Python Auditor"])
    assert result.exit_code == 0
    assert len(captured_contexts) == 1
    assert "Expert Python Auditor" in captured_contexts[0].system_prompt
    assert "--- Additional User Instructions ---" in captured_contexts[0].system_prompt
    assert "You are YOK AI, an autonomous native Python coding agent" in captured_contexts[0].system_prompt


# ===========================================================================
# 3. Phase 3.5.3: Protected Tool Approval Tests
# ===========================================================================

def test_cli_run_approval_explicit_yes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that user entering 'y' approves protected tool execution."""
    tool_call = ToolCall(
        id="call_write_1",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "created_by_agent.txt", "content": "Approved Content"},
        ),
    )
    responses = [
        GenerationResponse(content="Writing output file...", tool_calls=[tool_call]),
        GenerationResponse(content="Task completed successfully after write."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Create file", "-w", str(tmp_path)], input="y\n")
    assert result.exit_code == 0
    assert "Approved: write_file" in result.output
    created_file = tmp_path / "created_by_agent.txt"
    assert created_file.exists()
    assert created_file.read_text(encoding="utf-8") == "Approved Content"
    assert "write_file (Approval: Approved, State: Completed successfully)" in result.output


def test_cli_run_approval_explicit_no(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that user entering 'n' denies protected tool execution."""
    tool_call = ToolCall(
        id="call_write_2",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "denied_file.txt", "content": "Should Not Exist"},
        ),
    )
    responses = [
        GenerationResponse(content="Attempting write...", tool_calls=[tool_call]),
        GenerationResponse(content="Understood, file write was skipped."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Create file", "-w", str(tmp_path)], input="n\n")
    assert result.exit_code == 0
    assert "Denied: write_file" in result.output
    created_file = tmp_path / "denied_file.txt"
    assert not created_file.exists()
    assert "write_file (Approval: Denied, State: Never started)" in result.output


def test_cli_run_approval_empty_input_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that pressing Enter (empty input) defaults to denying protected tool execution."""
    tool_call = ToolCall(
        id="call_write_3",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "default_denied.txt", "content": "Should Not Exist"},
        ),
    )
    responses = [
        GenerationResponse(content="Attempting write...", tool_calls=[tool_call]),
        GenerationResponse(content="Understood, denied."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Create file", "-w", str(tmp_path)], input="\n")
    assert result.exit_code == 0
    assert "Denied: write_file" in result.output
    assert not (tmp_path / "default_denied.txt").exists()


def test_cli_run_approval_eof_denies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that EOF on interactive approval input fails closed (denies execution)."""
    tool_call = ToolCall(
        id="call_write_4",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "eof_denied.txt", "content": "Should Not Exist"},
        ),
    )
    responses = [
        GenerationResponse(content="Attempting write...", tool_calls=[tool_call]),
        GenerationResponse(content="Handled EOF."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    # Empty input string simulates stream closure (EOF)
    result = runner.invoke(main, ["run", "Create file", "-w", str(tmp_path)], input="")
    assert result.exit_code == 0
    assert "[Input stream closed; execution denied]" in result.output
    assert not (tmp_path / "eof_denied.txt").exists()


def test_cli_run_approval_keyboard_interrupt_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that Ctrl+C (KeyboardInterrupt) at the approval prompt propagates and cancels task."""
    tool_call = ToolCall(
        id="call_write_5",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "abort.txt", "content": "Abort"},
        ),
    )
    responses = [
        GenerationResponse(content="Requesting write...", tool_calls=[tool_call]),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    def mock_input(prompt: str = "") -> str:
        raise KeyboardInterrupt()

    monkeypatch.setattr("builtins.input", mock_input)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Abortable task"])
    assert result.exit_code == 130
    assert "[Cancellation requested by user]" in result.output
    assert "Agent Execution Status:  cancelled" in result.output


def test_cli_run_auto_approve_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that --auto-approve / -y executes protected tools without interactive prompts."""
    tool_call = ToolCall(
        id="call_write_auto",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "auto_created.txt", "content": "Auto Approved Content"},
        ),
    )
    responses = [
        GenerationResponse(content="Writing automatically...", tool_calls=[tool_call]),
        GenerationResponse(content="Finished auto execution."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Auto task", "-w", str(tmp_path), "-y"])
    assert result.exit_code == 0
    created_file = tmp_path / "auto_created.txt"
    assert created_file.exists()
    assert created_file.read_text(encoding="utf-8") == "Auto Approved Content"
    assert "write_file (Approval: Approved, State: Completed successfully)" in result.output


def test_cli_run_auto_approve_warning_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that --auto-approve visibly displays security disclosures in startup banner."""
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Task with warning", "--auto-approve"])
    assert result.exit_code == 0
    assert "Auto-Approve:   ENABLED" in result.output
    assert "WARNING: Protected tools (directory creation, file writes, and shell execution) are" in result.output
    assert "Shell commands run with host privileges without sandboxing." in result.output


# ===========================================================================
# 4. Phase 3.5.3: Execution Outcomes & Result Formatting Tests
# ===========================================================================

def test_cli_run_normal_completion_exit_0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that normal task completion returns exit code 0 and displays response."""
    responses = [GenerationResponse(content="Task completed: All requirements satisfied.")]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Verify system"])
    assert result.exit_code == 0
    assert "Agent Execution Status:  completed" in result.output
    assert "Final Response:\nTask completed: All requirements satisfied." in result.output


def test_cli_run_max_steps_exceeded_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that exceeding step budget returns exit code 2 and warning."""
    tool_call = ToolCall(
        id="call_loop",
        function=FunctionCall(name="list_directory", arguments={"path": "."}),
    )
    # Return tool calls indefinitely so step budget exhausts
    responses = [
        GenerationResponse(content="Step 1 listing...", tool_calls=[tool_call]),
        GenerationResponse(content="Step 2 listing...", tool_calls=[tool_call]),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Looping task", "--max-steps", "1"])
    assert result.exit_code == 2
    assert "Agent Execution Status:  max_steps_exceeded" in result.output
    assert "Agent reached maximum execution steps" in result.output


def test_cli_run_cancellation_exit_130(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that cancellation during agent run maps to exit code 130."""
    prov = LifecycleTrackingProvider(Settings())
    prov.fail_generate_error = KeyboardInterrupt()

    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: prov)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Interrupted task"])
    assert result.exit_code == 130
    assert "Agent Execution Status:  cancelled" in result.output
    assert "Task execution cancelled by user." in result.output


def test_cli_run_agent_error_exit_1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that provider failure during agent execution returns exit code 1 and error details."""
    prov = LifecycleTrackingProvider(Settings())
    prov.fail_generate_error = ProviderError("Local Ollama daemon returned HTTP 500")

    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: prov)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Failing provider task"])
    assert result.exit_code == 1
    assert "Agent Execution Status:  error" in result.output
    assert "Local Ollama daemon returned HTTP 500" in result.output


def test_cli_run_tool_executions_displayed_accurately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that both safe and protected tool executions are reported accurately in summary."""
    sub_dir = tmp_path / "sub"
    sub_dir.mkdir()
    (sub_dir / "sample.txt").write_text("sample content", encoding="utf-8")

    tool_call_1 = ToolCall(
        id="call_list",
        function=FunctionCall(name="list_directory", arguments={"path": "."}),
    )
    tool_call_2 = ToolCall(
        id="call_read",
        function=FunctionCall(name="read_file", arguments={"path": "sub/sample.txt"}),
    )

    responses = [
        GenerationResponse(content="Listing dir...", tool_calls=[tool_call_1]),
        GenerationResponse(content="Reading file...", tool_calls=[tool_call_2]),
        GenerationResponse(content="Inspection finished."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect files", "-w", str(tmp_path)])
    assert result.exit_code == 0
    assert "list_directory (Approval: N/A, State: Completed successfully)" in result.output
    assert "read_file (Approval: N/A, State: Completed successfully)" in result.output
    assert "Steps Executed:          3" in result.output


def test_cli_run_yok_ai_error_concise_cli_error() -> None:
    """Test that pre-run domain errors (e.g. invalid workspace) produce clean Click error and exit 1."""
    runner = CliRunner()
    nonexistent = Path("/nonexistent/directory/that/does/not/exist/at/all")
    result = runner.invoke(main, ["run", "Inspect", "-w", str(nonexistent)])
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Workspace root directory does not exist" in result.output
    assert "Traceback" not in result.output


# ===========================================================================
# 5. Phase 3.5.3: Provider Lifecycle & Close Count Regression Tests
# ===========================================================================

def test_cli_run_keyboard_interrupt_before_provider_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that Ctrl+C before provider creation exits 130 and causes 0 close calls."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    def mock_load_settings(**kwargs: Any) -> Settings:
        raise KeyboardInterrupt()

    monkeypatch.setattr("yok_ai.cli.load_settings", mock_load_settings)
    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Early interrupt"])
    assert result.exit_code == 130
    assert "Execution interrupted by user." in result.output
    assert len(captured_providers) == 0


def test_cli_run_keyboard_interrupt_during_provider_initialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that Ctrl+C during provider initialization results in exactly one close call."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        prov.fail_init_error = KeyboardInterrupt()
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Init interrupt"])
    assert result.exit_code == 130
    assert "Execution interrupted by user." in result.output
    assert len(captured_providers) == 1
    assert captured_providers[0].init_count == 1
    assert captured_providers[0].close_count == 1  # Guaranteed exactly once by LLMProvider.__enter__


def test_cli_run_provider_initialization_failure_closes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that provider initialization failure closes provider exactly once and exits 1."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        prov.fail_init_error = ProviderConnectionError("Ollama daemon offline at http://localhost:11434")
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Init failure"])
    assert result.exit_code == 1
    assert "Error: Ollama daemon offline" in result.output
    assert len(captured_providers) == 1
    assert captured_providers[0].close_count == 1


def test_cli_run_keyboard_interrupt_during_agent_execution_closes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that Ctrl+C during agent execution preserves CANCELLED status and closes provider exactly once."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        prov.fail_generate_error = KeyboardInterrupt()
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Agent interrupt"])
    assert result.exit_code == 130
    assert "Agent Execution Status:  cancelled" in result.output
    assert len(captured_providers) == 1
    assert captured_providers[0].close_count == 1


def test_cli_run_normal_completion_closes_provider_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that normal completion closes provider exactly once."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Normal task"])
    assert result.exit_code == 0
    assert len(captured_providers) == 1
    assert captured_providers[0].close_count == 1


def test_cli_run_max_steps_closes_provider_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that reaching maximum steps closes provider exactly once."""
    captured_providers: List[LifecycleTrackingProvider] = []
    tool_call = ToolCall(
        id="call_max",
        function=FunctionCall(name="list_directory", arguments={"path": "."}),
    )
    responses = [GenerationResponse(content="Listing...", tool_calls=[tool_call])]

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings, responses=responses)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Max steps task", "--max-steps", "1"])
    assert result.exit_code == 2
    assert len(captured_providers) == 1
    assert captured_providers[0].close_count == 1


def test_cli_run_provider_runtime_failure_closes_provider_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that runtime provider error closes provider exactly once and returns exit 1."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        prov.fail_generate_error = ProviderError("Inference crashed")
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Runtime failure task"])
    assert result.exit_code == 1
    assert len(captured_providers) == 1
    assert captured_providers[0].close_count == 1


def test_cli_run_provider_teardown_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that provider teardown failure exits 1, reports error, and does not report success."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        prov.fail_close_error = ProviderError("Socket release failed on teardown")
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Teardown error task"])
    assert result.exit_code == 1
    assert "Error: Socket release failed on teardown" in result.output
    assert "Execution Summary" not in result.output
    assert len(captured_providers) == 1
    assert captured_providers[0].close_count == 1


def test_no_direct_cli_provider_close_calls() -> None:
    """Static AST verification that src/yok_ai/cli.py never directly invokes provider.close()."""
    cli_source_path = Path(__file__).resolve().parent.parent / "src" / "yok_ai" / "cli.py"
    tree = ast.parse(cli_source_path.read_text(encoding="utf-8"))

    direct_close_calls: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "close":
                # Report any direct .close() call on an object
                if isinstance(node.func.value, ast.Name):
                    direct_close_calls.append(f"{node.func.value.id}.close() on line {node.lineno}")

    assert not direct_close_calls, f"Found prohibited direct close() call in cli.py: {direct_close_calls}"


# ===========================================================================
# 6. Phase 3.5.4: Reliability, Prompts, and Verification Notice Tests
# ===========================================================================

def test_cli_run_default_coding_agent_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that yok run with no -s uses DEFAULT_CODING_AGENT_SYSTEM_PROMPT including all directives."""
    captured_contexts: List[ConversationContext] = []
    orig_init = ConversationContext.__init__

    def spy_ctx_init(self: ConversationContext, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        captured_contexts.append(self)

    monkeypatch.setattr(ConversationContext, "__init__", spy_ctx_init)
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect workspace task"])
    assert result.exit_code == 0
    assert len(captured_contexts) == 1
    prompt = captured_contexts[0].system_prompt or ""
    assert prompt == DEFAULT_CODING_AGENT_SYSTEM_PROMPT
    assert "### 1. Understand the Task" in prompt
    assert "### 2. Inspect Before Modifying" in prompt
    assert "### 3. Choose the Correct Tool" in prompt
    assert "### 4. Raw Source-Code Generation" in prompt
    assert "### 5. Shell Command Outcome Interpretation" in prompt
    assert "### 6. Mandatory Command Failure Recovery" in prompt
    assert "### 7. Handle Tool and Filesystem Errors Robustly" in prompt
    assert "### 8. Verify Deliverables and Report Honestly" in prompt
    assert "### 9. Use Windows-Compatible Commands" in prompt
    assert "### 10. Respect Security" in prompt


def test_cli_run_custom_prompt_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that yok run -s composes default instructions with user prompt verbatim without duplication or stripping."""
    captured_contexts: List[ConversationContext] = []
    orig_init = ConversationContext.__init__

    def spy_ctx_init(self: ConversationContext, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        captured_contexts.append(self)

    monkeypatch.setattr(ConversationContext, "__init__", spy_ctx_init)
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s))

    runner = CliRunner()
    # 1. Custom prompt with leading/internal indentation preserved exactly unchanged
    custom_text = "  Indented instructions line 1\n    Indented line 2"
    result = runner.invoke(main, ["run", "Task", "-s", custom_text])
    assert result.exit_code == 0
    assert len(captured_contexts) == 1
    prompt = captured_contexts[0].system_prompt or ""
    assert prompt.startswith(DEFAULT_CODING_AGENT_SYSTEM_PROMPT)
    assert f"\n\n--- Additional User Instructions ---\n{custom_text}" in prompt
    assert prompt.count("--- Additional User Instructions ---") == 1

    # 2. Whitespace-only custom prompt falls back to default prompt
    result_ws = runner.invoke(main, ["run", "Task", "-s", "   \t\n  "])
    assert result_ws.exit_code == 0
    assert len(captured_contexts) == 2
    assert captured_contexts[1].system_prompt == DEFAULT_CODING_AGENT_SYSTEM_PROMPT


def test_build_effective_system_prompt_direct() -> None:
    """Test _build_effective_system_prompt directly preserves custom prompt verbatim without stripping."""
    from yok_ai.cli import _build_effective_system_prompt

    # None or whitespace only returns default
    assert _build_effective_system_prompt(None) == DEFAULT_CODING_AGENT_SYSTEM_PROMPT
    assert _build_effective_system_prompt("   \n\t  ") == DEFAULT_CODING_AGENT_SYSTEM_PROMPT

    # Verbatim preservation with leading/trailing whitespace intact
    custom = "  \n  Line 1\n    Line 2\n  "
    effective = _build_effective_system_prompt(custom)
    expected = f"{DEFAULT_CODING_AGENT_SYSTEM_PROMPT}\n\n--- Additional User Instructions ---\n{custom}"
    assert effective == expected


def test_cli_chat_prompt_not_composed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that yok chat does not compose DEFAULT_CODING_AGENT_SYSTEM_PROMPT into its context."""
    from yok_ai.agent.chat import ChatSession

    captured_sessions: List[ChatSession] = []
    original_init = ChatSession.__init__

    def spy_init(self: ChatSession, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        captured_sessions.append(self)

    monkeypatch.setattr(ChatSession, "__init__", spy_init)
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: DummyCliProvider(s))

    runner = CliRunner()
    # 1. With -s
    result = runner.invoke(main, ["chat", "-s", "Direct chat instruction"], input="/exit\n")
    assert result.exit_code == 0
    assert captured_sessions[0].context.system_prompt == "Direct chat instruction"
    assert "--- Additional User Instructions ---" not in (captured_sessions[0].context.system_prompt or "")
    assert "You are YOK AI, an autonomous native Python coding agent" not in (captured_sessions[0].context.system_prompt or "")

    # 2. Without -s
    result_default = runner.invoke(main, ["chat"], input="/exit\n")
    assert result_default.exit_code == 0
    assert captured_sessions[1].context.system_prompt is None


def test_cli_run_completion_verification_notice_displayed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that completed tasks display status, loop finish state, and updated task verification notice."""
    responses = [GenerationResponse(content="I completed the task and verified deliverables.")]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Build feature"])
    assert result.exit_code == 0
    assert "Agent Execution Status:  completed" in result.output
    assert "Execution Loop:          Finished (assistant returned terminal response)" in result.output
    assert "[Task Verification Notice]" in result.output
    assert "The framework does not independently verify task requirements." in result.output
    assert "Users should review tool execution records and the final response before relying on completion claims." in result.output


def test_cli_run_model_recovery_from_tool_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that CLI accurately executes and records tool error recovery across multiple steps."""
    tc_fail = ToolCall(
        id="call_read_fail",
        function=FunctionCall(name="read_file", arguments={"path": "nonexistent_file.txt"}),
    )
    tc_ok = ToolCall(
        id="call_mkdir_ok",
        function=FunctionCall(name="create_directory", arguments={"path": "recovered_folder"}),
    )
    responses = [
        GenerationResponse(content="Reading file...", tool_calls=[tc_fail]),
        GenerationResponse(content="Read failed. Creating directory instead...", tool_calls=[tc_ok]),
        GenerationResponse(content="Task recovered successfully and folder was created."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses))

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Recover from failure", "-w", str(tmp_path), "-y"])
    assert result.exit_code == 0
    assert "Agent Execution Status:  completed" in result.output
    assert "Execution Loop:          Finished" in result.output
    assert "read_file (Approval: N/A, State: Completed with error)" in result.output
    assert "create_directory (Approval: Approved, State: Completed successfully)" in result.output
    assert (tmp_path / "recovered_folder").is_dir()
    assert "[Task Verification Notice]" in result.output
    # Advisory warning is displayed because read_file failed
    assert "WARNING: One or more tool executions failed during this task run." in result.output
    assert "Review the execution history to determine whether those failures were recovered" in result.output


def test_cli_run_prompt_contains_reciprocal_and_honesty_directives() -> None:
    """Verify that DEFAULT_CODING_AGENT_SYSTEM_PROMPT includes all Phase 3.5.5.2 requirements."""
    prompt = DEFAULT_CODING_AGENT_SYSTEM_PROMPT

    # 1. Reciprocal file/directory selection guidance
    assert "Never use `write_file` to create a directory." in prompt
    assert "Never use `create_directory` to create a regular file." in prompt

    # 2. Concrete examples
    assert "my_project/main.py" in prompt
    assert "my_project/README.md" in prompt
    assert "my_project/config.json" in prompt
    assert ".github" in prompt

    # 3. Parent directory guidance
    assert "create_parents=True" in prompt
    assert "Do not call `create_directory` merely to prepare a parent directory for a file" in prompt

    # 4. Error recovery discipline
    assert "Read the complete error." in prompt
    assert "Identify the failed operation and affected path." in prompt
    assert "target is an existing directory" in prompt
    assert "The requested file was NOT created." in prompt
    assert "Do not claim the file exists." in prompt

    # 5. Evidence-based reporting & honesty
    assert "Never claim a file or directory was created unless the relevant tool operation succeeded." in prompt
    assert "A failed tool call is never proof of successful creation." in prompt
    assert "If an error remains unresolved, identify the affected deliverable as incomplete." in prompt


def test_cli_run_completed_with_failed_tools_displays_advisory_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test advisory warning display behavior for COMPLETED runs with and without failed tool records."""
    # Case 1: COMPLETED with no tool failures -> NO warning displayed
    runner = CliRunner()
    responses_clean = [
        GenerationResponse(
            content="Listing files...",
            tool_calls=[ToolCall(id="c_clean", function=FunctionCall(name="list_directory", arguments={"path": "."}))],
        ),
        GenerationResponse(content="Done with clean listing."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses_clean))
    res_clean = runner.invoke(main, ["run", "Clean task"])
    assert res_clean.exit_code == 0
    assert "Agent Execution Status:  completed" in res_clean.output
    assert "WARNING: One or more tool executions failed during this task run." not in res_clean.output
    assert "[Task Verification Notice]" in res_clean.output

    # Case 2: COMPLETED with unrecovered tool failure -> advisory warning IS displayed
    responses_failed = [
        GenerationResponse(
            content="Reading missing file...",
            tool_calls=[ToolCall(id="c_fail", function=FunctionCall(name="read_file", arguments={"path": "nonexistent.txt"}))],
        ),
        GenerationResponse(content="I could not read the file. Terminating."),
    ]
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: LifecycleTrackingProvider(s, responses=responses_failed))
    res_failed = runner.invoke(main, ["run", "Failing task"])
    assert res_failed.exit_code == 0  # Exit code remains 0 per ReAct loop completion contract
    assert "Agent Execution Status:  completed" in res_failed.output
    assert "WARNING: One or more tool executions failed during this task run." in res_failed.output
    assert "Review the execution history to determine whether those failures were recovered" in res_failed.output
    assert "[Task Verification Notice]" in res_failed.output


# ===========================================================================
# 7. Milestone 1: Raw Code Generation, Command Interpretation & Recovery Tests
# ===========================================================================

def test_cli_run_prompt_contains_raw_source_generation_directives() -> None:
    """Verify that DEFAULT_CODING_AGENT_SYSTEM_PROMPT includes Section 3.A raw source code generation rules."""
    prompt = DEFAULT_CODING_AGENT_SYSTEM_PROMPT

    # 1. No markdown fences in non-markdown source files
    assert "Raw Source-Code Generation (No Markdown Fences in Code Files)" in prompt
    assert "When calling `write_file`, provide actual, raw file contents only." in prompt
    assert "Never wrap Python source code or configuration files in Markdown code fences" in prompt
    assert "Never include explanatory prose, conversational filler, or markdown commentary outside the file content." in prompt
    assert "Never include opening or closing Markdown fences in `.py`, `.json`, `.toml`, `.yaml`, or other non-markdown source files." in prompt

    # 2. Markdown documentation exception
    assert "Markdown documentation files (`.md`) may contain Markdown formatting because Markdown is their actual format." in prompt

    # 3. Valid Python syntax, proper imports, genuine pytest test functions
    assert "Ensure generated source code is syntactically valid Python:" in prompt
    assert "Use proper indentation and valid import statements consistent with the actual project structure." in prompt
    assert "For pytest test files, define genuine test functions beginning with `test_`" in prompt
    assert "Never write test assertions at module-import level as a substitute for test functions." in prompt

    # 4. Inspection after writing
    assert "Before writing a file, determine the intended file format and content." in prompt
    assert "After writing important files, inspect their actual contents using `read_file` to confirm valid formatting and content." in prompt


def test_cli_run_prompt_contains_command_interpretation_and_recovery_directives() -> None:
    """Verify that DEFAULT_CODING_AGENT_SYSTEM_PROMPT includes Section 3.B and 3.C command outcome interpretation & failure recovery rules."""
    prompt = DEFAULT_CODING_AGENT_SYSTEM_PROMPT

    # 1. Tool success vs command success distinction
    assert "Shell Command Outcome Interpretation" in prompt
    assert "Carefully distinguish tool execution success from command/program success:" in prompt
    assert "A successful `run_command` tool call only means the shell launched and completed the process." in prompt

    # 2. Exit code interpretation rules
    assert "`Exit Code: 0` = process/command succeeded." in prompt
    assert "Non-zero exit code (e.g., 1, 2, 127) = process/command failed or tests failed." in prompt
    assert "Unknown or missing exit code = command outcome is unverified." in prompt
    assert "Never interpret a successful `run_command` invocation as proof that the executed program succeeded." in prompt

    # 3. Pytest summary and zero collected tests warning
    assert "For pytest, inspect the summary line for test execution (e.g., `X passed`, `Y failed`)." in prompt
    assert "Crucial: Ensure tests actually executed. If pytest outputs `collected 0 items` or `no tests ran`, this is NOT a successful test run." in prompt
    assert "Zero collected tests must not be reported as a successful test run." in prompt

    # 4. Mandatory failure recovery discipline
    assert "Mandatory Command Failure Recovery" in prompt
    assert "When a command returns a non-zero exit code or error output:" in prompt
    assert "Read the complete available stdout and stderr to identify the actual failure." in prompt
    assert "Determine which files, operations, or syntax/assertion errors are involved." in prompt
    assert "Inspect relevant source files using `read_file` before making modifications." in prompt
    assert "Identify the root cause rather than guessing." in prompt
    assert "Apply the smallest safe correction using `write_file`." in prompt
    assert "Rerun the exact failed command, using the correct working directory and arguments." in prompt
    assert "Verify the new exit code is 0 and tests pass." in prompt

    # 5. Dishonesty prohibitions
    assert "Never claim a test passed merely because pytest was launched." in prompt
    assert "Never claim a bug was fixed merely because a file was written without rerunning the command and verifying exit code 0." in prompt


def test_cli_run_help_system_prompt_composition_text() -> None:
    """Verify that yok run --help accurately communicates system prompt composition rather than overriding."""
    runner = CliRunner()
    result = runner.invoke(main, ["run", "--help"])
    assert result.exit_code == 0
    assert "-s, --system-prompt" in result.output
    normalized_output = " ".join(result.output.split())
    assert "Additional system instructions to compose with the default coding agent prompt." in normalized_output
    # Must NOT claim to override default system instructions
    assert "Override default system instructions for the agent context." not in result.output


# ===========================================================================
# 8. Phase 2C.2: Explicit Completion & Verification Registration Tests
# ===========================================================================

def test_cli_registers_finish_task_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 2C.2: Verify that yok run registers FinishTaskTool by default."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Default completion test"])
    assert result.exit_code == 0
    assert len(captured_providers) == 1
    # Check that settings has enable_finish_tool enabled
    assert captured_providers[0].settings.enable_finish_tool is True
    # Check that generation request received finish_task tool
    req = captured_providers[0].requests[0]
    assert req.tools is not None
    tool_names = [t.function.name for t in req.tools]
    assert "finish_task" in tool_names


def test_cli_model_receives_finish_task_in_tool_definitions_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2C.2: Verify that model receives valid finish_task schema with summary and verification_evidence."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "Inspect tool definitions"])
    assert result.exit_code == 0
    req = captured_providers[0].requests[0]
    assert req.tools is not None
    finish_defs = [t for t in req.tools if t.function.name == "finish_task"]
    assert len(finish_defs) == 1
    fn = finish_defs[0].function
    assert "summary" in fn.parameters.get("properties", {})
    assert "verification_evidence" in fn.parameters.get("properties", {})
    assert "summary" in fn.parameters.get("required", [])


def test_cli_default_system_prompt_matches_registered_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2C.2: Default prompt mentions finish_task; --no-require-finish omits it."""
    captured_contexts: List[ConversationContext] = []
    original_init = ConversationContext.__init__

    def spy_init(self: ConversationContext, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        captured_contexts.append(self)

    monkeypatch.setattr(ConversationContext, "__init__", spy_init)
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()

    # Case 1: Default execution includes finish_task in prompt and tools
    res_default = runner.invoke(main, ["run", "Default prompt test"])
    assert res_default.exit_code == 0
    prompt_default = captured_contexts[0].system_prompt or ""
    assert "finish_task" in prompt_default
    assert "### 11. Explicit Task Completion" in prompt_default
    assert any(t.function.name == "finish_task" for t in captured_providers[0].requests[0].tools or [])

    # Case 2: --no-require-finish excludes finish_task from prompt and tools
    res_no_finish = runner.invoke(main, ["run", "--no-require-finish", "No finish test"])
    assert res_no_finish.exit_code == 0
    prompt_no_finish = captured_contexts[1].system_prompt or ""
    assert "finish_task" not in prompt_no_finish
    assert "### 11. Explicit Task Completion" not in prompt_no_finish
    assert not any(t.function.name == "finish_task" for t in captured_providers[1].requests[0].tools or [])


def test_cli_backward_compatibility_no_require_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2C.2: --no-require-finish restores legacy plain-text completion without finish_task."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(
            settings,
            responses=[GenerationResponse(content="Legacy plain text completion.")],
        )
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--no-require-finish", "Legacy run"])
    assert result.exit_code == 0
    assert "Agent Execution Status:  completed" in result.output
    assert "Final Response:\nLegacy plain text completion." in result.output
    # finish_task was not registered
    req = captured_providers[0].requests[0]
    assert not any(t.function.name == "finish_task" for t in req.tools or [])


def test_cli_backward_compatibility_no_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2C.2: --no-verify disables mandatory verification command requirement."""
    captured_providers: List[LifecycleTrackingProvider] = []

    def mock_create_provider(settings: Settings) -> LifecycleTrackingProvider:
        prov = LifecycleTrackingProvider(settings)
        captured_providers.append(prov)
        return prov

    monkeypatch.setattr("yok_ai.cli.create_provider", mock_create_provider)

    runner = CliRunner()
    result = runner.invoke(main, ["run", "--no-verify", "Unverified task"])
    assert result.exit_code == 0
    assert captured_providers[0].settings.require_verification is False



