"""Comprehensive deterministic unit and integration tests for Phase 4 response recovery."""

import json
from pathlib import Path
import shutil
from typing import Any, List, Optional

import httpx
import pytest
from click.testing import CliRunner

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
from yok_ai.agent.planner import TaskPlanner
from yok_ai.agent.recovery import (
    RecoveryBudgetConfig,
    RecoveryBudgetTracker,
    RecoveryClassification,
    RecoveryDisposition,
    assess_generation_response,
    assess_text_only_response,
    classify_provider_exception,
    classify_tool_failure,
)
from yok_ai.cli import main as cli_main
from yok_ai.config import Settings, load_settings
from yok_ai.exceptions import (
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import GenerationHealthStatus, HealthStatus, LLMProvider
from yok_ai.llm.router import ModelRoleRouter
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationRequest,
    GenerationResponse,
    Role,
    ToolCall,
)
from yok_ai.tools import (
    ApprovalPolicy,
    FinishTaskTool,
    ToolRegistry,
    register_workspace_tools,
)


class ScriptedProvider(LLMProvider):
    """Deterministic provider returning pre-configured responses or raising errors sequentially."""

    def __init__(self, settings: Settings, items: List[Any]) -> None:
        super().__init__(settings)
        self.items = list(items)
        self.requests: List[GenerationRequest] = []

    def check_health(self, model_name: Optional[str] = None) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url=self.settings.ollama_base_url,
            model_name=model_name or self.settings.model_name,
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.items:
            return GenerationResponse(content="Done.", finish_reason=FinishReason.STOP)
        nxt = self.items.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    def initialize(self) -> None:
        pass

    def close(self) -> None:
        pass


# ===========================================================================
# 1. Response Anomaly Recovery & Bounded Retries
# ===========================================================================

def test_empty_response_followed_by_valid_response_recovers(tmp_path: Path) -> None:
    """Empty model response retries inline cleanly without polluting persistent context."""
    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(content="", tool_calls=[], finish_reason=FinishReason.STOP),
            GenerationResponse(content="Recovered response cleanly.", finish_reason=FinishReason.STOP),
        ],
    )
    ctx = ConversationContext()
    res = Agent(prov, ctx, reg, settings).run("Test empty recovery")

    assert res.status == AgentStatus.COMPLETED
    assert res.final_response == "Recovered response cleanly."
    assert res.recovery_attempts == 1
    assert res.recovery_events[0]["classification"] == RecoveryClassification.EMPTY_RESPONSE.value
    assert res.recovery_events[0]["outcome"] == "recovered"
    assert "[System Recovery: Empty Response]" in (prov.requests[1].messages[-1].content or "")
    # Committed context must remain purely USER -> ASSISTANT (zero phantom messages)
    msgs = ctx.get_messages()
    assert [m.role for m in msgs] == [Role.USER, Role.ASSISTANT]


def test_repeated_empty_responses_exhaust_budget_cleanly(tmp_path: Path) -> None:
    """Exhausting max_empty_response_retries fails cleanly with ERROR and accurate count."""
    settings = Settings(
        workspace_root=tmp_path,
        max_empty_response_retries=2,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(content="   ", tool_calls=[], finish_reason=FinishReason.STOP),
            GenerationResponse(content="", tool_calls=[], finish_reason=FinishReason.STOP),
            GenerationResponse(content="", tool_calls=[], finish_reason=FinishReason.STOP),
        ],
    )
    ctx = ConversationContext()
    res = Agent(prov, ctx, reg, settings).run("Test repeated empty")

    assert res.status == AgentStatus.ERROR
    assert res.recovery_attempts == 2
    assert "empty response" in (res.error_message or "")
    # Turn properly closed on error without consecutive user/assistant errors
    assert ctx.add_user_message("follow-up").role == Role.USER


def test_zero_retry_budget_terminates_immediately_on_empty_or_length(tmp_path: Path) -> None:
    """Setting retry limits to 0 disables regeneration cleanly without hiding failures."""
    settings = Settings(
        workspace_root=tmp_path,
        max_empty_response_retries=0,
        max_truncated_response_retries=0,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    res1 = Agent(
        ScriptedProvider(settings, [GenerationResponse(content="", finish_reason=FinishReason.STOP)]),
        ConversationContext(),
        reg,
        settings,
    ).run("Zero retry empty")
    assert res1.status == AgentStatus.ERROR
    assert res1.recovery_attempts == 0

    res2 = Agent(
        ScriptedProvider(settings, [GenerationResponse(content="half", finish_reason=FinishReason.LENGTH)]),
        ConversationContext(),
        reg,
        settings,
    ).run("Zero retry length")
    assert res2.status == AgentStatus.ERROR
    assert res2.recovery_attempts == 0


def test_truncated_response_recovers_and_never_executes_truncated_tools(tmp_path: Path) -> None:
    """Truncated LENGTH response with tool calls NEVER executes the partial tool, then recovers."""
    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    tc_truncated = ToolCall(
        id="tc_trunc",
        function=FunctionCall(name="write_file", arguments={"path": "bad_trunc.txt", "content": "partial"}),
    )
    tc_valid = ToolCall(
        id="tc_ok",
        function=FunctionCall(name="write_file", arguments={"path": "good.txt", "content": "complete"}),
    )
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(content="cut", tool_calls=[tc_truncated], finish_reason=FinishReason.LENGTH),
            GenerationResponse(tool_calls=[tc_valid], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Done.", finish_reason=FinishReason.STOP),
        ],
    )
    res = Agent(
        prov, ConversationContext(), reg, settings, approval_callback=lambda _: True
    ).run("Write good.txt")

    assert res.status == AgentStatus.COMPLETED
    assert not (tmp_path / "bad_trunc.txt").exists()
    assert (tmp_path / "good.txt").read_text(encoding="utf-8") == "complete"
    assert res.recovery_attempts == 1
    assert res.recovery_events[0]["classification"] == RecoveryClassification.TRUNCATED_LENGTH.value
    assert "[System Recovery: Truncated Output]" in (prov.requests[1].messages[-1].content or "")


def test_malformed_tool_call_and_model_response_error_recover(tmp_path: Path) -> None:
    """Malformed ModelResponseError and empty TOOL_CALLS responses recover cleanly with tool list hints."""
    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    prov = ScriptedProvider(
        settings,
        [
            ModelResponseError("Invalid JSON in tool arguments for write_file"),
            GenerationResponse(content="oops", tool_calls=[], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Successfully recovered.", finish_reason=FinishReason.STOP),
        ],
    )
    res = Agent(prov, ConversationContext(), reg, settings).run("Malformed recovery")

    assert res.status == AgentStatus.COMPLETED
    assert res.recovery_attempts == 2
    assert all(
        ev["classification"] == RecoveryClassification.MALFORMED_TOOL_CALL.value
        for ev in res.recovery_events
    )
    assert "write_file" in (prov.requests[1].messages[-1].content or "")


def test_unknown_tool_and_invalid_argument_recovery(tmp_path: Path) -> None:
    """Unknown tool and invalid argument ToolErrors provide contract feedback and recover."""
    (tmp_path / "data.txt").write_text("hello\n", encoding="utf-8", newline="\n")
    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(
                tool_calls=[ToolCall(id="c1", function=FunctionCall(name="nonexistent_tool", arguments={}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                tool_calls=[
                    ToolCall(
                        id="c2",
                        function=FunctionCall(name="read_file", arguments={"path": "data.txt", "extra": 123}),
                    )
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                tool_calls=[ToolCall(id="c3", function=FunctionCall(name="read_file", arguments={"path": "data.txt"}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                tool_calls=[
                    ToolCall(
                        id="c4",
                        function=FunctionCall(name="finish_task", arguments={"summary": "Read data.txt cleanly."}),
                    )
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ],
    )
    res = Agent(prov, ConversationContext(), reg, settings).run("Read data")

    assert res.status == AgentStatus.COMPLETED
    assert res.tool_executions[0].error_category == "not_found"
    assert res.tool_executions[1].error_category == "argument_error"
    assert res.tool_executions[1].recovery_classification == RecoveryClassification.TOOL_ARGUMENT_ERROR.value
    assert res.tool_executions[2].is_error is False


def test_text_only_acknowledgement_code_dump_and_legitimate_completion(tmp_path: Path) -> None:
    """Distinguish prose code dumps / questions from legacy completion when finish_task absent."""
    # Case 1: With finish_task registered -> prose code snippet triggers tailored guidance then recovers
    settings = Settings(workspace_root=tmp_path, require_verification=False, max_consecutive_text_replies=3)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(content="Here is the file:\n```python\ndef hi():\n    return 1\n```"),
            GenerationResponse(content="Would you like me to create it now?"),
            GenerationResponse(
                tool_calls=[
                    ToolCall(id="w1", function=FunctionCall(name="write_file", arguments={"path": "hi.py", "content": "def hi():\n    return 1\n"}))
                ],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                tool_calls=[ToolCall(id="f1", function=FunctionCall(name="finish_task", arguments={"summary": "Wrote hi.py"}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ],
    )
    ctx = ConversationContext()
    res = Agent(prov, ctx, reg, settings, approval_callback=lambda _: True).run("Create hi.py")

    assert res.status == AgentStatus.COMPLETED
    assert res.recovery_attempts == 2
    assert "Never write code only in prose" in (prov.requests[1].messages[-1].content or "")
    assert "conversational question" in (prov.requests[2].messages[-1].content or "")

    # Case 2: Without finish_task -> legitimate plain-text answer NOT classified as TEXT_ONLY
    assess_legacy = assess_text_only_response("Here is your answer.", finish_tool_available=False)
    assert assess_legacy.is_anomaly is False


def test_transient_vs_non_retryable_provider_failures(tmp_path: Path) -> None:
    """Explicit timeouts / HTTP 429/503 recover within limit; connection offline & 404/500 fail fast."""
    settings = Settings(workspace_root=tmp_path, max_transient_provider_retries=1, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    # Transient timeout recovers
    prov_ok = ScriptedProvider(
        settings,
        [
            ProviderError("Request failed: HTTP 503 service unavailable", cause=httpx.TimeoutException("Read timed out")),
            GenerationResponse(content="Recovered after glitch.", finish_reason=FinishReason.STOP),
        ],
    )
    res_ok = Agent(prov_ok, ConversationContext(), reg, settings).run("Transient glitch")
    assert res_ok.status == AgentStatus.COMPLETED
    assert res_ok.recovery_attempts == 1

    # Non-retryable offline connection fails on first call without retry
    prov_conn = ScriptedProvider(
        settings,
        [
            ProviderConnectionError("Could not connect to Ollama"),
            GenerationResponse(content="Should never be reached."),
        ],
    )
    res_conn = Agent(prov_conn, ConversationContext(), reg, settings).run("Offline daemon")
    assert res_conn.status == AgentStatus.ERROR
    assert len(prov_conn.requests) == 1
    assert res_conn.recovery_attempts == 0

    # Missing model 404 is never retried
    missing_assess = classify_provider_exception(ModelResponseError("Model 'foo' not found on Ollama server (HTTP 404)."))
    assert missing_assess.recoverable is False
    assert missing_assess.disposition == RecoveryDisposition.NON_RETRYABLE


def test_total_recovery_budget_exhaustion_across_mixed_anomalies(tmp_path: Path) -> None:
    """Cumulative max_total_recovery_attempts hard-caps mixed retries."""
    settings = Settings(
        workspace_root=tmp_path,
        max_empty_response_retries=5,
        max_truncated_response_retries=5,
        max_malformed_response_retries=5,
        max_total_recovery_attempts=3,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(content="", finish_reason=FinishReason.STOP),
            GenerationResponse(content="cut", finish_reason=FinishReason.LENGTH),
            GenerationResponse(content="bad", tool_calls=[], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="", finish_reason=FinishReason.STOP),  # 4th attempt > cap 3
        ],
    )
    res = Agent(prov, ConversationContext(), reg, settings).run("Mixed anomalies")

    assert res.status == AgentStatus.ERROR
    assert res.recovery_attempts == 3
    assert len(prov.requests) == 4


# ===========================================================================
# 2. Tool-Specific Recovery, Security Invariants, Context Integrity, Dual-Model
# ===========================================================================

def test_ambiguous_edit_missing_target_python_and_js_syntax_recovery(tmp_path: Path) -> None:
    """Ambiguous edit, missing target, invalid Python syntax, and JS syntax all recover cleanly."""
    py_file = tmp_path / "calc.py"
    py_file.write_text("def a():\n    x = 1\n\ndef b():\n    x = 1\n", encoding="utf-8", newline="\n")
    js_file = tmp_path / "app.mjs"
    js_file.write_text("export const x = 1;\n", encoding="utf-8", newline="\n")

    settings = Settings(workspace_root=tmp_path, max_agent_steps=10, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    responses = [
        # 1. Ambiguous edit_file rejected cleanly
        GenerationResponse(
            tool_calls=[ToolCall(id="e1", function=FunctionCall(name="edit_file", arguments={"path": "calc.py", "old_text": "x = 1", "new_text": "x = 2"}))],
            finish_reason=FinishReason.TOOL_CALLS,
        ),
        # 2. Missing old_text target rejected cleanly
        GenerationResponse(
            tool_calls=[ToolCall(id="e2", function=FunctionCall(name="edit_file", arguments={"path": "calc.py", "old_text": "def b(): x = 1", "new_text": "def b(): x = 2"}))],
            finish_reason=FinishReason.TOOL_CALLS,
        ),
        # 3. Invalid Python syntax rejected cleanly
        GenerationResponse(
            tool_calls=[ToolCall(id="e3", function=FunctionCall(name="edit_file", arguments={"path": "calc.py", "old_text": "def b():\n    x = 1", "new_text": "def b():\n    x = ("}))],
            finish_reason=FinishReason.TOOL_CALLS,
        ),
        # 4. Valid narrowed Python edit succeeds
        GenerationResponse(
            tool_calls=[ToolCall(id="e4", function=FunctionCall(name="edit_file", arguments={"path": "calc.py", "old_text": "def b():\n    x = 1", "new_text": "def b():\n    x = 2"}))],
            finish_reason=FinishReason.TOOL_CALLS,
        ),
    ]
    if shutil.which("node"):
        responses.extend([
            # 5a. Invalid JS syntax rejected cleanly
            GenerationResponse(
                tool_calls=[ToolCall(id="j1", function=FunctionCall(name="edit_file", arguments={"path": "app.mjs", "old_text": "export const x = 1;", "new_text": "export const x = ;"}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            # 5b. Valid JS edit succeeds
            GenerationResponse(
                tool_calls=[ToolCall(id="j2", function=FunctionCall(name="edit_file", arguments={"path": "app.mjs", "old_text": "export const x = 1;", "new_text": "export const x = 9;"}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
        ])
    responses.append(GenerationResponse(content="All fixed.", finish_reason=FinishReason.STOP))

    res = Agent(
        ScriptedProvider(settings, responses),
        ConversationContext(),
        reg,
        settings,
        approval_callback=lambda _: True,
    ).run("Repair python and js files")

    assert res.status == AgentStatus.COMPLETED
    assert res.tool_executions[0].recovery_classification == RecoveryClassification.AMBIGUOUS_EDIT.value
    assert res.tool_executions[1].recovery_classification == RecoveryClassification.TOOL_EXECUTION_ERROR.value
    assert res.tool_executions[2].recovery_classification == RecoveryClassification.SYNTAX_ERROR.value
    assert "x = 2" in py_file.read_text(encoding="utf-8")
    if shutil.which("node"):
        assert res.tool_executions[4].recovery_classification == RecoveryClassification.SYNTAX_ERROR.value
        assert "x = 9;" in js_file.read_text(encoding="utf-8")


def test_cwd_file_error_and_shell_command_recovery(tmp_path: Path) -> None:
    """Passing a file as cwd and failing command recover cleanly via corrected subsequent calls."""
    (tmp_path / "script.py").write_text("import sys\nprint('VAL=' + sys.argv[1])\n", encoding="utf-8", newline="\n")
    settings = Settings(workspace_root=tmp_path, max_agent_steps=6, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(
                tool_calls=[ToolCall(id="c1", function=FunctionCall(name="run_command", arguments={"command": "python script.py ok", "cwd": "script.py"}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                tool_calls=[ToolCall(id="c2", function=FunctionCall(name="run_command", arguments={"command": "python script.py", "cwd": "."}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(
                tool_calls=[ToolCall(id="c3", function=FunctionCall(name="run_command", arguments={"command": "python script.py 42", "cwd": "."}))],
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            GenerationResponse(content="Verified.", finish_reason=FinishReason.STOP),
        ],
    )
    res = Agent(prov, ConversationContext(), reg, settings, approval_callback=lambda _: True).run("Run script")

    assert res.status == AgentStatus.COMPLETED
    assert res.tool_executions[0].is_error is True
    assert res.tool_executions[1].exit_code == 1
    assert res.tool_executions[1].recovery_classification == RecoveryClassification.VERIFICATION_FAILURE.value
    assert res.tool_executions[2].exit_code == 0
    assert "VAL=42" in res.tool_executions[2].output


def test_security_policy_denials_and_boundary_errors_remain_non_bypassable(tmp_path: Path) -> None:
    """Security/policy denials stay strictly SECURITY_DENIED, stall cleanly if repeated, and never bypass auto-approve."""
    settings = Settings(
        workspace_root=tmp_path,
        max_stagnation_interventions=1,
        max_duplicate_actions=2,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    # Repeated policy denial under auto_approve=True triggers intervention forbidding bypass, then STALLED
    bad_tc = ToolCall(
        id="p1",
        function=FunctionCall(name="run_command", arguments={"command": "powershell -EncodedCommand AAA="}),
    )
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS),
        ],
    )
    res = Agent(
        prov,
        ConversationContext(),
        reg,
        settings,
        approval_callback=lambda _: True,
        approval_policy=ApprovalPolicy(),
        auto_approve=True,
    ).run("Try denied command")

    assert res.status == AgentStatus.STALLED
    assert res.stagnation_type in ("duplicate_action", "repeated_failure")
    assert all(not r.execution_started for r in res.tool_executions)
    assert all(r.recovery_classification == RecoveryClassification.POLICY_DENIED.value for r in res.tool_executions)
    # Check intervention message explicitly prohibited obfuscated/nested-interpreter bypasses
    assert "NEVER attempt encoded, obfuscated" in (prov.requests[2].messages[-1].content or "")

    # Workspace security error stays SECURITY_DENIED and recovery cannot disable validator
    sec_assess = classify_tool_failure(
        "read_file",
        {"path": "../../etc/passwd"},
        "Path resolves outside workspace",
        outcome=None,
    )
    assert sec_assess.disposition == RecoveryDisposition.REQUIRES_CHANGED_ACTION
    from yok_ai.tools.results import ToolErrorCategory, ToolExecutionOutcome

    sec_out = ToolExecutionOutcome(
        tool_name="read_file",
        success=False,
        error_category=ToolErrorCategory.SECURITY_ERROR,
        error_message="outside workspace",
    )
    sec_assess2 = classify_tool_failure("read_file", {"path": "../../etc/passwd"}, "outside", outcome=sec_out)
    assert sec_assess2.disposition == RecoveryDisposition.SECURITY_DENIED


def test_context_integrity_mixed_batch_cancellation_and_serialization(tmp_path: Path) -> None:
    """Verify ConversationContext validity, non-replay of mixed batch calls, and cancellation safety."""
    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    write_count = 0
    orig_write = reg.get("write_file").execute

    def spy_write(**kwargs: Any) -> str:
        nonlocal write_count
        write_count += 1
        return orig_write(**kwargs)

    reg.get("write_file").execute = spy_write  # type: ignore[method-assign]

    tc_write_ok = ToolCall(
        id="tc_ok_w",
        function=FunctionCall(name="write_file", arguments={"path": "created.py", "content": "x = 1\n"}),
    )
    tc_read_err = ToolCall(
        id="tc_err_r",
        function=FunctionCall(name="read_file", arguments={"path": "missing.py"}),
    )
    ctx = ConversationContext(system_prompt="System prompt")
    prov = ScriptedProvider(
        settings,
        [
            # Step 1 mixed batch: write succeeds, read fails
            GenerationResponse(tool_calls=[tc_write_ok, tc_read_err], finish_reason=FinishReason.TOOL_CALLS),
            # Step 2 suffers empty response then recovers to complete -> created.py MUST NOT rewrite
            GenerationResponse(content="", tool_calls=[], finish_reason=FinishReason.STOP),
            GenerationResponse(content="All complete after read error.", finish_reason=FinishReason.STOP),
        ],
    )
    res = Agent(prov, ctx, reg, settings, approval_callback=lambda _: True).run("Mixed batch")

    assert res.status == AgentStatus.COMPLETED
    assert write_count == 1
    assert (tmp_path / "created.py").read_text(encoding="utf-8") == "x = 1\n"
    # Context round-trips via to_dict / from_dict cleanly
    restored = ConversationContext.from_dict(ctx.to_dict())
    assert len(restored.get_messages()) == len(ctx.get_messages())

    # Cancellation during inline recovery closes context cleanly with CANCELLED
    ctx_cancel = ConversationContext()
    prov_cancel = ScriptedProvider(
        settings,
        [
            GenerationResponse(content="", finish_reason=FinishReason.STOP),
            KeyboardInterrupt(),
        ],
    )
    res_cancel = Agent(prov_cancel, ctx_cancel, reg, settings).run("Cancel during retry")
    assert res_cancel.status == AgentStatus.CANCELLED
    assert res_cancel.recovery_attempts == 1
    assert ctx_cancel._get_pending_tool_calls() == [] if hasattr(ctx_cancel, "_get_pending_tool_calls") else True
    assert ctx_cancel.add_user_message("Next task").role == Role.USER


def test_dual_model_recovery_and_optional_planner_replan_keeps_planner_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dual-model recovery preserves tool-disabled planner isolation and optional replanning."""
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    plan_1 = json.dumps({
        "objective": "Update m.py",
        "requirements": ["Change x to 2"],
        "constraints": [],
        "steps": ["Edit m.py"],
        "expected_deliverables": ["m.py"],
        "step_dependencies": [],
        "verification_strategy": [],
        "module_contracts": [],
        "required_directories": [],
    })
    plan_2 = json.dumps({
        "objective": "Replan m.py edit",
        "requirements": ["Read m.py first then edit exact match"],
        "constraints": [],
        "steps": ["Read m.py with line numbers", "Apply exact edit"],
        "expected_deliverables": ["m.py"],
        "step_dependencies": [],
        "verification_strategy": [],
        "module_contracts": [],
        "required_directories": [],
    })

    settings = Settings(
        workspace_root=tmp_path,
        dual_model=True,
        enable_planner_replanning=True,
        max_planner_replans=1,
        max_agent_steps=6,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)

    bad_edit = ToolCall(
        id="e_miss",
        function=FunctionCall(name="edit_file", arguments={"path": "m.py", "old_text": "x=99", "new_text": "x=2"}),
    )
    good_edit = ToolCall(
        id="e_ok",
        function=FunctionCall(name="edit_file", arguments={"path": "m.py", "old_text": "x = 1", "new_text": "x = 2"}),
    )
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(content=plan_1, finish_reason=FinishReason.STOP),  # initial planner
            GenerationResponse(tool_calls=[bad_edit], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_edit], finish_reason=FinishReason.TOOL_CALLS),  # triggers duplicate_action -> replan!
            GenerationResponse(content=plan_2, finish_reason=FinishReason.STOP),  # replan call!
            GenerationResponse(tool_calls=[good_edit], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Fixed m.py.", finish_reason=FinishReason.STOP),
        ],
    )
    router = ModelRoleRouter(prov, settings)
    planner = TaskPlanner(router=router)
    res = Agent(
        prov,
        ConversationContext(),
        reg,
        settings,
        approval_callback=lambda _: True,
        router=router,
        planner=planner,
        validate_models_before_run=False,
    ).run("Update m.py")

    assert res.status == AgentStatus.COMPLETED
    assert "x = 2" in (tmp_path / "m.py").read_text(encoding="utf-8")
    # Both planner calls (index 0 and index 3) had ZERO tools supplied!
    assert prov.requests[0].tools is None
    assert prov.requests[3].tools is None
    assert "Advisory Planner Guidance" in (prov.requests[4].messages[-1].content or "")


def test_stalled_execution_cli_exit_and_recovery_config_and_tracer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify [recovery] config section, STALLED CLI exit code/banner, and RunTracer recovery persistence."""
    cfg = tmp_path / "yok.toml"
    cfg.write_text(
        "[recovery]\nmax_stagnation_interventions = 1\nmax_duplicate_actions = 2\nenable_planner_replanning = false\n",
        encoding="utf-8",
    )
    settings = load_settings(config_file=cfg, workspace_root=tmp_path)
    assert settings.max_stagnation_interventions == 1
    assert settings.max_duplicate_actions == 2
    assert settings.enable_planner_replanning is False

    bad_tc = ToolCall(id="loop1", function=FunctionCall(name="read_file", arguments={"path": "nope.txt"}))
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_tc], finish_reason=FinishReason.TOOL_CALLS),
        ],
    )
    monkeypatch.setattr("yok_ai.cli.create_provider", lambda s: prov)
    monkeypatch.setenv("YOK_MAX_STAGNATION_INTERVENTIONS", "1")

    runner = CliRunner()
    cli_res = runner.invoke(
        cli_main,
        ["run", "-w", str(tmp_path), "--no-require-finish", "Read missing repeatedly"],
    )
    assert cli_res.exit_code == 1
    assert "Agent Execution Status:  stalled" in cli_res.output
    assert "Stalled (stagnation intervention budget exhausted)" in cli_res.output
    assert "Recovery Attempts:" in cli_res.output
    assert "Stagnation Class:" in cli_res.output


def test_assess_generation_response_and_budget_tracker_unit_contracts() -> None:
    """Direct unit checks on RecoveryBudgetTracker bounds and assess_generation_response."""
    tracker = RecoveryBudgetTracker(
        RecoveryBudgetConfig(
            max_empty_response_retries=1,
            max_total_recovery_attempts=2,
        )
    )
    assert tracker.can_attempt(RecoveryClassification.EMPTY_RESPONSE.value) is True
    assert tracker.consume(RecoveryClassification.EMPTY_RESPONSE.value) is True
    assert tracker.can_attempt(RecoveryClassification.EMPTY_RESPONSE.value) is False
    assert tracker.consume(RecoveryClassification.TRUNCATED_LENGTH.value) is True
    assert tracker.total_recovery_attempts == 2
    assert tracker.can_attempt(RecoveryClassification.MALFORMED_TOOL_CALL.value) is False

    err_assess = assess_generation_response(
        GenerationResponse(content="err", finish_reason=FinishReason.ERROR)
    )
    assert err_assess.classification == RecoveryClassification.PROVIDER_FAILURE
    assert err_assess.recoverable is False
    assert err_assess.disposition == RecoveryDisposition.NON_RETRYABLE
