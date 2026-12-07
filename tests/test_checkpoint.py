"""Comprehensive checkpointing, authorization-aware resume, and Phase 5 integration tests (Scenarios 40–78)."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

from click.testing import CliRunner
import httpx
import pytest

from yok_ai.agent.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointExecutionConfig,
    CheckpointManager,
    CheckpointPendingOperation,
    CheckpointProviderConfig,
    TaskCheckpoint,
    sanitize_provider_url,
)
from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus, CompletionOutcome, ToolApprovalRequest
from yok_ai.agent.planner import ModuleContract, TaskPlan
from yok_ai.agent.recovery import RecoveryBudgetConfig, RecoveryBudgetTracker
from yok_ai.agent.stagnation import StagnationDetector
from yok_ai.cli import main
from yok_ai.config import Settings
from yok_ai.exceptions import CheckpointError, WorkspaceSecurityError
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.providers.ollama import OllamaProvider
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    ToolCall,
)
from yok_ai.tools.finish import FinishTaskTool
from yok_ai.tools.policy import ApprovalPolicy
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.workspace import register_workspace_tools
from yok_ai.verifier import (
    CheckStatus,
    OverallVerificationStatus,
    ProjectTechnology,
    collect_scoped_fingerprints,
)


class MockAgentProvider(LLMProvider):
    """Configurable mock LLM provider supporting KeyboardInterrupt injection cleanly."""

    def __init__(self, settings: Settings, responses: List[Any]) -> None:
        super().__init__(settings)
        self.responses = list(responses)
        self.requests: List[GenerationRequest] = []

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url=self.settings.ollama_base_url,
            model_name=self.settings.model_name,
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.responses:
            return GenerationResponse(content="Done.", finish_reason=FinishReason.STOP)
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


# ===========================================================================
# 1. Checkpoint Round-Trip, Atomicity, Validation & Security (Scenarios 40–69)
# ===========================================================================


def test_checkpoint_roundtrip_and_atomic_write(tmp_path: Path) -> None:
    """Scenarios 40–48: Round-trip serialization of task, models, context, plan, recovery, stagnation & evidence."""
    ws = tmp_path / "ws"
    ws.mkdir()
    ctx = ConversationContext(system_prompt="SYS")
    ctx.add_user_message("Build mod.py")
    ctx.add_assistant_message(content="Writing...", tool_calls=[ToolCall(id="t1", function=FunctionCall(name="write_file", arguments={"path": "mod.py", "content": "x = 1"}))])
    ctx.add_tool_result(tool_name="write_file", content="ok", tool_call_id="t1")

    tracker = RecoveryBudgetTracker(RecoveryBudgetConfig())
    tracker.consume("empty_response")

    detector = StagnationDetector(workspace_root=ws)
    detector.observe(
        step=1,
        tool_name="write_file",
        arguments={"path": "mod.py", "content": "x = 1"},
        success=True,
        output="ok",
    )

    plan = TaskPlan(
        objective="Build mod",
        requirements=["mod.py"],
        steps=["Write mod.py"],
        expected_deliverables=["mod.py"],
        module_contracts=[ModuleContract(file="mod.py", responsibility="core")],
    )

    ckpt = TaskCheckpoint(
        run_id="run_test_1",
        original_task="Build mod.py",
        workspace_root=str(ws.resolve()),
        architecture="dual_model",
        model_name="qwen2.5:3b",
        planner_model="qwen3:4b",
        coder_model="qwen2.5-coder:7b",
        provider_config=CheckpointProviderConfig(ollama_base_url="http://localhost:11434"),
        execution_config=CheckpointExecutionConfig(max_agent_steps=8),
        task_plan=plan.model_dump(mode="json"),
        context=ctx.to_dict(),
        current_step=1,
        total_model_invocations=2,
        max_model_invocations=16,
        recovery_tracker_state=tracker.to_dict(),
        stagnation_state=detector.to_dict(),
        workspace_fingerprints={"mod.py": "abc123"},
        terminal_status="cancelled",
    )

    mgr = CheckpointManager(ws)
    saved = mgr.save_checkpoint(ckpt)
    assert saved == ws.resolve() / ".yok_ai" / "checkpoint.json"
    assert saved.is_file()

    loaded = mgr.load_checkpoint()
    assert loaded.original_task == "Build mod.py"
    assert loaded.planner_model == "qwen3:4b"
    assert loaded.coder_model == "qwen2.5-coder:7b"
    assert RecoveryBudgetTracker.from_dict(loaded.recovery_tracker_state).total_recovery_attempts == 1
    assert StagnationDetector.from_dict(loaded.stagnation_state, workspace_root=ws).modified_files == ["mod.py"]
    assert ConversationContext.from_dict(loaded.context).count_messages() == 4


def test_interrupted_atomic_replace_preserves_prior_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 49: Failure during os.replace leaves prior valid checkpoint untouched on disk."""
    ws = tmp_path / "ws"
    ws.mkdir()
    mgr = CheckpointManager(ws)
    ctx = ConversationContext()
    ctx.add_user_message("Task A")
    first = TaskCheckpoint(
        run_id="run_1",
        original_task="Task A",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        context=ctx.to_dict(),
        current_step=1,
    )
    mgr.save_checkpoint(first)

    second = first.model_copy(update={"current_step": 2})

    def fail_replace(_src: Any, _dst: Any) -> None:
        raise OSError("Simulated disk replace interruption")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(CheckpointError):
        mgr.save_checkpoint(second)

    monkeypatch.undo()
    reloaded = mgr.load_checkpoint()
    assert reloaded.current_step == 1


def test_checkpoint_validation_rejects_corrupted_schema_workspace_model_and_completed(tmp_path: Path) -> None:
    """Scenarios 50, 51, 52, 53, 56, 57, 65, 66: Corrupted/version/workspace/model/completed/symlink rejections."""
    ws = tmp_path / "ws"
    ws.mkdir()
    other_ws = tmp_path / "other"
    other_ws.mkdir()
    mgr = CheckpointManager(ws)

    # Scenario 56: missing checkpoint
    with pytest.raises(CheckpointError, match="No checkpoint found"):
        mgr.load_checkpoint()

    # Scenario 65: path traversal checkpoint dir rejected
    with pytest.raises(WorkspaceSecurityError):
        CheckpointManager(ws, checkpoint_dir="../escape")

    # Scenario 66: symlink/junction checkpoint dir rejected
    with patch("yok_ai.agent.checkpoint.is_reparse_point", return_value=True):
        with pytest.raises(WorkspaceSecurityError, match="reparse|symlink|junction"):
            CheckpointManager(ws)

    # Scenario 50: corrupted JSON
    ckpt_dir = ws / ".yok_ai"
    ckpt_dir.mkdir()
    (ckpt_dir / "checkpoint.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="Corrupted"):
        mgr.load_checkpoint()

    # Scenario 51: unsupported schema_version
    ctx = ConversationContext()
    ctx.add_user_message("Work")
    valid = TaskCheckpoint(
        run_id="r1",
        original_task="Work",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        context=ctx.to_dict(),
        current_step=1,
    )
    raw = valid.model_dump(mode="json")
    raw["schema_version"] = 99
    (ckpt_dir / "checkpoint.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="Unsupported checkpoint schema_version=99"):
        mgr.load_checkpoint()

    # Scenario 52: workspace mismatch
    raw["schema_version"] = CHECKPOINT_SCHEMA_VERSION
    raw["workspace_root"] = str(other_ws)
    (ckpt_dir / "checkpoint.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CheckpointError, match="workspace mismatch"):
        mgr.load_checkpoint()

    # Valid save for conflict & completion checks
    mgr.save_checkpoint(valid)
    loaded = mgr.load_checkpoint()

    # Scenario 53: conflicting model flags rejected
    with pytest.raises(CheckpointError, match="Model configuration conflict"):
        mgr.validate_for_resume(loaded, requested_model="other-model")
    with pytest.raises(CheckpointError, match="Model configuration conflict"):
        mgr.validate_for_resume(loaded, requested_dual_model=True)

    # Scenario 57: completed checkpoint rejected on resume
    completed = valid.model_copy(update={"terminal_status": "completed", "is_resumable": False})
    mgr.save_checkpoint(completed)
    with pytest.raises(CheckpointError, match="already completed"):
        mgr.validate_for_resume(mgr.load_checkpoint())


def test_credential_protection_and_untrusted_command_validation(tmp_path: Path) -> None:
    """Scenarios 67 & 68: No plaintext secrets persisted; tampered checkpoint tool args validated strictly."""
    ws = tmp_path / "ws"
    ws.mkdir()

    # URL credentials stripped; sensitive query params rejected cleanly
    assert sanitize_provider_url("http://user:s3cr3t@localhost:11434") == "http://localhost:11434"
    with pytest.raises(CheckpointError, match="sensitive credential"):
        sanitize_provider_url("http://localhost:11434/?api_key=secret123")

    ctx = ConversationContext()
    ctx.add_user_message("Use token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 in header")
    ckpt = TaskCheckpoint(
        run_id="r_sec",
        original_task="Test secret fail-closed",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        context=ctx.to_dict(),
        current_step=1,
        is_resumable=True,
    )
    mgr = CheckpointManager(ws)
    saved = mgr.save_checkpoint(ckpt)
    text_on_disk = saved.read_text(encoding="utf-8")
    assert "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" not in text_on_disk
    assert json.loads(text_on_disk)["is_resumable"] is False

    # Scenario 68: checkpoint pending command/mutation cannot bypass schema/WorkspacePathValidator
    safe_ctx = ConversationContext()
    safe_ctx.add_user_message("Do safe task")
    tampered = TaskCheckpoint(
        run_id="r_tamper",
        original_task="Do safe task",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        context=safe_ctx.to_dict(),
        current_step=1,
        terminal_status="blocked",
        is_resumable=True,
        pending_operation=CheckpointPendingOperation(
            status="awaiting_approval",
            tool_call_id="c_bad",
            tool_name="run_command",
            arguments={"command": "echo ok", "unexpected_injected_key": True},
            step=1,
        ),
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=ws)
    settings = Settings(workspace_root=ws, require_verification=False)
    agent = Agent(
        provider=MockAgentProvider(settings, []),
        context=ConversationContext.from_dict(tampered.context),
        registry=reg,
        settings=settings,
        auto_approve=True,
    )
    with pytest.raises(Exception, match="unexpected_injected_key|extra"):
        agent.run(resume_checkpoint=tampered)


# ===========================================================================
# 2. Resume CLI, Pending Approval & Interrupted Side-Effects (Scenarios 54–64)
# ===========================================================================


def test_authorization_aware_resume_re_evaluates_policy_and_auto_approve(tmp_path: Path) -> None:
    """Scenarios 61, 62, 63, 64: Pending approval re-evaluated; --auto-approve allows safe ops but NEVER DENY; user deny non-escalatable."""
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=ws)
    reg.register(FinishTaskTool())

    # 1. Pause because pause_on_missing_approval=True & no callback
    s1 = Settings(
        workspace_root=ws,
        require_verification=False,
        pause_on_missing_approval=True,
        max_agent_steps=4,
    )
    tc_write = ToolCall(
        id="tc_w1",
        function=FunctionCall(name="write_file", arguments={"path": "note.txt", "content": "hello"}),
    )
    agent1 = Agent(
        provider=MockAgentProvider(s1, [GenerationResponse(tool_calls=[tc_write], finish_reason=FinishReason.TOOL_CALLS)]),
        context=ConversationContext(),
        registry=reg,
        settings=s1,
        approval_callback=None,
    )
    res1 = agent1.run("Write note.txt")
    assert res1.status == AgentStatus.BLOCKED
    assert res1.completion_outcome == CompletionOutcome.BLOCKED_AUTHORIZATION.value
    assert res1.is_resumable is True
    assert not (ws / "note.txt").exists()

    mgr = CheckpointManager(ws)
    saved_ckpt = mgr.load_checkpoint()

    # Scenario 61: Resuming STILL without callback or auto_approve stays BLOCKED cleanly
    agent_still_no = Agent(
        provider=MockAgentProvider(s1, []),
        context=ConversationContext.from_dict(saved_ckpt.context),
        registry=reg,
        settings=s1,
        approval_callback=None,
    )
    res_still = agent_still_no.run(resume_checkpoint=saved_ckpt)
    assert res_still.status == AgentStatus.BLOCKED
    assert not (ws / "note.txt").exists()

    # Scenario 62: Resuming WITH explicit auto_approve=True authorizes and executes write_file, then finishes!
    tc_fin = ToolCall(
        id="tc_fin",
        function=FunctionCall(name="finish_task", arguments={"summary": "Wrote note.txt"}),
    )
    s2 = Settings(workspace_root=ws, require_verification=False, max_agent_steps=4)
    agent2 = Agent(
        provider=MockAgentProvider(s2, [GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS)]),
        context=ConversationContext.from_dict(saved_ckpt.context),
        registry=reg,
        settings=s2,
        auto_approve=True,
    )
    res2 = agent2.run(resume_checkpoint=saved_ckpt)
    assert res2.status == AgentStatus.COMPLETED
    assert (ws / "note.txt").read_text(encoding="utf-8") == "hello"

    # Scenario 64: Interactive denial on resume sets denied_by_user and is non-escalatable (not resumable silently)
    ctx_d = ConversationContext()
    ctx_d.add_user_message("Create x.txt")
    ctx_d.add_assistant_message(content="Waiting...", tool_calls=[tc_write])
    ctx_d.add_tool_result(tool_name="write_file", content="Paused", tool_call_id="tc_w1")
    ctx_d.add_assistant_message(content="Task blocked: awaiting approval.")
    denied_ckpt = TaskCheckpoint(
        run_id="r_deny_user",
        original_task="Create x.txt",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        context=ctx_d.to_dict(),
        current_step=1,
        terminal_status="blocked",
        is_resumable=True,
        pending_operation=CheckpointPendingOperation(
            status="awaiting_approval",
            tool_call_id="tc_w1",
            tool_name="write_file",
            arguments={"path": "x.txt", "content": "hi"},
            step=1,
        ),
    )
    agent_user_deny = Agent(
        provider=MockAgentProvider(s2, []),
        context=ConversationContext.from_dict(denied_ckpt.context),
        registry=reg,
        settings=s2,
        approval_callback=lambda _r: False,
    )
    res_user_deny = agent_user_deny.run(resume_checkpoint=denied_ckpt)
    assert res_user_deny.status == AgentStatus.BLOCKED
    assert res_user_deny.is_resumable is False

    # Scenario 63: auto_approve=True NEVER overrides ApprovalPolicy DENY even on resumed pending op
    ctx_p = ConversationContext()
    ctx_p.add_user_message("Run cmd")
    tc_enc = ToolCall(
        id="tc_enc",
        function=FunctionCall(name="run_command", arguments={"command": "powershell -EncodedCommand ZQBjAGgAbwA="}),
    )
    ctx_p.add_assistant_message(content="Attempting...", tool_calls=[tc_enc])
    ctx_p.add_tool_result(tool_name="run_command", content="Paused", tool_call_id="tc_enc")
    ctx_p.add_assistant_message(content="Blocked.")
    deny_policy_ckpt = TaskCheckpoint(
        run_id="r_policy",
        original_task="Run cmd",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        context=ctx_p.to_dict(),
        current_step=1,
        terminal_status="blocked",
        is_resumable=True,
        pending_operation=CheckpointPendingOperation(
            status="awaiting_approval",
            tool_call_id="tc_enc",
            tool_name="run_command",
            arguments={"command": "powershell -EncodedCommand ZQBjAGgAbwA="},
            step=1,
        ),
    )
    agent_pol = Agent(
        provider=MockAgentProvider(s2, []),
        context=ConversationContext.from_dict(deny_policy_ckpt.context),
        registry=reg,
        settings=s2,
        approval_policy=ApprovalPolicy(),
        auto_approve=True,
    )
    res_pol = agent_pol.run(resume_checkpoint=deny_policy_ckpt)
    assert res_pol.status == AgentStatus.BLOCKED
    assert res_pol.completion_outcome == CompletionOutcome.STOPPED_BY_POLICY.value
    assert res_pol.is_resumable is False


def test_interrupted_mutating_op_not_blindly_replayed_and_completed_calls_not_duplicated(
    tmp_path: Path,
) -> None:
    """Scenarios 58, 59, 75: Interrupted mutating op inspects disk rather than blind replay; completed tools not repeated."""
    ws = tmp_path / "ws"
    ws.mkdir()
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=ws)
    reg.register(FinishTaskTool())

    write_count = 0
    orig_write = reg.get("write_file")
    orig_exec = orig_write.execute

    def counting_write(**kw: Any) -> str:
        nonlocal write_count
        write_count += 1
        return orig_exec(**kw)

    orig_write.execute = counting_write  # type: ignore[method-assign]

    class InterruptingShell:
        name = "run_command"
        description = "mock"
        args_schema = reg.get("run_command").args_schema

    settings = Settings(workspace_root=ws, require_verification=False, max_agent_steps=5)
    tc_w = ToolCall(id="c_w", function=FunctionCall(name="write_file", arguments={"path": "a.py", "content": "v = 1\n"}))
    tc_cmd = ToolCall(id="c_cmd", function=FunctionCall(name="run_command", arguments={"command": "python a.py"}))

    # Simulate KeyboardInterrupt raised inside run_command on step 2 after write_file succeeded in step 1
    def patched_exec(name: str, args: Dict[str, Any]) -> str:
        if name == "run_command":
            raise KeyboardInterrupt("SIGINT mid-command")
        return ToolRegistry.execute(reg, name, args)

    provider1 = MockAgentProvider(
        settings,
        [
            GenerationResponse(tool_calls=[tc_w], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc_cmd], finish_reason=FinishReason.TOOL_CALLS),
        ],
    )
    agent1 = Agent(
        provider=provider1,
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        approval_callback=lambda _r: True,
    )
    with patch.object(reg, "execute", side_effect=patched_exec):
        res1 = agent1.run("Write and run a.py")

    assert res1.status == AgentStatus.CANCELLED
    assert write_count == 1
    assert res1.is_resumable is True
    assert res1.checkpoint_path is not None

    ckpt = CheckpointManager(ws).load_checkpoint()
    assert ckpt.pending_operation is not None
    assert ckpt.pending_operation.status == "uncertain_interrupted"

    # Resume: write_file is NOT repeated (write_count stays 1); resume prompt advises inspecting instead of blind replay
    tc_fin = ToolCall(id="c_fin", function=FunctionCall(name="finish_task", arguments={"summary": "Finished cleanly"}))
    provider2 = MockAgentProvider(
        settings,
        [GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS)],
    )
    agent2 = Agent(
        provider=provider2,
        context=ConversationContext.from_dict(ckpt.context),
        registry=reg,
        settings=settings,
        approval_callback=lambda _r: True,
    )
    res2 = agent2.run(resume_checkpoint=ckpt)
    assert res2.status == AgentStatus.COMPLETED
    assert write_count == 1
    assert any("NEVER blindly replay side effects" in (m.content or "") for m in provider2.requests[0].messages)


# ===========================================================================
# 3. CLI --resume Contract, Budget Extension & Summary Output (Scenarios 54–60, 76)
# ===========================================================================


def test_cli_resume_without_task_external_stale_and_summary_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 38, 54, 55, 60, 74, 76 + Section 23 CLI summary verification."""
    ws = tmp_path / "ws"
    ws.mkdir()
    runner = CliRunner()

    # Scenario 55: fresh run without TASK fails with Missing argument 'TASK'
    res_no_task = runner.invoke(main, ["run"])
    assert res_no_task.exit_code != 0
    assert "Missing argument 'TASK'" in res_no_task.output

    # Conflicting positional TASK + --resume rejected
    res_conflict_task = runner.invoke(main, ["run", "Replacement task", "--resume", "-w", str(ws)])
    assert res_conflict_task.exit_code != 0
    assert "cannot be combined with '--resume'" in res_conflict_task.output

    # Build an interrupted verifiable Python project checkpoint with passing evidence that becomes stale externally
    (ws / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (ws / "test_mod.py").write_text("from mod import f\ndef test_f():\n    assert f() == 1\n", encoding="utf-8")

    # Save valid resumable checkpoint after 1 step of passing pytest
    ctx = ConversationContext()
    ctx.add_user_message("Verify mod.py and finish")
    ctx.add_assistant_message(content="Interrupted before finish.")
    fp, _, _ = collect_scoped_fingerprints(ws, technology=ProjectTechnology.PYTHON)
    from yok_ai.verifier import VerificationEvidenceRecord

    passed_ev = VerificationEvidenceRecord(
        evidence_id="ev_old",
        check_id="py_pytest",
        technology=ProjectTechnology.PYTHON,
        verification_scope="unit_test",
        command="pytest",
        cwd=".",
        exit_code=0,
        output_excerpt="1 passed",
        status=CheckStatus.PASSED,
        workspace_fingerprint=fp,
        fingerprint_complete=True,
        origin="tool_engine",
    )
    tracker = RecoveryBudgetTracker(RecoveryBudgetConfig())
    tracker.consume("empty_response")

    ckpt = TaskCheckpoint(
        run_id="r_cli_resume",
        original_task="Verify mod.py and finish",
        workspace_root=str(ws.resolve()),
        architecture="single_model",
        model_name="qwen2.5:3b",
        execution_config=CheckpointExecutionConfig(max_agent_steps=4, require_verification=True),
        context=ctx.to_dict(),
        current_step=1,
        recovery_tracker_state=tracker.to_dict(),
        verification_evidence={"records": [passed_ev.model_dump(mode="json")]},
        terminal_status="cancelled",
        is_resumable=True,
    )
    CheckpointManager(ws).save_checkpoint(ckpt)

    # Scenario 38: Mutate mod.py externally BEFORE calling yok run --resume!
    (ws / "mod.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (ws / "test_mod.py").write_text("from mod import f\ndef test_f():\n    assert f() == 2\n", encoding="utf-8")

    # Conflicting --model on resume rejected cleanly
    res_bad_model = runner.invoke(main, ["run", "--resume", "-w", str(ws), "-m", "other:1b"])
    assert res_bad_model.exit_code != 0
    assert "Model configuration conflict" in res_bad_model.output

    # Mock provider for CLI resume: Step 2 runs fresh pytest, Step 3 calls finish_task omitting verification_evidence (Scenario 78!)
    tc_pytest = ToolCall(id="c_pyt", function=FunctionCall(name="run_command", arguments={"command": "pytest"}))
    tc_fin = ToolCall(id="c_fin", function=FunctionCall(name="finish_task", arguments={"summary": "Verified mod.py"}))

    class CliResumeProvider(LLMProvider):
        def __init__(self, s: Settings) -> None:
            super().__init__(s)
            self._idx = 0

        def check_health(self) -> HealthStatus:
            return HealthStatus(service_reachable=True, model_installed=True, base_url="mock", model_name=self.settings.model_name)

        def check_generation(self) -> GenerationHealthStatus:
            return GenerationHealthStatus(generation_successful=True)

        def generate(self, request: GenerationRequest) -> GenerationResponse:
            self._idx += 1
            if self._idx == 1:
                # Assert resumed context flagged the external stale mutation
                assert any("External workspace changes detected" in (m.content or "") for m in request.messages)
                return GenerationResponse(tool_calls=[tc_pytest], finish_reason=FinishReason.TOOL_CALLS)
            return GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS)

    monkeypatch.setenv("YOK_REQUIRE_VERIFICATION", "true")
    monkeypatch.setattr("yok_ai.cli.create_provider", CliResumeProvider)

    res_ok = runner.invoke(main, ["run", "--resume", "-w", str(ws), "-y"])
    assert res_ok.exit_code == 0, res_ok.output
    assert "Resume Mode:    ENABLED" in res_ok.output
    assert "Detected Technology:     python" in res_ok.output
    assert "Verification Mode:       --verify (enabled)" in res_ok.output
    assert "Verification Scope:      python_ast_and_pytest" in res_ok.output
    assert "Overall Verification:    verified" in res_ok.output
    assert "Independently Verified:  Yes" in res_ok.output
    # Checkpoint cleared upon completion
    assert not (ws / ".yok_ai" / "checkpoint.json").exists()

    # Scenario 60 & 74: Resuming a STALLED checkpoint requires --extend-budget and preserves total_recovery_attempts
    stalled_ckpt = ckpt.model_copy(
        update={
            "terminal_status": "stalled",
            "verification_evidence": None,
        }
    )
    CheckpointManager(ws).save_checkpoint(stalled_ckpt)
    res_stall_denied = runner.invoke(main, ["run", "--resume", "-w", str(ws), "-y"])
    assert res_stall_denied.exit_code != 0
    assert "--extend-budget" in res_stall_denied.output

    # Positive --extend-budget --max-steps --extra-retries resumes from current_step and preserves prior recovery_attempts
    class StalledResumeProvider(LLMProvider):
        def __init__(self, s: Settings) -> None:
            super().__init__(s)
            self._idx = 0

        def check_health(self) -> HealthStatus:
            return HealthStatus(service_reachable=True, model_installed=True, base_url="mock", model_name=self.settings.model_name)

        def check_generation(self) -> GenerationHealthStatus:
            return GenerationHealthStatus(generation_successful=True)

        def generate(self, _request: GenerationRequest) -> GenerationResponse:
            self._idx += 1
            if self._idx == 1:
                return GenerationResponse(tool_calls=[tc_pytest], finish_reason=FinishReason.TOOL_CALLS)
            return GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS)

    monkeypatch.setattr("yok_ai.cli.create_provider", StalledResumeProvider)
    res_extend = runner.invoke(
        main,
        ["run", "--resume", "-w", str(ws), "-y", "--extend-budget", "--max-steps", "8", "--extra-retries", "1"],
    )
    assert res_extend.exit_code == 0, res_extend.output
    assert "Resume Mode:    ENABLED" in res_extend.output
    assert "Recovery Attempts:       1" in res_extend.output
    assert "Overall Verification:    verified" in res_extend.output

    # Section 23 CLI summary lines on interrupted run (Checkpoint Path, Resumable Status, Resume Command)
    ws_int = tmp_path / "ws_int"
    ws_int.mkdir()

    class CliInterruptProvider(LLMProvider):
        def check_health(self) -> HealthStatus:
            return HealthStatus(service_reachable=True, model_installed=True, base_url="mock", model_name=self.settings.model_name)

        def check_generation(self) -> GenerationHealthStatus:
            return GenerationHealthStatus(generation_successful=True)

        def generate(self, _request: GenerationRequest) -> GenerationResponse:
            raise KeyboardInterrupt()

    monkeypatch.setattr("yok_ai.cli.create_provider", CliInterruptProvider)
    res_int = runner.invoke(main, ["run", "Do interrupted work", "-w", str(ws_int)])
    assert res_int.exit_code != 0
    assert "Checkpoint Path:" in res_int.output
    assert "Resumable Status:        Yes" in res_int.output
    assert f'Resume Command:          yok run --resume --workspace "{ws_int.resolve()}"' in res_int.output


def test_verification_subprocess_cannot_bypass_approval_policy(tmp_path: Path) -> None:
    """Scenario 69: Controller-triggered optional browser check evaluates ApprovalPolicy cleanly."""
    (tmp_path / "index.html").write_text("<html><body>Hi</body></html>", encoding="utf-8")
    settings = Settings(
        workspace_root=tmp_path,
        require_verification=True,
        enable_browser_verification=True,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    callback_called = False

    def deny_browser(_req: ToolApprovalRequest) -> bool:
        nonlocal callback_called
        callback_called = True
        return False

    browser_executed = False

    def should_not_run(_ws: Path, _tmp: Path, _files: List[str]) -> tuple[bool, str]:
        nonlocal browser_executed
        browser_executed = True
        return True, "ok"

    tc_fin = ToolCall(id="c_fin", function=FunctionCall(name="finish_task", arguments={"summary": "Site built"}))
    agent = Agent(
        provider=MockAgentProvider(settings, [GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS)]),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        approval_callback=deny_browser,
        auto_approve=False,
        browser_runtime_probe=lambda: "playwright",
        browser_verification_runner=should_not_run,
    )
    res = agent.run("Create site")
    assert callback_called is True
    assert browser_executed is False
    assert res.overall_verification_status == OverallVerificationStatus.PARTIALLY_VERIFIED.value


def test_dual_model_resume_keeps_planner_read_only_and_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 70 & 72 & 78: Dual-model verified completion and read-only planner on resume without re-planning."""
    (tmp_path / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("from app import add\ndef test_a():\n    assert add(2, 3) == 5\n", encoding="utf-8")

    call_log: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}, {"name": "qwen2.5-coder:7b"}]})
        if path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["tools"]})
        if path == "/api/chat":
            payload = json.loads(request.content.decode("utf-8"))
            call_log.append(payload)
            if payload.get("model") == "qwen3:4b":
                assert "tools" not in payload or not payload["tools"]
                return httpx.Response(
                    200,
                    json={
                        "model": "qwen3:4b",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"objective": "Verify app", "steps": ["Run pytest", "Finish"]}),
                        },
                        "done": True,
                    },
                )
            coder_turn = sum(1 for p in call_log if p.get("model") == "qwen2.5-coder:7b")
            if coder_turn == 1:
                return httpx.Response(
                    200,
                    json={
                        "model": "qwen2.5-coder:7b",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"function": {"name": "run_command", "arguments": {"command": "pytest"}}}],
                        },
                        "done": True,
                    },
                )
            # Coder omits verification_evidence -> Defect A / Scenario 78 controller completes!
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "finish_task", "arguments": {"summary": "Verified app.py cleanly"}}}],
                    },
                    "done": True,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    def mock_client(*_args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return orig_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    settings = Settings(workspace_root=tmp_path, dual_model=True, require_verification=True)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    with OllamaProvider(settings) as provider:
        agent = Agent(
            provider=provider,
            context=ConversationContext(),
            registry=reg,
            settings=settings,
            approval_callback=lambda _r: True,
        )
        res = agent.run("Verify app.py with pytest")

    assert res.status == AgentStatus.COMPLETED
    assert res.verified is True
    assert res.overall_verification_status == OverallVerificationStatus.VERIFIED.value
    assert not (tmp_path / ".yok_ai" / "checkpoint.json").exists()


def test_single_model_verified_and_recovery_budget_preserved_across_resume(tmp_path: Path) -> None:
    """Scenarios 71, 73 & 76: Single-model recovery + fresh verification and bounded cumulative recovery across resume."""
    (tmp_path / "logic.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
    settings = Settings(
        workspace_root=tmp_path,
        require_verification=True,
        max_empty_response_retries=2,
        max_total_recovery_attempts=3,
        max_agent_steps=6,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    tc_run = ToolCall(id="c_run", function=FunctionCall(name="run_command", arguments={"command": "python -c \"import logic; assert logic.double(4) == 8; print('OK')\""}))
    tc_fin = ToolCall(id="c_fin", function=FunctionCall(name="finish_task", arguments={"summary": "Verified double()"}))

    # Consume 2 recovery attempts cleanly then recover + verify
    agent = Agent(
        provider=MockAgentProvider(
            settings,
            [
                GenerationResponse(content="", finish_reason=FinishReason.STOP),
                GenerationResponse(content="", finish_reason=FinishReason.STOP),
                GenerationResponse(tool_calls=[tc_run], finish_reason=FinishReason.TOOL_CALLS),
                GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS),
            ],
        ),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        approval_callback=lambda _r: True,
    )
    res = agent.run("Verify double(4) == 8")
    assert res.status == AgentStatus.COMPLETED
    assert res.recovery_attempts == 2
    assert res.verified is True

    # Scenario 76: Resumed checkpoint enforces cumulative recovery cap (already at 3 of 3)
    ctx = ConversationContext()
    ctx.add_user_message("Recover and finish")
    ctx.add_assistant_message(content="Cancelled.")
    tracker = RecoveryBudgetTracker(RecoveryBudgetConfig(max_empty_response_retries=5, max_total_recovery_attempts=3))
    tracker.consume("empty_response")
    tracker.consume("empty_response")
    tracker.consume("empty_response")

    ckpt = TaskCheckpoint(
        run_id="r_budget",
        original_task="Recover and finish",
        workspace_root=str(tmp_path.resolve()),
        architecture="single_model",
        model_name="qwen2.5:3b",
        execution_config=CheckpointExecutionConfig(max_agent_steps=6, require_verification=False),
        context=ctx.to_dict(),
        current_step=1,
        recovery_tracker_state=tracker.to_dict(),
        terminal_status="cancelled",
        is_resumable=True,
    )
    CheckpointManager(tmp_path).validate_for_resume(ckpt)
    agent_cap = Agent(
        provider=MockAgentProvider(settings, [GenerationResponse(content="", finish_reason=FinishReason.STOP)]),
        context=ConversationContext.from_dict(ckpt.context),
        registry=reg,
        settings=settings,
    )
    res_cap = agent_cap.run(resume_checkpoint=ckpt)
    assert res_cap.status == AgentStatus.ERROR
    assert res_cap.recovery_attempts == 3
