"""Comprehensive deterministic unit and integration tests for Phase 4 StagnationDetector and progress tracking."""

import json
import os
from pathlib import Path
import subprocess
from typing import List, Optional

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
from yok_ai.agent.recovery import RecoveryBudgetConfig, RecoveryBudgetTracker
from yok_ai.agent.stagnation import (
    StagnationDetector,
    StagnationType,
    canonicalize_arguments,
    compute_action_signature,
    compute_bounded_fingerprint,
)
from yok_ai.agent.tracer import RunTracer
from yok_ai.config import Settings
from yok_ai.llm.base import GenerationHealthStatus, HealthStatus, LLMProvider
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationRequest,
    GenerationResponse,
    ToolCall,
)
from yok_ai.tools import FinishTaskTool, ToolRegistry, register_workspace_tools


class ScriptedProvider(LLMProvider):
    def __init__(self, settings: Settings, responses: List[GenerationResponse]) -> None:
        super().__init__(settings)
        self.responses = list(responses)
        self.requests: List[GenerationRequest] = []

    def check_health(self, model_name: Optional[str] = None) -> HealthStatus:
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
        if self.responses:
            return self.responses.pop(0)
        return GenerationResponse(content="Done.", finish_reason=FinishReason.STOP)

    def initialize(self) -> None:
        pass

    def close(self) -> None:
        pass


# ===========================================================================
# 1. Argument Normalization & Bounded Fingerprinting
# ===========================================================================

def test_argument_canonicalization_and_semantic_differences() -> None:
    """Equivalent dict key orderings share action signatures; distinct values/ranges do not."""
    _, sig_a = compute_action_signature("edit_file", {"path": "a.py", "old_text": "x", "new_text": "y"})
    _, sig_b = compute_action_signature("edit_file", {"new_text": "y", "path": "a.py", "old_text": "x"})
    _, sig_c = compute_action_signature("edit_file", {"path": "a.py", "old_text": "x", "new_text": "y", "start_line": 5})

    assert sig_a == sig_b
    assert sig_a != sig_c
    assert canonicalize_arguments({"b": 2, "a": 1}) == '{"a":1,"b":2}'


def test_bounded_fingerprint_skips_reparse_junctions_and_outside_paths(tmp_path: Path) -> None:
    """Single-path fingerprinting ignores external paths and reparse points cleanly."""
    outside = tmp_path.parent / "outside_fp.txt"
    outside.write_text("secret", encoding="utf-8")
    assert compute_bounded_fingerprint(tmp_path, str(outside)) is None

    (tmp_path / "f.txt").write_text("abc", encoding="utf-8", newline="\n")
    fp = compute_bounded_fingerprint(tmp_path, "f.txt")
    assert fp is not None
    assert fp.exists is True
    assert fp.kind == "file"
    assert fp.size == 3

    outside_dir = tmp_path.parent / "outside_junc_fp"
    outside_dir.mkdir(exist_ok=True)
    junc = tmp_path / "junc_fp"
    created = False
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(outside_dir)], capture_output=True)
        created = proc.returncode == 0
    try:
        if created:
            jfp = compute_bounded_fingerprint(tmp_path, "junc_fp")
            assert jfp is not None
            assert jfp.kind == "reparse"
    finally:
        if created and junc.exists():
            os.rmdir(junc)


# ===========================================================================
# 2. Core Stagnation Pattern Detection & False-Positive Guards
# ===========================================================================

def test_repeated_identical_failed_actions_detected() -> None:
    """Repeating identical failed tool call (even with read_file in between) triggers stagnation."""
    det = StagnationDetector(max_duplicate_actions=2)

    r1 = det.observe(
        step=1,
        tool_name="edit_file",
        arguments={"path": "a.py", "old_text": "x", "new_text": "y"},
        success=False,
        output="Error: target not found",
        error_category="not_found",
    )
    assert r1.is_stagnant is False

    # Read unchanged file in between must NOT mask repeated failed edit!
    r2 = det.observe(
        step=2,
        tool_name="read_file",
        arguments={"path": "a.py"},
        success=True,
        output="def f(): pass",
    )
    assert r2.is_stagnant is False

    r3 = det.observe(
        step=3,
        tool_name="edit_file",
        arguments={"new_text": "y", "old_text": "x", "path": "a.py"},  # reordered keys!
        success=False,
        output="Error: target not found",
        error_category="not_found",
    )
    assert r3.is_stagnant is True
    assert r3.stagnation_type in (StagnationType.DUPLICATE_ACTION, StagnationType.REPEATED_FAILURE)


def test_alternating_two_and_three_step_circular_loops() -> None:
    """Detect A -> B -> A -> B and A -> B -> C -> A -> B -> C cycles cleanly."""
    det2 = StagnationDetector(max_duplicate_actions=5, max_readonly_stagnation_calls=10)
    a_args = {"command": "pytest"}
    b_args = {"command": "python check.py"}

    for step, (name, args, out) in enumerate(
        [
            ("run_command", a_args, "fail1"),
            ("run_command", b_args, "fail2"),
            ("run_command", a_args, "fail1"),
            ("run_command", b_args, "fail2"),
        ],
        start=1,
    ):
        rep = det2.observe(
            step=step, tool_name=name, arguments=args, success=False, output=out
        )
    assert rep.is_stagnant is True
    assert rep.stagnation_type == StagnationType.CIRCULAR_LOOP

    det3 = StagnationDetector(max_duplicate_actions=5, max_readonly_stagnation_calls=10)
    seq3 = [
        ("run_command", {"command": "cmd1"}, "o1"),
        ("run_command", {"command": "cmd2"}, "o2"),
        ("run_command", {"command": "cmd3"}, "o3"),
    ] * 2
    last_rep = None
    for step, (name, args, out) in enumerate(seq3, start=1):
        last_rep = det3.observe(step=step, tool_name=name, arguments=args, success=False, output=out)
    assert last_rep is not None
    assert last_rep.is_stagnant is True
    assert last_rep.stagnation_type == StagnationType.CIRCULAR_LOOP


def test_read_without_progress_vs_distinct_meaningful_reads(tmp_path: Path) -> None:
    """Identical reads trigger READ_WITHOUT_PROGRESS; distinct files or line ranges do not."""
    (tmp_path / "f1.py").write_text("a\nb\nc\nd\n", encoding="utf-8", newline="\n")
    (tmp_path / "f2.py").write_text("e\nf\n", encoding="utf-8", newline="\n")
    (tmp_path / "f3.py").write_text("g\nh\n", encoding="utf-8", newline="\n")

    # Distinct line ranges and distinct files are NOT flagged
    det_dist = StagnationDetector(max_readonly_stagnation_calls=3, workspace_root=tmp_path)
    for step, args in enumerate(
        [
            {"path": "f1.py", "start_line": 1, "end_line": 2},
            {"path": "f1.py", "start_line": 3, "end_line": 4},
            {"path": "f2.py"},
            {"path": "f3.py"},
        ],
        start=1,
    ):
        fp = det_dist.fingerprint_target(args["path"])
        rep = det_dist.observe(
            step=step,
            tool_name="read_file",
            arguments=args,
            success=True,
            output=f"out-{step}",
            before_fingerprint=fp,
            after_fingerprint=fp,
        )
        assert rep.is_stagnant is False
        assert rep.progress_made is True

    # Identical repeating read triggers READ_WITHOUT_PROGRESS cleanly at threshold 3
    det_dup = StagnationDetector(max_readonly_stagnation_calls=3, workspace_root=tmp_path)
    fp1 = det_dup.fingerprint_target("f1.py")
    reps = []
    for step in (1, 2, 3):
        reps.append(
            det_dup.observe(
                step=step,
                tool_name="read_file",
                arguments={"path": "f1.py"},
                success=True,
                output="a\nb\nc\nd\n",
                before_fingerprint=fp1,
                after_fingerprint=fp1,
            )
        )
    assert reps[0].is_stagnant is False
    assert reps[1].is_stagnant is False
    assert reps[2].is_stagnant is True
    assert reps[2].stagnation_type == StagnationType.READ_WITHOUT_PROGRESS


def test_noop_edits_not_counted_as_progress_and_detected(tmp_path: Path) -> None:
    """No-op writes leaving identical bytes trigger NOOP_EDIT and do not reset stagnation."""
    target = tmp_path / "same.py"
    target.write_text("x = 1\n", encoding="utf-8", newline="\n")
    det = StagnationDetector(max_noop_edits=2, workspace_root=tmp_path)
    fp = det.fingerprint_target("same.py")

    r1 = det.observe(
        step=1,
        tool_name="write_file",
        arguments={"path": "same.py", "content": "x = 1\n", "overwrite": True},
        success=True,
        output="Successfully wrote",
        before_fingerprint=fp,
        after_fingerprint=fp,
    )
    assert r1.progress_made is False
    assert r1.is_stagnant is False

    r2 = det.observe(
        step=2,
        tool_name="write_file",
        arguments={"path": "same.py", "content": "x = 1\n", "overwrite": True},
        success=True,
        output="Successfully wrote",
        before_fingerprint=fp,
        after_fingerprint=fp,
    )
    assert r2.progress_made is False
    assert r2.is_stagnant is True
    assert r2.stagnation_type == StagnationType.NOOP_EDIT


def test_verification_failure_resets_only_on_meaningful_file_change(tmp_path: Path) -> None:
    """Unchanged verification failures trigger stagnation; intervening real edits reset streak without resetting total budget."""
    target = tmp_path / "code.py"
    target.write_text("def f(): return 0\n", encoding="utf-8", newline="\n")
    det = StagnationDetector(max_unchanged_verification_failures=2, workspace_root=tmp_path)
    budget = RecoveryBudgetTracker(RecoveryBudgetConfig(max_total_recovery_attempts=8))

    # Simulate 1 cumulative recovery attempt already used earlier
    assert budget.consume("empty_response") is True
    assert budget.total_recovery_attempts == 1

    # Fail pytest once
    r1 = det.observe(
        step=1,
        tool_name="run_command",
        arguments={"command": "pytest"},
        success=True,
        output="1 failed",
        exit_code=1,
        is_verification=True,
    )
    assert r1.is_stagnant is False

    # Mutate file genuinely -> resets verification failure streak, keeps cumulative budget!
    fp_before = det.fingerprint_target("code.py")
    target.write_text("def f(): return 1\n", encoding="utf-8", newline="\n")
    fp_after = det.fingerprint_target("code.py")
    r_edit = det.observe(
        step=2,
        tool_name="edit_file",
        arguments={"path": "code.py", "old_text": "0", "new_text": "1"},
        success=True,
        output="Edited",
        before_fingerprint=fp_before,
        after_fingerprint=fp_after,
    )
    assert r_edit.progress_made is True
    assert budget.total_recovery_attempts == 1  # Never reset!

    # Second fail after genuine edit is NOT counted as duplicate unchanged failure!
    r2 = det.observe(
        step=3,
        tool_name="run_command",
        arguments={"command": "pytest"},
        success=True,
        output="1 failed",
        exit_code=1,
        is_verification=True,
    )
    assert r2.is_stagnant is False

    # Third fail with NO intervening edit -> triggers UNCHANGED_VERIFICATION_FAILURE
    r3 = det.observe(
        step=4,
        tool_name="run_command",
        arguments={"command": "pytest"},
        success=True,
        output="1 failed",
        exit_code=1,
        is_verification=True,
    )
    assert r3.is_stagnant is True
    assert r3.stagnation_type == StagnationType.UNCHANGED_VERIFICATION_FAILURE


def test_repeated_finish_rejection_detected() -> None:
    """Repeated premature finish_task rejections without file mutations trigger REPEATED_FINISH_REJECTION."""
    det = StagnationDetector(max_duplicate_actions=2)
    r1 = det.observe(
        step=1,
        tool_name="finish_task",
        arguments={"summary": "done"},
        success=False,
        output="Rejected: missing evidence",
    )
    assert r1.is_stagnant is False
    r2 = det.observe(
        step=2,
        tool_name="finish_task",
        arguments={"summary": "done again"},
        success=False,
        output="Rejected: missing evidence",
    )
    assert r2.is_stagnant is True
    assert r2.stagnation_type == StagnationType.REPEATED_FINISH_REJECTION


# ===========================================================================
# 3. End-to-End Controller Intervention, Recovery & STALLED Diagnostics
# ===========================================================================

def test_stagnation_intervention_enables_recovery_in_controller(tmp_path: Path) -> None:
    """When ambiguous edit repeats twice, intervention prompts narrowing and model completes cleanly."""
    store = tmp_path / "store.py"
    store.write_text(
        "class S:\n    def a(self):\n        x += 1\n    def b(self):\n        x += 1\n",
        encoding="utf-8",
        newline="\n",
    )
    settings = Settings(
        workspace_root=tmp_path,
        max_agent_steps=8,
        max_duplicate_actions=2,
        max_stagnation_interventions=2,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    ambig_tc = ToolCall(
        id="amb_1",
        function=FunctionCall(name="edit_file", arguments={"path": "store.py", "old_text": "x += 1", "new_text": "x -= 1"}),
    )
    read_tc = ToolCall(
        id="r_lines",
        function=FunctionCall(name="read_file", arguments={"path": "store.py", "include_line_numbers": True}),
    )
    fix_tc = ToolCall(
        id="fix_1",
        function=FunctionCall(name="edit_file", arguments={"path": "store.py", "old_text": "x += 1", "new_text": "x -= 1", "start_line": 4, "end_line": 5}),
    )
    fin_tc = ToolCall(
        id="fin_1",
        function=FunctionCall(name="finish_task", arguments={"summary": "Fixed b cleanly."}),
    )
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(tool_calls=[ambig_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[ambig_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[read_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[fix_tc], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[fin_tc], finish_reason=FinishReason.TOOL_CALLS),
        ],
    )
    res = Agent(prov, ConversationContext(), reg, settings, approval_callback=lambda _: True).run("Fix S.b")

    assert res.status == AgentStatus.COMPLETED
    assert res.recovery_attempts >= 1
    assert "System Stagnation Intervention" in (prov.requests[2].messages[-1].content or "")
    assert "x -= 1" in store.read_text(encoding="utf-8")


def test_stagnation_exhaustion_terminates_with_stalled_summary_and_trace(tmp_path: Path) -> None:
    """Exhausting stagnation intervention budget returns STALLED with complete 8-field diagnostic summary and trace."""
    target = tmp_path / "calc.py"
    target.write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8", newline="\n")
    (tmp_path / "other.py").write_text("z = 0\n", encoding="utf-8", newline="\n")

    settings = Settings(
        workspace_root=tmp_path,
        max_agent_steps=10,
        max_duplicate_actions=2,
        max_stagnation_interventions=1,
        require_verification=False,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    tracer = RunTracer(trace_dir=tmp_path / "traces", run_id="stall_trace")

    # Initial valid edit on other.py so modified_files & last_meaningful_action are populated honestly
    ok_edit = ToolCall(
        id="ok_1",
        function=FunctionCall(name="edit_file", arguments={"path": "other.py", "old_text": "z = 0", "new_text": "z = 1"}),
    )
    bad_edit = ToolCall(
        id="bad_1",
        function=FunctionCall(name="edit_file", arguments={"path": "calc.py", "old_text": "def mul(a, b): return a + b", "new_text": "def mul(a, b): return a * b"}),
    )
    prov = ScriptedProvider(
        settings,
        [
            GenerationResponse(tool_calls=[ok_edit], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_edit], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[bad_edit], finish_reason=FinishReason.TOOL_CALLS),  # intervention #1
            GenerationResponse(tool_calls=[bad_edit], finish_reason=FinishReason.TOOL_CALLS),  # intervention exhausted -> STALLED!
        ],
    )
    res = Agent(prov, ConversationContext(), reg, settings, approval_callback=lambda _: True, tracer=tracer).run("Fix mul")

    assert res.status == AgentStatus.STALLED
    assert res.steps_executed == 4  # Stopped early cleanly well below max_agent_steps=10
    assert res.recovery_attempts == 1
    assert res.stagnation_type == StagnationType.REPEATED_FAILURE.value or res.stagnation_type == StagnationType.DUPLICATE_ACTION.value
    assert res.stagnation_summary is not None
    summary = res.stagnation_summary
    for key in (
        "stagnation_classification",
        "last_meaningful_action",
        "last_failed_action",
        "failure_reason",
        "recovery_attempts",
        "files_created_or_modified",
        "verification_status",
        "remaining_known_work",
    ):
        assert key in summary
    assert "other.py" in summary["files_created_or_modified"]

    trace_data = json.loads((tmp_path / "traces" / "stall_trace.json").read_text(encoding="utf-8"))
    assert trace_data["status"] == "stalled"
    assert trace_data["recovery_attempts"] == 1
    assert trace_data["stagnation_summary"]["stagnation_classification"] == summary["stagnation_classification"]
