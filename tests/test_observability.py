"""Comprehensive unit and controller integration tests for Phase 6 observability, tracing, events, and secret redaction (Scenarios 34-59)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from click.testing import CliRunner
import pytest

from yok_ai.agent.checkpoint import CheckpointManager
from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
from yok_ai.agent.tracer import RunTracer
from yok_ai.cli import main
from yok_ai.config import Settings
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.router import ModelRoleRouter
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    TokenUsage,
    ToolCall,
)
from yok_ai.metrics import (
    EVENT_SCHEMA_VERSION,
    REDACTION_LIMITATIONS_DISCLOSURE,
    REDACTION_PLACEHOLDER,
    ExecutionEventType,
    RunMetrics,
    TraceVerbosity,
    bound_and_redact_text,
    redact_payload,
    redact_payload_with_stats,
    redact_text,
)
from yok_ai.tools.policy import ApprovalPolicy
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.security import WorkspacePathValidator
from yok_ai.tools.workspace import register_workspace_tools


class _ScriptedProvider(LLMProvider):
    """Deterministic scripted provider for controller observability tests."""

    def __init__(self, responses: List[Any], settings: Optional[Settings] = None) -> None:
        super().__init__(settings or Settings())
        self._responses = list(responses)
        self.calls: List[GenerationRequest] = []

    @property
    def name(self) -> str:
        return "ollama"

    def check_health(self, model_name: Optional[str] = None) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url=self.settings.ollama_base_url,
            model_name=model_name or self.settings.model_name,
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True, response_time_ms=1.0)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.calls.append(request)
        if not self._responses:
            raise AssertionError("ScriptedProvider exhausted unexpectedly.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _setup_agent(
    tmp_path: Path,
    responses: List[Any],
    *,
    tracer: Optional[RunTracer] = None,
    dual_model: bool = False,
    require_verification: bool = False,
    pause_on_missing_approval: bool = False,
    approval_callback: Any = None,
    max_steps: int = 10,
    enable_metrics: bool = True,
    metrics_dir: Optional[Path] = None,
    metrics_json_path: Optional[Path] = None,
    metrics_overwrite: bool = False,
) -> tuple[Agent, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        workspace_root=ws,
        dual_model=dual_model,
        model_name="qwen2.5:3b",
        planner_model="qwen3:4b",
        coder_model="qwen2.5-coder:7b",
        max_agent_steps=max_steps,
        enable_finish_tool=True,
        require_verification=require_verification,
        pause_on_missing_approval=pause_on_missing_approval,
        enable_metrics=enable_metrics,
        metrics_dir=metrics_dir or (tmp_path / "metrics"),
        trace_dir=tmp_path / "traces",
    )
    validator = WorkspacePathValidator(ws)
    policy = ApprovalPolicy()
    registry = ToolRegistry()
    register_workspace_tools(
        registry=registry,
        workspace_root=validator.workspace_root,
        shell_timeout=settings.shell_timeout,
        include_validator=True,
        enable_syntax_validation=True,
        policy=policy,
    )
    from yok_ai.tools.finish import FinishTaskTool

    registry.register(FinishTaskTool())
    provider = _ScriptedProvider(responses, settings=settings)
    router = ModelRoleRouter(provider, settings)
    ctx = ConversationContext(system_prompt="You are a coding agent.")
    agent = Agent(
        provider=provider,
        context=ctx,
        registry=registry,
        settings=settings,
        approval_callback=approval_callback,
        tracer=tracer,
        require_verification=require_verification,
        router=router,
        validate_models_before_run=False,
        approval_policy=policy,
        auto_approve=(approval_callback is None and not pause_on_missing_approval),
        enable_metrics=enable_metrics,
        metrics_dir=metrics_dir,
        metrics_json_path=metrics_json_path,
        metrics_overwrite=metrics_overwrite,
    )
    return agent, ws


# ---------------------------------------------------------------------------
# E. Secret Redaction & Privacy Guarantees (Scenarios 34-46)
# ---------------------------------------------------------------------------


def test_scenario_34_api_key_patterns_redacted() -> None:
    """S34: OpenAI, Google, GitHub, Slack, AWS, and HuggingFace key patterns are redacted."""
    keys = [
        "sk-proj-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ1234",
        "AIza" + "SyDummyKeyValue1234567890abcdef",
        "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyzABC",
        "xoxb" + "-12345678901-123456789012-DummySlackTokenValue",
        "AKIA" + "IOSFODNN7DUMMY99",
        "hf_" + "abcdefghijklmnopqrstuvwxyz1234",
    ]
    for k in keys:
        red = redact_text(f"token={k}")
        assert k not in red and "[REDACTED_" in red


def test_scenario_35_bearer_and_authorization_headers_redacted() -> None:
    """S35: Bearer, Basic, and Authorization/Cookie dict keys are redacted cleanly."""
    assert "[REDACTED_" in redact_text("Authorization: Bearer super_secret_jwt_payload_999")
    cleaned = redact_payload({"Authorization": "Bearer abcdef123456", "Cookie": "session=xyz", "safe": "ok"})
    assert cleaned["Authorization"] == REDACTION_PLACEHOLDER
    assert cleaned["Cookie"] == REDACTION_PLACEHOLDER
    assert cleaned["safe"] == "ok"


def test_scenario_36_url_userinfo_and_query_secrets_redacted_safely() -> None:
    """S36: URL userinfo credentials and sensitive query keys are redacted while keeping safe params."""
    red_url = redact_text(
        "https://alice:my_pass_123@api.example.com/v1/items?api_key=secret_q&token=tok_q&safe=1"
    )
    assert "my_pass_123" not in red_url
    assert "secret_q" not in red_url
    assert "tok_q" not in red_url
    assert "safe=1" in red_url
    assert "https://" in red_url and "api.example.com/v1/items" in red_url


def test_scenario_37_pem_private_key_blocks_redacted() -> None:
    """S37: Multi-line PEM private key material is redacted."""
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA123456\n-----END RSA PRIVATE KEY-----"
    assert redact_text(pem) == "[REDACTED_PRIVATE_KEY]"


def test_scenario_38_env_assignments_and_os_environ_secrets_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    """S38: Environment assignments and active sensitive env var literals are redacted."""
    monkeypatch.setenv("YOK_TEST_API_KEY", "SecretEnvValue998877")
    txt = "export DATABASE_PASSWORD=supersecretpw OPENAI_API_KEY=sk-1234567890abcdef123456 val=SecretEnvValue998877"
    red = redact_text(txt)
    assert "supersecretpw" not in red
    assert "SecretEnvValue998877" not in red
    assert "[REDACTED_" in red


def test_scenario_39_no_false_positive_on_telemetry_token_fields() -> None:
    """S39: Benign token metric field names are NEVER corrupted by key-based redaction."""
    payload = {
        "prompt_tokens": 123,
        "completion_tokens": 45,
        "total_tokens": 168,
        "max_tokens": 4096,
        "prompt_tokens_reported": 123,
        "completion_tokens_reported": 45,
        "token_metrics": {"reported_total_tokens": 168},
        "nested": {
            "Authorization": "Bearer secret_bearer_xyz_123",
            "api_key": "raw_key_secret",
            "custom_token_name": "ok_short",
        },
    }
    cleaned, count, categories = redact_payload_with_stats(payload)
    assert cleaned["prompt_tokens"] == 123
    assert cleaned["completion_tokens"] == 45
    assert cleaned["total_tokens"] == 168
    assert cleaned["max_tokens"] == 4096
    assert cleaned["token_metrics"]["reported_total_tokens"] == 168
    assert "[REDACTED_" in cleaned["nested"]["Authorization"]
    assert cleaned["nested"]["api_key"] == REDACTION_PLACEHOLDER
    assert count >= 2
    assert len(categories) >= 2


def test_scenario_40_deep_copy_never_mutates_input_payload() -> None:
    """S40: Redacting nested dictionaries leaves the caller's original dict object unmutated."""
    orig = {"api_key": "raw_secret_val", "nested": ["Bearer token_abcdef123456"]}
    cleaned = redact_payload(orig)
    assert orig["api_key"] == "raw_secret_val"
    assert cleaned["api_key"] == REDACTION_PLACEHOLDER


def test_scenario_41_explicit_redaction_limitations_disclosure_constant() -> None:
    """S41: Explicit disclosure constant clearly communicates pattern/key limitations."""
    assert "cannot guarantee" in REDACTION_LIMITATIONS_DISCLOSURE


def test_scenario_42_live_context_and_tools_preserved_while_traces_and_metrics_redacted(tmp_path: Path) -> None:
    """S42: Dummy credential in prompt/tool stays intact on disk and ConversationContext, while trace/JSONL/metrics redact it."""
    dummy_secret = "sk-live-DUMMYTESTSECRET998877665544332211"
    bearer_line = "Authorization: Bearer dummy_bearer_token_abcdef123456"
    tracer = RunTracer(
        trace_dir=tmp_path / "traces",
        run_id="redact_e2e_run",
        verbosity=TraceVerbosity.DEBUG_REDACTED,
    )
    metrics_out = tmp_path / "exported_metrics.json"
    responses = [
        GenerationResponse(
            content=f"Writing config note ({bearer_line})",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=100, completion_tokens_reported=20, total_tokens_reported=120),
            tool_calls=[
                ToolCall(
                    id="tc_w",
                    function=FunctionCall(
                        name="write_file",
                        arguments={"path": "notes.txt", "content": f"KEY={dummy_secret}\n{bearer_line}\n"},
                    ),
                )
            ],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=140, completion_tokens_reported=15, total_tokens_reported=155),
            tool_calls=[
                ToolCall(
                    id="tc_f",
                    function=FunctionCall(name="finish_task", arguments={"summary": f"Saved notes with {dummy_secret}"}),
                )
            ],
        ),
    ]
    agent, ws = _setup_agent(
        tmp_path,
        responses,
        tracer=tracer,
        require_verification=False,
        metrics_json_path=metrics_out,
        approval_callback=lambda _req: True,
    )
    res = agent.run(f"Create notes.txt referencing {dummy_secret}")
    assert res.status == AgentStatus.COMPLETED
    assert dummy_secret in (ws / "notes.txt").read_text(encoding="utf-8")
    assert any(dummy_secret in (m.content or "") for m in agent.context.get_messages() if m.role.value == "user")

    trace_raw = (tmp_path / "traces" / "redact_e2e_run.json").read_text(encoding="utf-8")
    events_raw = (tmp_path / "traces" / "redact_e2e_run.events.jsonl").read_text(encoding="utf-8")
    metrics_raw = metrics_out.read_text(encoding="utf-8")
    assert dummy_secret not in trace_raw
    assert "dummy_bearer_token_abcdef123456" not in trace_raw
    assert "[REDACTED_" in trace_raw
    assert dummy_secret not in events_raw
    assert dummy_secret not in metrics_raw
    assert "[REDACTED_" in metrics_raw


def test_scenario_43_tracer_tracks_redactions_applied_metadata(tmp_path: Path) -> None:
    """S43: Tracer increments redaction_metadata.redactions_applied accurately."""
    t = RunTracer(trace_dir=tmp_path / "t", run_id="red_count", verbosity=TraceVerbosity.DEBUG_REDACTED)
    t.start_run("task sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234")
    t.record_step(1, {"api_key": "my_secret_value_12345"}, None, 10, 5, [], [])
    t.end_run("completed")
    data = json.loads((tmp_path / "t" / "red_count.json").read_text(encoding="utf-8"))
    assert data["redaction_metadata"]["enabled"] is True
    assert data["redaction_metadata"]["redactions_applied"] >= 2


def test_scenario_44_cli_flag_redaction_and_redacted_before_truncation() -> None:
    """S44: CLI credential flags are redacted BEFORE tail/head text truncation hides trailing chars."""
    text = "--api-key SuperSecretFlagValue9988 " + ("Z" * 100)
    cleaned, truncated, hits = bound_and_redact_text(text, max_chars=45, redact=True)
    assert cleaned is not None
    assert "SuperSecretFlagValue9988" not in cleaned
    assert truncated is True and hits >= 1


def test_scenario_45_checkpoint_metrics_state_redacted_on_save(tmp_path: Path) -> None:
    """S45: Checkpoint persistence writes redacted metrics_state without mutating in-memory objects."""
    pause_resp = GenerationResponse(
        content="",
        model="qwen2.5:3b",
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=[ToolCall(id="tc_p", function=FunctionCall(name="write_file", arguments={"path": "p.txt", "content": "x"}))],
    )
    agent, ws = _setup_agent(tmp_path, [pause_resp], pause_on_missing_approval=True, approval_callback=None)
    secret_task = "Write p.txt using sk-proj-SecretTaskLeakPrevention1234"
    res = agent.run(secret_task)
    assert res.status == AgentStatus.BLOCKED
    raw_ckpt = (ws / ".yok_ai" / "checkpoint.json").read_text(encoding="utf-8")
    loaded_ckpt = CheckpointManager(ws).load_checkpoint()
    assert loaded_ckpt.metrics_state is not None
    assert "sk-proj-SecretTaskLeakPrevention1234" not in json.dumps(loaded_ckpt.metrics_state)
    assert "checkpoint" in raw_ckpt


def test_scenario_46_cli_metrics_show_json_and_banner_redact_secrets(tmp_path: Path) -> None:
    """S46: CLI metrics show --json and _format_agent_result / _display_run_banner redact secrets."""
    from yok_ai.cli import _display_run_banner, _format_agent_result
    from yok_ai.agent.controller import AgentResult
    from yok_ai.metrics import TelemetryCollector, save_run_metrics

    mdir = tmp_path / "m"
    c = TelemetryCollector(
        run_id="red_show",
        execution_mode="single_model",
        configured_models={"single": "qwen2.5:3b"},
        task_summary="Fetch sk-live-1234567890abcdef123456",
    )
    save_run_metrics(c.build_run_metrics(terminal_status="completed", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0), mdir / "red_show.json")
    out = CliRunner().invoke(main, ["metrics", "show", "red_show", "--metrics-dir", str(mdir), "--json"])
    assert out.exit_code == 0
    assert "1234567890abcdef123456" not in out.output

    # Verify CLI display helpers redact task, final_response, and errors without mutating AgentResult
    import click
    res = AgentResult(
        task="Write sk-live-CliBannerSecret12345678",
        status=AgentStatus.COMPLETED,
        final_response="Done sk-live-CliRespSecret12345678",
        error_message="Err Bearer CliErrSecretToken12345",
        steps_executed=1,
    )

    @click.command()
    def _echo_cmd() -> None:
        _display_run_banner(Settings(), res.task, True, tmp_path)
        _format_agent_result(res)

    cli_res = CliRunner().invoke(_echo_cmd)
    assert cli_res.exit_code == 0
    assert "CliBannerSecret12345678" not in cli_res.output
    assert "CliRespSecret12345678" not in cli_res.output
    assert "CliErrSecretToken12345" not in cli_res.output
    assert "CliBannerSecret12345678" in res.task


# ---------------------------------------------------------------------------
# F. RunTracer Verbosity Levels, Bounds, Resilience & Events (Scenarios 47-59)
# ---------------------------------------------------------------------------


def test_scenario_47_trace_level_off_writes_no_files(tmp_path: Path) -> None:
    """S47: TraceVerbosity.OFF produces zero trace/event files while RunMetrics remains intact."""
    tdir = tmp_path / "traces_off"
    tracer = RunTracer(trace_dir=tdir, run_id="off_run", verbosity=TraceVerbosity.OFF)
    resp = GenerationResponse(
        content="",
        model="qwen2.5:3b",
        finish_reason=FinishReason.TOOL_CALLS,
        usage=TokenUsage(prompt_tokens_reported=50, completion_tokens_reported=10, total_tokens_reported=60),
        tool_calls=[ToolCall(id="t1", function=FunctionCall(name="finish_task", arguments={"summary": "Done"}))],
    )
    agent, _ws = _setup_agent(tmp_path, [resp], tracer=tracer, require_verification=False)
    res = agent.run("Say done")
    assert res.status == AgentStatus.COMPLETED
    assert res.trace_path is None
    assert not tdir.exists() or list(tdir.iterdir()) == []
    assert res.metrics is not None


def test_scenario_48_trace_level_metadata_hides_raw_prompts_preserves_compat(tmp_path: Path) -> None:
    """S48: METADATA verbosity strips raw prompts/thinking while keeping Phase 1-5 trace fields."""
    raw_req = {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "secret_prompt"}], "tools": []}
    raw_resp = {"model": "qwen2.5:3b", "message": {"role": "assistant", "thinking": "chain", "content": "hello"}, "done_reason": "stop"}
    t = RunTracer(trace_dir=tmp_path / "t_meta", run_id="meta_run", verbosity=TraceVerbosity.METADATA)
    t.start_run("test task")
    t.record_step(1, raw_req, raw_resp, 10, 5, [], [{"tool_name": "write_file", "syntax_status": "valid", "approval_decision": "allow"}], role="single", model="qwen2.5:3b")
    t.end_run("completed")
    data = json.loads((tmp_path / "t_meta" / "meta_run.json").read_text(encoding="utf-8"))
    assert "request_json" not in data["steps"][0]
    assert "response_json" not in data["steps"][0]
    assert data["steps"][0]["request_summary"]["message_count"] == 1
    assert data["steps"][0]["response_summary"]["has_thinking"] is True
    assert data["steps"][0]["tool_results"][0]["syntax_status"] == "valid"


def test_scenario_49_trace_level_debug_redacted_includes_redacted_payloads(tmp_path: Path) -> None:
    """S49: DEBUG_REDACTED keeps redacted request_json and response_json per step."""
    raw_req = {"model": "qwen2.5:3b", "messages": [{"role": "user", "content": "secret_prompt sk-abc123456789012345678"}], "tools": []}
    raw_resp = {"model": "qwen2.5:3b", "message": {"role": "assistant", "thinking": "chain", "content": "hello"}, "done_reason": "stop"}
    t = RunTracer(trace_dir=tmp_path / "t_dbg", run_id="dbg_run", verbosity=TraceVerbosity.DEBUG_REDACTED)
    t.start_run("test task")
    t.record_step(1, raw_req, raw_resp, 10, 5, [], [], role="single", model="qwen2.5:3b")
    t.end_run("completed")
    raw_txt = (tmp_path / "t_dbg" / "dbg_run.json").read_text(encoding="utf-8")
    data = json.loads(raw_txt)
    assert "request_json" in data["steps"][0]
    assert "response_json" in data["steps"][0]
    assert "sk-abc123456789012345678" not in raw_txt
    assert "[REDACTED_API_KEY]" in raw_txt


def test_scenario_50_trace_size_bounding_and_truncation_metadata(tmp_path: Path) -> None:
    """S50: Output bounding and max_bytes cap enforce byte budgets and record truncation_metadata."""
    bounded, did_trunc, _ = bound_and_redact_text("A" * 500, max_chars=80)
    assert did_trunc is True and bounded is not None and len(bounded) <= 80

    t = RunTracer(
        trace_dir=tmp_path / "t_cap",
        run_id="cap_run",
        verbosity=TraceVerbosity.DEBUG_REDACTED,
        max_bytes=2200,
        max_text_chars=120,
        max_output_chars=150,
    )
    t.start_run("T" * 400)
    for i in range(1, 15):
        t.record_step(
            i,
            {"model": "m", "messages": [{"role": "user", "content": "X" * 300}]},
            {"model": "m", "message": {"role": "assistant", "content": "Y" * 300}},
            10,
            10,
            [],
            [{"output": "Z" * 400}],
        )
    t.end_run("completed")
    raw_bytes = (tmp_path / "t_cap" / "cap_run.json").read_bytes()
    assert len(raw_bytes) <= 2200
    parsed = json.loads(raw_bytes.decode("utf-8"))
    assert parsed["truncation_metadata"]["size_capped"] is True
    assert parsed["truncation_metadata"]["truncated_fields"] > 0


def test_scenario_51_jsonl_event_stream_ordered_lifecycle(tmp_path: Path) -> None:
    """S51: JSONL event stream emits strictly ordered versioned ExecutionEvents from RUN_STARTED to RUN_FINISHED."""
    tracer_ok = RunTracer(trace_dir=tmp_path / "ok_traces", run_id="ordered_events_run", verbosity=TraceVerbosity.METADATA)
    responses_ok = [
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=20, completion_tokens_reported=10, total_tokens_reported=30),
            tool_calls=[ToolCall(id="tc_w1", function=FunctionCall(name="write_file", arguments={"path": "hi.py", "content": "x = 1\n"}))],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=30, completion_tokens_reported=10, total_tokens_reported=40),
            tool_calls=[ToolCall(id="tc_f1", function=FunctionCall(name="finish_task", arguments={"summary": "Wrote hi.py"}))],
        ),
    ]
    agent_ok, _ = _setup_agent(tmp_path / "ok_ws", responses_ok, tracer=tracer_ok, require_verification=False, approval_callback=lambda _req: True)
    res_ok = agent_ok.run("Write hi.py")
    assert res_ok.status == AgentStatus.COMPLETED
    ev_lines = (tmp_path / "ok_traces" / "ordered_events_run.events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(line) for line in ev_lines]
    seqs = [e["sequence"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert all(e["schema_version"] == EVENT_SCHEMA_VERSION for e in events)
    ev_types = [e["event_type"] for e in events]
    assert ev_types[0] == ExecutionEventType.RUN_STARTED.value
    assert ExecutionEventType.TOOL_REQUESTED.value in ev_types
    assert ExecutionEventType.TOOL_APPROVED.value in ev_types
    assert ExecutionEventType.TOOL_EXECUTION_STARTED.value in ev_types
    assert ExecutionEventType.TOOL_EXECUTION_FINISHED.value in ev_types
    assert ExecutionEventType.COMPLETION_REQUESTED.value in ev_types
    assert ExecutionEventType.COMPLETION_ACCEPTED.value in ev_types
    assert ev_types[-1] == ExecutionEventType.RUN_FINISHED.value


def test_scenario_52_trace_write_failure_non_blocking(tmp_path: Path) -> None:
    """S52: Trace write failures record error visibility without aborting agent completion."""
    blocker = tmp_path / "file_not_dir"
    blocker.write_text("occupied", encoding="utf-8")
    tracer_bad = RunTracer(trace_dir=blocker, run_id="bad_trace_dir", verbosity=TraceVerbosity.METADATA)
    resp = GenerationResponse(
        content="",
        model="qwen2.5:3b",
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=[ToolCall(id="f1", function=FunctionCall(name="finish_task", arguments={"summary": "Done despite trace failure"}))],
    )
    agent, _ws = _setup_agent(tmp_path / "resilient", [resp], tracer=tracer_bad, require_verification=False)
    res = agent.run("Complete cleanly")
    assert res.status == AgentStatus.COMPLETED
    assert tracer_bad.last_write_error is not None
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.telemetry_completeness.trace_write_failures > 0


def test_scenario_53_e2e_anomaly_and_syntax_repair_episode_resolution(tmp_path: Path) -> None:
    """S53: End-to-end controller resolves both empty response regeneration and syntax error repair episodes."""
    tracer = RunTracer(trace_dir=tmp_path / "e2e_traces", run_id="e2e_recovery_run", verbosity=TraceVerbosity.METADATA)
    responses = [
        GenerationResponse(content="", model="qwen2.5:3b", finish_reason=FinishReason.STOP, usage=TokenUsage(prompt_tokens_reported=15, completion_tokens_reported=0, total_tokens_reported=15)),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=25, completion_tokens_reported=12, total_tokens_reported=37),
            tool_calls=[ToolCall(id="tc_bad_py", function=FunctionCall(name="write_file", arguments={"path": "bad.py", "content": "def broken(:\n"}))],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=40, completion_tokens_reported=14, total_tokens_reported=54),
            tool_calls=[ToolCall(id="tc_good_py", function=FunctionCall(name="write_file", arguments={"path": "bad.py", "content": "def ok():\n    return 1\n"}))],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=50, completion_tokens_reported=10, total_tokens_reported=60),
            tool_calls=[ToolCall(id="tc_done", function=FunctionCall(name="finish_task", arguments={"summary": "Fixed and wrote bad.py"}))],
        ),
    ]
    agent, _ws = _setup_agent(tmp_path / "rec_e2e", responses, tracer=tracer, require_verification=False, approval_callback=lambda _req: True)
    res = agent.run("Write valid bad.py")
    assert res.status == AgentStatus.COMPLETED
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.recovery_metrics.inline_response_regenerations == 1
    assert rm.recovery_metrics.syntax_repair_attempts == 1
    assert rm.recovery_metrics.episodes_started == 2
    assert rm.recovery_metrics.episodes_resolved == 2
    assert rm.filesystem_metrics.syntax_rejected_mutations == 1
    assert rm.filesystem_metrics.mutation_operations_count == 1


def test_scenario_54_dual_model_planner_failure_emits_plan_rejected(tmp_path: Path) -> None:
    """S54: Exhausted TaskPlanner emits PLAN_REJECTED event and preserves failed planner invocation telemetry."""
    bad = GenerationResponse(content="not json", model="qwen3:4b", finish_reason=FinishReason.STOP, usage=TokenUsage(prompt_tokens_reported=20, completion_tokens_reported=5, total_tokens_reported=25))
    tracer = RunTracer(trace_dir=tmp_path / "plan_fail", run_id="plan_fail_run")
    agent, _ = _setup_agent(tmp_path / "pf_ws", [bad, bad, bad, bad], tracer=tracer, dual_model=True, require_verification=False)
    res = agent.run("Do plan")
    assert res.status == AgentStatus.ERROR
    ev_lines = (tmp_path / "plan_fail" / "plan_fail_run.events.jsonl").read_text(encoding="utf-8").splitlines()
    types = [json.loads(line)["event_type"] for line in ev_lines]
    assert ExecutionEventType.PLAN_REJECTED.value in types
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.model_metrics["planner"].failed_invocations >= 1


def test_scenario_55_pause_awaiting_approval_and_resume_lifecycle(tmp_path: Path) -> None:
    """S55: Pause on missing approval persists metrics_state; resume keeps run_id and finishes cleanly."""
    pause_responses = [
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            usage=TokenUsage(prompt_tokens_reported=20, completion_tokens_reported=10, total_tokens_reported=30),
            tool_calls=[ToolCall(id="tc_p1", function=FunctionCall(name="write_file", arguments={"path": "p.txt", "content": "hello"}))],
        ),
    ]
    paused_agent, ws_p = _setup_agent(
        tmp_path / "pause_e2e",
        pause_responses,
        require_verification=False,
        pause_on_missing_approval=True,
        approval_callback=None,
    )
    r_paused = paused_agent.run("Write p.txt")
    assert r_paused.status == AgentStatus.BLOCKED
    ckpt = CheckpointManager(ws_p).load_checkpoint()
    assert ckpt.metrics_state is not None

    resume_agent, _ = _setup_agent(
        tmp_path / "pause_e2e",
        [
            GenerationResponse(
                content="",
                model="qwen2.5:3b",
                finish_reason=FinishReason.TOOL_CALLS,
                usage=TokenUsage(prompt_tokens_reported=25, completion_tokens_reported=8, total_tokens_reported=33),
                tool_calls=[ToolCall(id="tc_pf", function=FunctionCall(name="finish_task", arguments={"summary": "Completed p.txt"}))],
            )
        ],
        require_verification=False,
        approval_callback=lambda _req: True,
    )
    resume_agent.settings.workspace_root = ws_p
    r_resumed = resume_agent.run(resume_checkpoint=ckpt)
    assert r_resumed.status == AgentStatus.COMPLETED
    rm_res = RunMetrics.model_validate(r_resumed.metrics)
    assert rm_res.run_id == ckpt.run_id
    assert len(rm_res.execution_session_ids) == 2
    assert rm_res.checkpoint_metrics.resumed_sessions == 1
    assert (ws_p / "p.txt").read_text(encoding="utf-8") == "hello"


def test_scenario_56_verification_invalidation_event_after_mutation(tmp_path: Path) -> None:
    """S56: Mutating workspace after passing pytest invalidates fresh evidence and emits VERIFICATION_INVALIDATED."""
    tracer = RunTracer(trace_dir=tmp_path / "inv_t", run_id="inv_ev_run")
    ws_prep = tmp_path / "ws"
    ws_prep.mkdir(parents=True, exist_ok=True)
    (ws_prep / "test_ok.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8")
    responses = [
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[ToolCall(id="t1", function=FunctionCall(name="run_command", arguments={"command": "pytest -q"}))],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[ToolCall(id="t2", function=FunctionCall(name="write_file", arguments={"path": "extra.py", "content": "x = 1\n"}))],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[ToolCall(id="t3", function=FunctionCall(name="run_command", arguments={"command": "pytest -q"}))],
        ),
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            tool_calls=[ToolCall(id="t4", function=FunctionCall(name="finish_task", arguments={"summary": "Verified after edit"}))],
        ),
    ]
    agent, _ = _setup_agent(tmp_path, responses, tracer=tracer, require_verification=True, approval_callback=lambda _req: True)
    res = agent.run("Test and add extra.py")
    assert res.status == AgentStatus.COMPLETED
    ev_lines = (tmp_path / "inv_t" / "inv_ev_run.events.jsonl").read_text(encoding="utf-8").splitlines()
    types = [json.loads(line)["event_type"] for line in ev_lines]
    assert ExecutionEventType.VERIFICATION_INVALIDATED.value in types
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.verification_metrics.reverification_attempts == 1


def test_scenario_57_cli_no_metrics_and_metrics_json_conflict() -> None:
    """S57: Combining --no-metrics and --metrics-json fails fast with UsageError before execution."""
    res = CliRunner().invoke(main, ["run", "Task", "--no-metrics", "--metrics-json", "out.json"])
    assert res.exit_code != 0
    assert "cannot be combined" in res.output


def test_scenario_58_cli_metrics_json_overwrite_guard(tmp_path: Path) -> None:
    """S58: Passing existing --metrics-json without --overwrite-metrics fails upfront safely."""
    existing = tmp_path / "already_here.json"
    existing.write_text("{}", encoding="utf-8")
    res = CliRunner().invoke(main, ["run", "Task", "--metrics-json", str(existing)])
    assert res.exit_code != 0
    assert "already exists" in res.output


def test_scenario_59_cli_metrics_export_failure_records_warning_not_crash(tmp_path: Path) -> None:
    """S59: Metrics export failure inside controller increments metrics_export_failures without losing result."""
    bad_export_dir = tmp_path / "not_a_file"
    bad_export_dir.mkdir()
    resp = GenerationResponse(
        content="",
        model="qwen2.5:3b",
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=[ToolCall(id="f1", function=FunctionCall(name="finish_task", arguments={"summary": "Done"}))],
    )
    agent, _ = _setup_agent(tmp_path / "exp_fail", [resp], metrics_json_path=bad_export_dir)
    res = agent.run("Complete run")
    assert res.status == AgentStatus.COMPLETED
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.telemetry_completeness.metrics_export_failures == 1
    assert any("Metrics export failed" in w for w in rm.telemetry_warnings)
