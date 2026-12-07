"""Comprehensive unit and integration tests for Phase 6 YOK AI runtime metrics (Scenarios 1-33, 60-67)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from click.testing import CliRunner
import httpx
import pytest

from yok_ai.agent.checkpoint import (
    CheckpointExecutionConfig,
    CheckpointManager,
    CheckpointProviderConfig,
    TaskCheckpoint,
)
from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
from yok_ai.agent.stagnation import StagnationType
from yok_ai.cli import main
from yok_ai.config import Settings, load_settings
from yok_ai.exceptions import TelemetryError
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.providers.ollama import OllamaProvider
from yok_ai.llm.router import ModelRoleRouter
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    ProviderTimingMetadata,
    Role,
    TokenUsage,
    ToolCall,
)
from yok_ai.metrics import (
    METRICS_SCHEMA_VERSION,
    RunMetrics,
    TelemetryCollector,
    TraceVerbosity,
    compare_runs,
    compute_generation_throughput,
    compute_latency_stats,
    compute_percentile_inclusive,
    format_cli_metrics_summary,
    format_comparison_report,
    format_metrics_list_table,
    list_stored_metrics,
    load_run_metrics,
    ns_to_seconds,
    safe_rate,
    save_run_metrics,
)
from yok_ai.tools.policy import ApprovalPolicy
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.security import WorkspacePathValidator
from yok_ai.tools.workspace import register_workspace_tools
from yok_ai.verifier import (
    CheckStatus,
    CheckType,
    EvidenceFreshness,
    ProjectTechnology,
    VerificationCheck,
    VerificationEvidenceRecord,
)


class _ScriptedProvider(LLMProvider):
    """Deterministic scripted LLMProvider for metrics and lifecycle tests."""

    def __init__(
        self,
        responses: List[Any],
        *,
        settings: Optional[Settings] = None,
        provider_name: str = "ollama",
        installed_models: Optional[List[str]] = None,
    ) -> None:
        super().__init__(settings or Settings())
        self._responses = list(responses)
        self._provider_name = provider_name
        self._installed = set(installed_models or ["qwen2.5:3b", "qwen3:4b", "qwen2.5-coder:7b"])
        self.calls: List[GenerationRequest] = []

    @property
    def name(self) -> str:
        return self._provider_name

    def check_health(self, model_name: Optional[str] = None) -> HealthStatus:
        target = model_name or self.settings.model_name
        return HealthStatus(
            service_reachable=True,
            model_installed=target in self._installed,
            base_url=self.settings.ollama_base_url,
            model_name=target,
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


class _FakeClock:
    """Deterministic monotonic clock for testing active vs wall time cleanly."""

    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _build_workspace_agent(
    tmp_path: Path,
    responses: List[Any],
    *,
    dual_model: bool = False,
    require_finish: bool = True,
    require_verification: bool = False,
    enable_metrics: bool = True,
    metrics_dir: Optional[Path] = None,
    metrics_json_path: Optional[Path] = None,
    metrics_overwrite: bool = False,
    auto_approve: bool = True,
    max_steps: int = 10,
) -> tuple[Agent, _ScriptedProvider, Path]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        workspace_root=ws,
        dual_model=dual_model,
        model_name="qwen2.5:3b",
        planner_model="qwen3:4b",
        coder_model="qwen2.5-coder:7b",
        max_agent_steps=max_steps,
        enable_finish_tool=require_finish,
        require_verification=require_verification,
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
        enable_syntax_validation=settings.enable_syntax_validation,
        syntax_validation_timeout=settings.syntax_validation_timeout,
        policy=policy,
    )
    if require_finish:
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
        approval_callback=(lambda _req: True) if auto_approve else None,
        require_verification=require_verification,
        router=router,
        validate_models_before_run=False,
        approval_policy=policy,
        auto_approve=auto_approve,
        enable_metrics=enable_metrics,
        metrics_dir=metrics_dir,
        metrics_json_path=metrics_json_path,
        metrics_overwrite=metrics_overwrite,
    )
    return agent, provider, ws


# ---------------------------------------------------------------------------
# A. Model, Token, Timing & Math Precision (Scenarios 1-10)
# ---------------------------------------------------------------------------


def test_scenario_01_single_model_telemetry_attribution(tmp_path: Path) -> None:
    """S1: Single-model mode populates only 'single' role without planner/coder hallucination."""
    responses = [
        GenerationResponse(
            content="",
            model="qwen2.5:3b",
            finish_reason=FinishReason.TOOL_CALLS,
            latency_seconds=0.4,
            usage=TokenUsage(
                prompt_tokens=120,
                completion_tokens=30,
                total_tokens=150,
                prompt_tokens_reported=120,
                completion_tokens_reported=30,
                total_tokens_reported=150,
            ),
            provider_timing=ProviderTimingMetadata(
                total_duration_seconds=0.35,
                load_duration_seconds=0.05,
                prompt_eval_duration_seconds=0.1,
                eval_duration_seconds=0.15,
            ),
            tool_calls=[
                ToolCall(
                    id="tc1",
                    function=FunctionCall(name="finish_task", arguments={"summary": "Done"}),
                )
            ],
        )
    ]
    agent, _prov, _ws = _build_workspace_agent(
        tmp_path, responses, dual_model=False, require_verification=False
    )
    res = agent.run("Complete task")
    assert res.status == AgentStatus.COMPLETED
    assert res.metrics is not None
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.execution_mode == "single_model"
    assert set(rm.model_metrics.keys()) == {"single"}
    sm = rm.model_metrics["single"]
    assert sm.attempted_invocations == 1
    assert sm.successful_invocations == 1
    assert sm.prompt_tokens == 120
    assert sm.completion_tokens == 30
    assert sm.total_tokens == 150
    assert sm.generation_tokens_per_second == pytest.approx(200.0, rel=1e-4)


def test_scenario_02_dual_model_planner_coder_role_attribution(tmp_path: Path) -> None:
    """S2: Dual-model separates planner and coder invocations including failed planner retry."""
    bad_plan = GenerationResponse(
        content="not json",
        model="qwen3:4b",
        finish_reason=FinishReason.STOP,
        latency_seconds=0.25,
        usage=TokenUsage(
            prompt_tokens_reported=40,
            completion_tokens_reported=10,
            total_tokens_reported=50,
        ),
        provider_timing=ProviderTimingMetadata(
            total_duration_seconds=0.22, eval_duration_seconds=0.1
        ),
    )
    good_plan = GenerationResponse(
        content=json.dumps(
            {
                "objective": "Finish work",
                "steps": ["Call finish_task"],
                "expected_deliverables": [],
                "verification_commands": [],
            }
        ),
        model="qwen3:4b",
        finish_reason=FinishReason.STOP,
        latency_seconds=0.35,
        usage=TokenUsage(
            prompt_tokens_reported=60,
            completion_tokens_reported=25,
            total_tokens_reported=85,
        ),
        provider_timing=ProviderTimingMetadata(
            total_duration_seconds=0.3, eval_duration_seconds=0.125
        ),
    )
    coder_resp = GenerationResponse(
        content="",
        model="qwen2.5-coder:7b",
        finish_reason=FinishReason.TOOL_CALLS,
        latency_seconds=0.5,
        usage=TokenUsage(
            prompt_tokens_reported=200,
            completion_tokens_reported=40,
            total_tokens_reported=240,
        ),
        provider_timing=ProviderTimingMetadata(
            total_duration_seconds=0.45, eval_duration_seconds=0.2
        ),
        tool_calls=[
            ToolCall(
                id="tc_c1",
                function=FunctionCall(name="finish_task", arguments={"summary": "Done"}),
            )
        ],
    )
    agent, _prov, _ws = _build_workspace_agent(
        tmp_path,
        [bad_plan, good_plan, coder_resp],
        dual_model=True,
        require_verification=False,
    )
    res = agent.run("Do dual model task")
    assert res.status == AgentStatus.COMPLETED
    rm = RunMetrics.model_validate(res.metrics)
    assert rm.execution_mode == "dual_model"
    assert set(rm.model_metrics.keys()) == {"planner", "coder"}
    assert rm.model_metrics["planner"].attempted_invocations == 2
    assert rm.model_metrics["planner"].failed_invocations == 1
    assert rm.model_metrics["planner"].recovery_regenerations == 1
    assert rm.model_metrics["planner"].total_tokens == 135
    assert rm.model_metrics["coder"].attempted_invocations == 1
    assert rm.model_metrics["coder"].total_tokens == 240
    assert rm.token_metrics.reported_total_tokens == 375
    assert rm.token_metrics.completeness_label == "complete"


def test_scenario_03_ollama_nanosecond_timing_parsing() -> None:
    """S3: Ollama provider converts valid non-negative ns durations accurately and rejects invalid ones."""
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:3b",
                    "message": {"role": "assistant", "content": "hi"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 42,
                    "eval_count": 18,
                    "total_duration": 1_500_000_000,
                    "load_duration": 250_000_000,
                    "prompt_eval_duration": 300_000_000,
                    "eval_duration": 900_000_000,
                },
            )
        return httpx.Response(200, json={"models": []})

    client = httpx.Client(transport=httpx.MockTransport(_handler), base_url="http://localhost:11434")
    provider = OllamaProvider(Settings(ollama_base_url="http://localhost:11434"))
    provider._client = client
    resp = provider.generate(
        GenerationRequest(
            model="qwen2.5:3b",
            messages=[Message(role=Role.USER, content="hi")],
            temperature=0.0,
        )
    )
    assert resp.usage.prompt_tokens_reported == 42
    assert resp.usage.completion_tokens_reported == 18
    assert resp.usage.total_tokens_reported == 60
    assert resp.provider_timing is not None
    assert resp.provider_timing.total_duration_ns == 1_500_000_000
    assert resp.provider_timing.total_duration_seconds == 1.5
    assert resp.provider_timing.load_duration_seconds == 0.25
    assert resp.provider_timing.prompt_eval_duration_seconds == 0.3
    assert resp.provider_timing.eval_duration_seconds == 0.9
    assert ns_to_seconds(None) is None
    assert ns_to_seconds(-100) is None
    assert ns_to_seconds(True) is None  # type: ignore[arg-type]
    assert ns_to_seconds(0) == 0.0


def test_scenario_04_missing_token_metadata_preserved_as_none() -> None:
    """S4: Missing reported tokens stay None / unavailable without fabricated zero estimates."""
    c = TelemetryCollector(
        run_id="r_missing_tok",
        execution_mode="single_model",
        configured_models={"single": "mock-model"},
    )
    c.record_model_invocation(
        invocation_id="i1",
        role="single",
        configured_model="mock-model",
        prompt_tokens_reported=None,
        completion_tokens_reported=None,
        request_latency_seconds=0.5,
    )
    rm = c.build_run_metrics(
        terminal_status="completed",
        steps_executed=1,
        authorized_step_budget=10,
        total_recovery_attempts=0,
    )
    assert rm.token_metrics.reported_prompt_tokens is None
    assert rm.token_metrics.reported_completion_tokens is None
    assert rm.token_metrics.reported_total_tokens is None
    assert rm.token_metrics.completeness_label == "unavailable"
    assert rm.model_metrics["single"].prompt_tokens is None
    assert rm.model_metrics["single"].generation_tokens_per_second is None
    cli_txt = format_cli_metrics_summary(rm)
    assert "prompt=N/A" in cli_txt
    assert "throughput=N/A" in cli_txt


def test_scenario_05_partial_token_metadata_completeness() -> None:
    """S5: Partial reported token counts yield 'partial' completeness without fabricating unknowns."""
    c = TelemetryCollector(
        run_id="r_part_tok",
        execution_mode="single_model",
        configured_models={"single": "m"},
    )
    c.record_model_invocation(
        invocation_id="i1",
        role="single",
        configured_model="m",
        prompt_tokens_reported=100,
        completion_tokens_reported=None,
    )
    c.record_model_invocation(
        invocation_id="i2",
        role="single",
        configured_model="m",
        prompt_tokens_reported=None,
        completion_tokens_reported=None,
    )
    rm = c.build_run_metrics(
        terminal_status="completed",
        steps_executed=2,
        authorized_step_budget=10,
        total_recovery_attempts=0,
    )
    assert rm.token_metrics.completeness_label == "partial"
    assert rm.token_metrics.invocations_partial_metadata == 1
    assert rm.token_metrics.invocations_without_metadata == 1
    assert rm.token_metrics.reported_prompt_tokens == 100
    assert rm.token_metrics.reported_completion_tokens is None
    assert rm.token_metrics.reported_total_tokens == 100
    assert any("partial total" in w for w in rm.telemetry_warnings)


def test_scenario_06_throughput_zero_and_negative_duration_returns_none() -> None:
    """S6: Zero, negative, or missing duration/tokens never fabricate throughput or divide by zero."""
    assert compute_generation_throughput(100, 0.0) is None
    assert compute_generation_throughput(100, -1.0) is None
    assert compute_generation_throughput(100, None) is None
    assert compute_generation_throughput(None, 2.0) is None
    assert compute_generation_throughput(-5, 2.0) is None


def test_scenario_07_throughput_positive_duration_precision() -> None:
    """S7: Positive eval_duration_seconds computes exact generation tokens per second."""
    assert compute_generation_throughput(50, 2.0) == 25.0
    assert compute_generation_throughput(150, 0.75) == 200.0


def test_scenario_08_latency_percentile_small_and_large_samples() -> None:
    """S8: Inclusive R-7 percentile formula works deterministically for n=0, n=1, n=2, and n=21."""
    assert compute_percentile_inclusive([], 0.95) is None
    s0 = compute_latency_stats([])
    assert s0.sample_count == 0 and s0.p95_seconds is None

    s1 = compute_latency_stats([1.25])
    assert s1.sample_count == 1
    assert s1.min_seconds == 1.25
    assert s1.max_seconds == 1.25
    assert s1.mean_seconds == 1.25
    assert s1.median_seconds == 1.25
    assert s1.p95_seconds == 1.25

    s2 = compute_latency_stats([1.0, 2.0])
    assert s2.p95_seconds == pytest.approx(1.95, rel=1e-6)

    samples = [float(x) for x in range(1, 22)]
    s21 = compute_latency_stats(samples)
    assert s21.p95_seconds == pytest.approx(20.0, rel=1e-6)


def test_scenario_09_invocation_deduplication_by_id() -> None:
    """S9: Recording the same invocation_id twice never double-counts calls, tokens, or duration."""
    c = TelemetryCollector(
        run_id="r_dedup",
        execution_mode="single_model",
        configured_models={"single": "qwen2.5:3b"},
    )
    c.record_model_invocation(
        invocation_id="inv_dup",
        role="single",
        configured_model="qwen2.5:3b",
        step=1,
        prompt_tokens_reported=50,
        completion_tokens_reported=20,
        request_latency_seconds=0.3,
    )
    c.record_model_invocation(
        invocation_id="inv_dup",
        role="single",
        configured_model="qwen2.5:3b",
        step=1,
        prompt_tokens_reported=50,
        completion_tokens_reported=20,
        request_latency_seconds=0.3,
    )
    rm = c.build_run_metrics(
        terminal_status="completed",
        steps_executed=1,
        authorized_step_budget=10,
        total_recovery_attempts=0,
    )
    assert rm.budget_metrics.model_invocations_consumed == 1
    assert rm.model_metrics["single"].attempted_invocations == 1
    assert rm.token_metrics.reported_total_tokens == 70


def test_scenario_10_planner_replan_attribution() -> None:
    """S10: Planner re-planning invocations accumulate under planner role cleanly."""
    c = TelemetryCollector(
        run_id="r_replan",
        execution_mode="dual_model",
        configured_models={"planner": "qwen3:4b", "coder": "qwen2.5-coder:7b"},
    )
    c.record_model_invocation(
        invocation_id="inv_p1",
        role="planner",
        configured_model="qwen3:4b",
        step=0,
        is_planning=True,
        prompt_tokens_reported=50,
        completion_tokens_reported=20,
        request_latency_seconds=0.3,
    )
    c.record_model_invocation(
        invocation_id="inv_p2",
        role="planner",
        configured_model="qwen3:4b",
        step=3,
        is_planning=True,
        prompt_tokens_reported=70,
        completion_tokens_reported=30,
        request_latency_seconds=0.4,
    )
    rm = c.build_run_metrics(
        terminal_status="completed",
        steps_executed=3,
        authorized_step_budget=10,
        total_recovery_attempts=1,
    )
    assert rm.model_metrics["planner"].attempted_invocations == 2
    assert rm.timing_metrics.planner_invocation_seconds == pytest.approx(0.7, rel=1e-6)
    assert rm.token_metrics.by_role["planner"]["reported_total_tokens"] == 170


# ---------------------------------------------------------------------------
# B. Tool Lifecycle, Denominators & Failure Attribution (Scenarios 11-18)
# ---------------------------------------------------------------------------


def test_scenario_11_per_tool_lifecycle_counts_and_durations() -> None:
    """S11: Distinct tool names record independent counts and duration statistics."""
    c = TelemetryCollector(
        run_id="r_per_tool", execution_mode="single_model", configured_models={"single": "m"}
    )
    c.record_tool_requested("c1", "read_file", 1)
    c.record_tool_approval("c1", "read_file", 1, policy_decision="allow", approved=None)
    c.record_tool_started("c1", "read_file", 1)
    c.record_tool_outcome("c1", "read_file", 1, executed=True, is_error=False, duration_seconds=0.2)

    c.record_tool_requested("c2", "write_file", 2)
    c.record_tool_approval("c2", "write_file", 2, policy_decision="require_approval", approved=True)
    c.record_tool_started("c2", "write_file", 2)
    c.record_tool_outcome("c2", "write_file", 2, executed=True, is_error=False, duration_seconds=0.6)

    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm.tool_metrics.by_tool["read_file"].executed_calls == 1
    assert rm.tool_metrics.by_tool["read_file"].mean_duration_seconds == pytest.approx(0.2)
    assert rm.tool_metrics.by_tool["write_file"].approved_calls == 1
    assert rm.tool_metrics.mean_duration_seconds == pytest.approx(0.4)
    assert rm.tool_metrics.max_duration_seconds == pytest.approx(0.6)


def test_scenario_12_zero_denominator_rates_return_none() -> None:
    """S12: Zero requested/executed/evaluated tools yield None rates without division by zero."""
    assert safe_rate(0, 0) is None
    c0 = TelemetryCollector(run_id="r0", execution_mode="single_model", configured_models={"single": "m"})
    rm0 = c0.build_run_metrics(
        terminal_status="completed", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm0.tool_metrics.execution_success_rate is None
    assert rm0.tool_metrics.request_fulfillment_rate is None
    assert rm0.tool_metrics.policy_denial_rate is None


def test_scenario_13_denied_calls_and_rate_denominators() -> None:
    """S13: Policy/user denials separate execution_success_rate, fulfillment_rate, and denial_rate."""
    c = TelemetryCollector(
        run_id="r_denials", execution_mode="single_model", configured_models={"single": "m"}
    )
    c.record_tool_requested("c1", "read_file", 1)
    c.record_tool_approval("c1", "read_file", 1, policy_decision="allow", approved=None)
    c.record_tool_started("c1", "read_file", 1)
    c.record_tool_outcome("c1", "read_file", 1, executed=True, is_error=False, duration_seconds=0.1)

    c.record_tool_requested("c2", "run_command", 1)
    c.record_tool_approval("c2", "run_command", 1, policy_decision="deny", approved=False, reason="blocked")
    c.record_tool_outcome("c2", "run_command", 1, executed=False, is_error=True, error_category="policy_denied")

    c.record_tool_requested("c3", "write_file", 2)
    c.record_tool_approval("c3", "write_file", 2, policy_decision="require_approval", approved=False)
    c.record_tool_outcome("c3", "write_file", 2, executed=False, is_error=True, error_category="approval_denied")

    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=5, total_recovery_attempts=0
    )
    tm = rm.tool_metrics
    assert tm.requested_calls == 3
    assert tm.executed_calls == 1
    assert tm.policy_denied_calls == 1
    assert tm.user_denied_calls == 1
    assert tm.execution_success_rate == pytest.approx(1.0)
    assert tm.request_fulfillment_rate == pytest.approx(1 / 3, rel=1e-4)
    assert tm.policy_denial_rate == pytest.approx(1 / 3, rel=1e-4)


def test_scenario_14_argument_validation_rejection_not_executed() -> None:
    """S14: Argument validation failures count under argument_validation_rejections, not executed_calls."""
    c = TelemetryCollector(run_id="r_arg", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("c1", "write_file", 1)
    c.record_tool_outcome(
        "c1", "write_file", 1, executed=False, is_error=True, error_category="argument_error", path="x.py"
    )
    rm = c.build_run_metrics(
        terminal_status="incomplete", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm.tool_metrics.argument_validation_rejections == 1
    assert rm.tool_metrics.executed_calls == 0


def test_scenario_15_nonzero_exit_command_tracked_cleanly() -> None:
    """S15: Verification command executed cleanly returns exit status cleanly in metrics without crash."""
    c = TelemetryCollector(run_id="r_cmd", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("cmd1", "run_command", 1)
    c.record_tool_started("cmd1", "run_command", 1)
    c.record_tool_outcome(
        "cmd1",
        "run_command",
        1,
        executed=True,
        is_error=False,
        duration_seconds=0.45,
        output="Exit Code: 1\nAssertionError",
        is_verification_cmd=True,
    )
    rm = c.build_run_metrics(
        terminal_status="incomplete", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm.tool_metrics.by_tool["run_command"].executed_calls == 1
    assert rm.timing_metrics.verification_seconds == pytest.approx(0.45)


def test_scenario_16_truncated_tool_output_counter() -> None:
    """S16: Truncated tool output flags increment truncated_output_count."""
    c = TelemetryCollector(run_id="r_trunc", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("t1", "read_file", 1)
    c.record_tool_started("t1", "read_file", 1)
    c.record_tool_outcome(
        "t1", "read_file", 1, executed=True, is_error=False, duration_seconds=0.1, truncated=True
    )
    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm.tool_metrics.truncated_output_count == 1
    assert rm.tool_metrics.by_tool["read_file"].truncated_output_count == 1


def test_scenario_17_timeout_and_launch_failure_categories() -> None:
    """S17: Timeouts and launch failures increment typed failure counters and error distribution."""
    c = TelemetryCollector(run_id="r_fail", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("t1", "run_command", 1)
    c.record_tool_started("t1", "run_command", 1)
    c.record_tool_outcome(
        "t1", "run_command", 1, executed=True, is_error=True, error_category="timeout", duration_seconds=30.0
    )
    c.record_tool_requested("t2", "run_command", 2)
    c.record_tool_started("t2", "run_command", 2)
    c.record_tool_outcome(
        "t2",
        "run_command",
        2,
        executed=True,
        is_error=True,
        error_category="launch_failure",
        duration_seconds=0.05,
    )
    rm = c.build_run_metrics(
        terminal_status="incomplete", steps_executed=2, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm.tool_metrics.timed_out_executions == 1
    assert rm.tool_metrics.launch_failures == 1
    assert rm.tool_metrics.error_category_distribution == {"timeout": 1, "launch_failure": 1}


def test_scenario_18_uncertain_interrupted_tool_excluded_from_completed_denominator() -> None:
    """S18: Started-uncompleted and None-outcome tools go to cancelled_or_uncertain, not completed denominator."""
    c = TelemetryCollector(run_id="r_unc", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("t1", "edit_file", 1)
    c.record_tool_started("t1", "edit_file", 1)
    c.record_tool_requested("t2", "run_command", 2)
    c.record_tool_started("t2", "run_command", 2)
    c.record_tool_outcome("t2", "run_command", 2, executed=True, is_error=None)
    c.record_tool_requested("t3", "read_file", 3)
    c.record_tool_started("t3", "read_file", 3)
    c.record_tool_outcome("t3", "read_file", 3, executed=True, is_error=False, duration_seconds=0.05)

    rm = c.build_run_metrics(
        terminal_status="interrupted", steps_executed=3, authorized_step_budget=5, total_recovery_attempts=0
    )
    assert rm.tool_metrics.executed_calls == 2
    assert rm.tool_metrics.completed_executed_calls == 1
    assert rm.tool_metrics.cancelled_or_uncertain_executions == 2
    assert rm.tool_metrics.execution_success_rate == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# C. Recovery, Stagnation, Verification & Filesystem (Scenarios 19-33)
# ---------------------------------------------------------------------------


def test_scenario_19_recovery_episode_path_attribution() -> None:
    """S19: Succeeding on b.py keeps a.py episode unresolved until a.py actually succeeds."""
    c = TelemetryCollector(run_id="r_ep_path", execution_mode="single_model", configured_models={"single": "m"})
    c.start_recovery_episode(
        step=1,
        classification="syntax_error",
        action_type="corrective_turn",
        target_tool="write_file",
        target_path="a.py",
    )
    c.resolve_matching_tool_episodes(step=2, tool_name="write_file", path="b.py")
    mid = c.build_run_metrics(
        terminal_status="in_progress",
        steps_executed=2,
        authorized_step_budget=10,
        total_recovery_attempts=1,
        is_terminal=False,
    )
    assert mid.recovery_metrics.episodes_resolved == 0

    c.resolve_matching_tool_episodes(step=3, tool_name="edit_file", path="./a.py")
    end = c.build_run_metrics(
        terminal_status="completed", steps_executed=3, authorized_step_budget=10, total_recovery_attempts=1
    )
    assert end.recovery_metrics.episodes_resolved == 1


def test_scenario_20_interrupted_open_episode_marked_unknown() -> None:
    """S20: Open recovery episodes transition to 'unknown' when session stops early."""
    c = TelemetryCollector(run_id="r_unk", execution_mode="single_model", configured_models={"single": "m"})
    c.start_recovery_episode(step=1, classification="tool_execution_error", action_type="corrective_turn")
    c.mark_open_episodes_status("unknown")
    rm = c.build_run_metrics(
        terminal_status="interrupted", steps_executed=1, authorized_step_budget=10, total_recovery_attempts=1
    )
    assert rm.recovery_metrics.episodes_unknown == 1
    assert rm.recovery_metrics.episodes_resolved == 0


def test_scenario_21_inline_regeneration_and_provider_retry_counters() -> None:
    """S21: Inline regeneration and provider retry episodes resolve cleanly upon success."""
    c = TelemetryCollector(run_id="r_inl", execution_mode="single_model", configured_models={"single": "m"})
    ep1 = c.start_recovery_episode(step=1, classification="provider_failure", action_type="provider_retry")
    c.resolve_episode(ep1, step=1)
    ep2 = c.start_recovery_episode(step=2, classification="empty_response", action_type="inline_regeneration")
    c.resolve_episode(ep2, step=2)
    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=2
    )
    assert rm.recovery_metrics.provider_retries == 1
    assert rm.recovery_metrics.inline_response_regenerations == 1
    assert rm.recovery_metrics.episodes_resolved == 2


def test_scenario_22_corrective_turn_and_exhausted_budget() -> None:
    """S22: Corrective turns and exhausted budgets increment their typed recovery counters."""
    c = TelemetryCollector(run_id="r_corr", execution_mode="single_model", configured_models={"single": "m"})
    c.start_recovery_episode(step=1, classification="text_only", action_type="corrective_turn")
    c.start_recovery_episode(step=2, classification="tool_argument_error", action_type="corrective_turn")
    c.mark_budget_exhausted()
    rm = c.build_run_metrics(
        terminal_status="incomplete", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=2
    )
    assert rm.recovery_metrics.corrective_react_turns == 2
    assert rm.recovery_metrics.tool_argument_repair_attempts == 1
    assert rm.recovery_metrics.exhausted_recovery_budgets == 1


def test_scenario_23_stagnation_counters_all_seven_types() -> None:
    """S23: All 7 StagnationType categories, interventions, stalls, and progress events are counted."""
    c = TelemetryCollector(run_id="r_stag", execution_mode="single_model", configured_models={"single": "m"})
    for idx, st_type in enumerate(StagnationType, start=1):
        c.record_stagnation_detection(
            step=idx,
            stagnation_type=st_type.value,
            intervened=(idx == 1),
            stalled=(idx == len(StagnationType)),
        )
    c.record_progress_event()
    rm = c.build_run_metrics(
        terminal_status="stalled", steps_executed=7, authorized_step_budget=10, total_recovery_attempts=1
    )
    sm = rm.stagnation_metrics
    assert sm.duplicate_action_detections == 1
    assert sm.repeated_failure_detections == 1
    assert sm.noop_edits == 1
    assert sm.read_without_progress_detections == 1
    assert sm.circular_loop_detections == 1
    assert sm.unchanged_verification_failures == 1
    assert sm.repeated_finish_rejections == 1
    assert sm.intervention_attempts == 1
    assert sm.stalled_terminations == 1
    assert sm.measurable_progress_events == 1


def test_scenario_24_verification_plan_and_evidence_counts() -> None:
    """S24: Planned, required, executed, passed, failed, unavailable checks are counted cleanly."""
    c = TelemetryCollector(run_id="r_ver24", execution_mode="single_model", configured_models={"single": "m"})
    specs = [
        VerificationCheck(
            check_id="py_structure_ast",
            technology=ProjectTechnology.PYTHON,
            check_type=CheckType.STRUCTURE,
            description="AST",
            required=True,
            expected_evidence_type="static",
        ),
        VerificationCheck(
            check_id="py_pytest",
            technology=ProjectTechnology.PYTHON,
            check_type=CheckType.UNIT_TEST,
            description="pytest",
            required=True,
            expected_evidence_type="command",
        ),
        VerificationCheck(
            check_id="opt_linter",
            technology=ProjectTechnology.PYTHON,
            check_type=CheckType.STATIC_ANALYSIS,
            description="lint",
            required=False,
            expected_evidence_type="static",
        ),
    ]
    records = [
        VerificationEvidenceRecord(
            evidence_id="ev1",
            check_id="py_structure_ast",
            technology=ProjectTechnology.PYTHON,
            verification_scope="full_verification",
            status=CheckStatus.PASSED,
            freshness=EvidenceFreshness.FRESH,
            duration_seconds=0.15,
        ),
        VerificationEvidenceRecord(
            evidence_id="ev2",
            check_id="py_pytest",
            technology=ProjectTechnology.PYTHON,
            verification_scope="full_verification",
            status=CheckStatus.FAILED,
            freshness=EvidenceFreshness.FRESH,
            duration_seconds=0.8,
        ),
        VerificationEvidenceRecord(
            evidence_id="ev3",
            check_id="opt_linter",
            technology=ProjectTechnology.PYTHON,
            verification_scope="full_verification",
            status=CheckStatus.UNAVAILABLE,
            freshness=EvidenceFreshness.FRESH,
        ),
    ]
    rm = c.build_run_metrics(
        terminal_status="incomplete",
        steps_executed=3,
        authorized_step_budget=10,
        total_recovery_attempts=0,
        detected_technology="python",
        verification_mode="verify",
        verification_scope="partial_verification",
        overall_verification_status="failed",
        independently_verified=False,
        verification_plan_checks=specs,
        verification_records=records,
    )
    vm = rm.verification_metrics
    assert vm.planned_checks == 3
    assert vm.required_checks == 2
    assert vm.passed_checks == 1
    assert vm.failed_checks == 1
    assert vm.unavailable_checks == 1
    assert vm.verification_pass_rate == pytest.approx(0.5)


def test_scenario_25_stale_evidence_excluded_from_pass_rate() -> None:
    """S25: Stale verification records do not count as fresh passes and are excluded from pass_rate denominator."""
    c = TelemetryCollector(run_id="r_stale", execution_mode="single_model", configured_models={"single": "m"})
    specs = [
        VerificationCheck(
            check_id="py_pytest",
            technology=ProjectTechnology.PYTHON,
            check_type=CheckType.UNIT_TEST,
            description="pytest",
            required=True,
            expected_evidence_type="command",
        )
    ]
    records = [
        VerificationEvidenceRecord(
            evidence_id="ev1",
            check_id="py_pytest",
            technology=ProjectTechnology.PYTHON,
            verification_scope="stale",
            status=CheckStatus.PASSED,
            freshness=EvidenceFreshness.STALE,
            stale_reason="File changed",
        )
    ]
    rm = c.build_run_metrics(
        terminal_status="incomplete",
        steps_executed=2,
        authorized_step_budget=10,
        total_recovery_attempts=0,
        verification_plan_checks=specs,
        verification_records=records,
    )
    assert rm.verification_metrics.stale_checks == 1
    assert rm.verification_metrics.fresh_passed_checks == 0
    assert rm.verification_metrics.historical_passed_checks == 1
    assert rm.verification_metrics.verification_pass_rate is None


def test_scenario_26_reverification_attempt_counter() -> None:
    """S26: Re-running verification commands increments reverification_attempts cleanly."""
    c = TelemetryCollector(run_id="r_rev", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("v1", "run_command", 1)
    c.record_tool_started("v1", "run_command", 1)
    c.record_tool_outcome("v1", "run_command", 1, executed=True, is_error=False, duration_seconds=0.5, is_verification_cmd=True)
    c.record_tool_requested("v2", "run_command", 2)
    c.record_tool_started("v2", "run_command", 2)
    c.record_tool_outcome("v2", "run_command", 2, executed=True, is_error=False, duration_seconds=0.6, is_verification_cmd=True)
    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=0
    )
    assert rm.verification_metrics.reverification_attempts == 1


def test_scenario_27_overlapping_timing_categories_preserved() -> None:
    """S27: Overlapping tool and verification durations stay accurate with explicit explanatory note."""
    c = TelemetryCollector(run_id="r_ovl", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("v1", "run_command", 1)
    c.record_tool_started("v1", "run_command", 1)
    c.record_tool_outcome("v1", "run_command", 1, executed=True, is_error=False, duration_seconds=2.0, is_verification_cmd=True)
    c.record_verification_static_duration(0.15)
    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=1, authorized_step_budget=10, total_recovery_attempts=0
    )
    assert rm.timing_metrics.tool_execution_seconds == pytest.approx(2.0)
    assert rm.timing_metrics.verification_seconds == pytest.approx(2.15)
    assert "not mutually exclusive" in rm.timing_metrics.overlapping_categories_note


def test_scenario_28_filesystem_baseline_diff_and_mutations() -> None:
    """S28: Initial vs final fingerprint diffs compute created, modified, deleted, and mutation counts."""
    c = TelemetryCollector(
        run_id="r_fs",
        execution_mode="single_model",
        configured_models={"single": "m"},
        initial_file_fingerprints={"unchanged.py": "h1", "modified.py": "h2", "deleted.py": "h3"},
    )
    c.set_filesystem_baselines(
        final_fingerprints={"unchanged.py": "h1", "modified.py": "h2_new", "created.py": "h4"}
    )
    c.record_tool_requested("d1", "create_directory", 1)
    c.record_tool_started("d1", "create_directory", 1)
    c.record_tool_outcome("d1", "create_directory", 1, executed=True, is_error=False, path="pkg")
    c.record_tool_requested("e1", "edit_file", 1)
    c.record_tool_started("e1", "edit_file", 1)
    c.record_tool_outcome("e1", "edit_file", 1, executed=True, is_error=True, path="modified.py", output="identical (no-op)")
    c.record_tool_requested("w1", "write_file", 2)
    c.record_tool_started("w1", "write_file", 2)
    c.record_tool_outcome("w1", "write_file", 2, executed=True, is_error=True, error_category="syntax_error", path="created.py")
    c.record_tool_requested("w2", "write_file", 2)
    c.record_tool_started("w2", "write_file", 2)
    c.record_tool_outcome("w2", "write_file", 2, executed=True, is_error=False, path="created.py")

    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=8, total_recovery_attempts=0
    )
    fm = rm.filesystem_metrics
    assert fm.files_created == 1
    assert fm.files_modified == 1
    assert fm.files_deleted == 1
    assert fm.directories_created == 1
    assert fm.noop_writes == 1
    assert fm.syntax_rejected_mutations == 1
    assert fm.mutation_operations_count == 1
    assert set(fm.net_changed_paths) == {"created.py", "modified.py", "deleted.py"}


def test_scenario_29_budget_utilization_computation() -> None:
    """S29: Step budget utilization and model invocation budget reflect actual consumption."""
    c = TelemetryCollector(run_id="r_bgt", execution_mode="single_model", configured_models={"single": "m"})
    rm = c.build_run_metrics(
        terminal_status="completed",
        steps_executed=3,
        authorized_step_budget=12,
        total_recovery_attempts=1,
        max_model_invocations=20,
        max_total_recovery_attempts=8,
    )
    assert rm.budget_metrics.step_budget_utilization == pytest.approx(0.25)
    assert rm.budget_metrics.max_model_invocations == 20
    assert rm.budget_metrics.max_total_recovery_attempts == 8


def test_scenario_30_resume_excludes_pause_from_active_execution_time() -> None:
    """S30: Active execution time accumulates session durations only while wall time includes pause."""
    clk = _FakeClock(1000.0)
    c1 = TelemetryCollector(
        run_id="run_active_vs_wall",
        execution_mode="single_model",
        configured_models={"single": "qwen2.5:3b"},
        session_id="sess_1",
        started_at="2026-12-07T00:00:00+00:00",
        monotonic_clock=clk,
    )
    clk.advance(3.5)
    c1.record_interrupted_session()
    saved_state = c1.to_state()

    clk2 = _FakeClock(4603.5)
    c2 = TelemetryCollector.from_state(
        saved_state,
        session_id="sess_2",
        monotonic_clock=clk2,
        budget_extended=True,
    )
    clk2.advance(2.0)
    rm = c2.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=0
    )
    assert rm.execution_session_ids == ["sess_1", "sess_2"]
    assert rm.timing_metrics.active_execution_seconds == pytest.approx(5.5, rel=1e-4)
    assert rm.checkpoint_metrics.resumed_sessions == 1
    assert rm.checkpoint_metrics.explicit_budget_extensions == 1


def test_scenario_31_no_double_counting_on_checkpoint_resume() -> None:
    """S31: Re-recording existing invocation_id or tool_call_id on resume never double-counts."""
    c1 = TelemetryCollector(run_id="run_nodup", execution_mode="single_model", configured_models={"single": "m"})
    c1.record_model_invocation(invocation_id="i1", role="single", configured_model="m", prompt_tokens_reported=100, completion_tokens_reported=20)
    c1.record_tool_requested("tc1", "write_file", 1)
    c1.record_tool_started("tc1", "write_file", 1)
    c1.record_tool_outcome("tc1", "write_file", 1, executed=True, is_error=False, path="a.py")
    c2 = TelemetryCollector.from_state(c1.to_state(), session_id="sess_2")
    c2.record_model_invocation(invocation_id="i1", role="single", configured_model="m", prompt_tokens_reported=100, completion_tokens_reported=20)
    c2.record_tool_requested("tc1", "write_file", 1)
    c2.record_tool_outcome("tc1", "write_file", 1, executed=True, is_error=False, path="a.py")
    rm = c2.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=0
    )
    assert rm.budget_metrics.model_invocations_consumed == 1
    assert rm.token_metrics.reported_total_tokens == 120
    assert rm.filesystem_metrics.mutation_operations_count == 1
    assert rm.tool_metrics.executed_calls == 1


def test_scenario_32_approval_wait_time_tracked_separately() -> None:
    """S32: Human approval wait duration is accumulated separately in approval_waiting_seconds."""
    c = TelemetryCollector(run_id="r_wait", execution_mode="single_model", configured_models={"single": "m"})
    c.record_tool_requested("tc1", "write_file", 1)
    c.record_tool_approval(
        "tc1",
        "write_file",
        1,
        policy_decision="require_approval",
        approved=True,
        approval_wait_seconds=1.75,
    )
    c.record_tool_requested("tc2", "run_command", 2)
    c.record_tool_approval(
        "tc2",
        "run_command",
        2,
        policy_decision="require_approval",
        approved=False,
        approval_wait_seconds=0.5,
    )
    rm = c.build_run_metrics(
        terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=0
    )
    assert rm.timing_metrics.approval_waiting_seconds == pytest.approx(2.25)


def test_scenario_33_phase5_checkpoint_migration_without_metrics_state(tmp_path: Path) -> None:
    """S33: Phase 5 checkpoints missing metrics_state restore cleanly with explicit telemetry warning."""
    ws = tmp_path / "phase5_ws"
    ws.mkdir()
    ckpt = TaskCheckpoint(
        run_id="legacy_phase5_run",
        original_task="Write hello.py",
        workspace_root=str(ws),
        architecture="single_model",
        model_name="qwen2.5:3b",
        coder_model="qwen2.5:3b",
        current_step=1,
        context=ConversationContext(system_prompt="sys").to_dict(),
        provider_config=CheckpointProviderConfig(llm_provider="ollama", ollama_base_url="http://localhost:11434"),
        execution_config=CheckpointExecutionConfig(max_agent_steps=10),
        terminal_status="interrupted",
        is_resumable=True,
        metrics_state=None,
    )
    CheckpointManager(ws).save_checkpoint(ckpt)
    loaded = CheckpointManager(ws).load_checkpoint()
    assert loaded.metrics_state is None

    res_resp = GenerationResponse(
        content="Resumed and finished.",
        model="qwen2.5:3b",
        finish_reason=FinishReason.STOP,
        usage=TokenUsage(prompt_tokens_reported=80, completion_tokens_reported=15, total_tokens_reported=95),
    )
    agent, _prov, _ = _build_workspace_agent(
        tmp_path / "run_p5", [res_resp], require_finish=False, require_verification=False
    )
    agent.settings.workspace_root = ws
    res = agent.run(resume_checkpoint=loaded)
    assert res.status == AgentStatus.COMPLETED
    rm_p5 = RunMetrics.model_validate(res.metrics)
    assert rm_p5.telemetry_completeness.checkpoint_restored is True
    assert any("Phase 5" in w for w in rm_p5.telemetry_warnings)


# ---------------------------------------------------------------------------
# D. Comparison, Exporter & CLI (Scenarios 60-67)
# ---------------------------------------------------------------------------


def test_scenario_60_comparison_compatibility_warnings() -> None:
    """S60: compare_runs detects mismatched tasks, workspaces, modes, budgets, and token completeness."""
    ca = TelemetryCollector(run_id="run_a", execution_mode="single_model", configured_models={"single": "qwen2.5:3b"}, task_summary="Task A", workspace_root="D:/wsA")
    ca.record_model_invocation(invocation_id="a1", role="single", configured_model="qwen2.5:3b", prompt_tokens_reported=100, completion_tokens_reported=50, request_latency_seconds=1.0)
    ra = ca.build_run_metrics(terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=0, verification_mode="verify", verification_scope="full_verification")

    cb = TelemetryCollector(run_id="run_b", execution_mode="dual_model", configured_models={"planner": "qwen3:4b", "coder": "qwen2.5-coder:7b"}, task_summary="Task B", workspace_root="D:/wsB")
    cb.record_model_invocation(invocation_id="b1", role="coder", configured_model="qwen2.5-coder:7b", prompt_tokens_reported=None, completion_tokens_reported=None, request_latency_seconds=0.8)
    rb = cb.build_run_metrics(terminal_status="completed", steps_executed=3, authorized_step_budget=15, total_recovery_attempts=1, verification_mode="no_verify", verification_scope="unverified")

    report = compare_runs(ra, rb)
    joined_warnings = "\n".join(report.compatibility_warnings)
    assert "Tasks differ" in joined_warnings
    assert "Workspace roots differ" in joined_warnings
    assert "Verification modes differ" in joined_warnings
    assert "step budgets differ" in joined_warnings.lower()
    assert "completeness" in joined_warnings.lower()


def test_scenario_61_comparison_non_comparable_tokens_and_disclaimer() -> None:
    """S61: Missing/mismatched token completeness marks token deltas non-comparable and emits disclaimer."""
    ca = TelemetryCollector(run_id="ra", execution_mode="single_model", configured_models={"single": "m"})
    ca.record_model_invocation(invocation_id="a1", role="single", configured_model="m", prompt_tokens_reported=100, completion_tokens_reported=50)
    ra = ca.build_run_metrics(terminal_status="completed", steps_executed=1, authorized_step_budget=10, total_recovery_attempts=0)
    cb = TelemetryCollector(run_id="rb", execution_mode="single_model", configured_models={"single": "m"})
    cb.record_model_invocation(invocation_id="b1", role="single", configured_model="m", prompt_tokens_reported=None, completion_tokens_reported=None)
    rb = cb.build_run_metrics(terminal_status="completed", steps_executed=1, authorized_step_budget=10, total_recovery_attempts=0)

    report = compare_runs(ra, rb)
    tok_row = next(d for d in report.metrics_deltas if d.metric_name == "reported_total_tokens")
    assert tok_row.comparable is False
    assert "statistical evidence" in report.interpretation_disclaimer
    formatted = format_comparison_report(report)
    assert "non-comparable" in formatted


def test_scenario_62_save_run_metrics_overwrite_protection(tmp_path: Path) -> None:
    """S62: save_run_metrics blocks accidental overwrite unless overwrite=True is passed."""
    c1 = TelemetryCollector(run_id="run_1", execution_mode="single_model", configured_models={"single": "m"})
    c2 = TelemetryCollector(run_id="run_2", execution_mode="single_model", configured_models={"single": "m"})
    m1 = c1.build_run_metrics(terminal_status="completed", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0)
    m2 = c2.build_run_metrics(terminal_status="completed", steps_executed=2, authorized_step_budget=5, total_recovery_attempts=0)

    out_file = tmp_path / "metrics.json"
    save_run_metrics(m1, out_file, overwrite=False)
    with pytest.raises(TelemetryError, match="already exists"):
        save_run_metrics(m2, out_file, overwrite=False)
    save_run_metrics(m2, out_file, overwrite=True)
    assert load_run_metrics(str(out_file)).run_id == "run_2"


def test_scenario_63_save_run_metrics_rejects_directories_and_bad_paths(tmp_path: Path) -> None:
    """S63: Exporter rejects directory targets, empty paths, and null bytes."""
    c1 = TelemetryCollector(run_id="run_1", execution_mode="single_model", configured_models={"single": "m"})
    m1 = c1.build_run_metrics(terminal_status="completed", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0)
    (tmp_path / "dir_target").mkdir()
    with pytest.raises(TelemetryError, match="existing directory"):
        save_run_metrics(m1, tmp_path / "dir_target", overwrite=True)
    with pytest.raises(TelemetryError):
        save_run_metrics(m1, Path("bad\x00path.json"))


def test_scenario_64_load_and_list_schema_version_and_ordering(tmp_path: Path) -> None:
    """S64: Unsupported schema_version fails cleanly; valid metrics list newest-first."""
    c1 = TelemetryCollector(run_id="run_1", execution_mode="single_model", configured_models={"single": "m"}, started_at="2026-12-07T01:00:00+00:00")
    c2 = TelemetryCollector(run_id="run_2", execution_mode="single_model", configured_models={"single": "m"}, started_at="2026-12-07T02:00:00+00:00")
    m1 = c1.build_run_metrics(terminal_status="completed", steps_executed=1, authorized_step_budget=5, total_recovery_attempts=0)
    m2 = c2.build_run_metrics(terminal_status="completed", steps_executed=2, authorized_step_budget=5, total_recovery_attempts=0)

    mdir = tmp_path / "mdir"
    mdir.mkdir()
    bad_file = mdir / "bad_ver.json"
    bad_payload = m1.model_dump(mode="json")
    bad_payload["schema_version"] = 999
    bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(TelemetryError, match="Unsupported RunMetrics schema_version"):
        load_run_metrics(str(bad_file))

    save_run_metrics(m1, mdir / "run_1.json", overwrite=True)
    save_run_metrics(m2, mdir / "run_2.json", overwrite=True)
    listed = list_stored_metrics(search_dirs=[mdir])
    assert [m.run_id for m in listed] == ["run_2", "run_1"]
    table_txt = format_metrics_list_table(listed)
    assert "run_2" in table_txt and "run_1" in table_txt


def test_scenario_65_cli_metrics_list_show_compare(tmp_path: Path) -> None:
    """S65: CLI metrics list, show (--json), and compare (-o / overwrite guard) work end-to-end."""
    mdir = tmp_path / "metrics_store"
    mdir.mkdir()
    ca = TelemetryCollector(run_id="cli_run_a", execution_mode="single_model", configured_models={"single": "qwen2.5:3b"}, started_at="2026-12-07T01:00:00+00:00")
    cb = TelemetryCollector(run_id="cli_run_b", execution_mode="dual_model", configured_models={"planner": "qwen3:4b", "coder": "qwen2.5-coder:7b"}, started_at="2026-12-07T02:00:00+00:00")
    save_run_metrics(ca.build_run_metrics(terminal_status="completed", steps_executed=2, authorized_step_budget=10, total_recovery_attempts=0), mdir / "cli_run_a.json")
    save_run_metrics(cb.build_run_metrics(terminal_status="completed", steps_executed=3, authorized_step_budget=10, total_recovery_attempts=0), mdir / "cli_run_b.json")

    runner = CliRunner()
    res_list = runner.invoke(main, ["metrics", "list", "--metrics-dir", str(mdir)])
    assert res_list.exit_code == 0, res_list.output
    assert "cli_run_a" in res_list.output and "cli_run_b" in res_list.output

    res_show = runner.invoke(main, ["metrics", "show", "cli_run_a", "--metrics-dir", str(mdir), "--json"])
    assert res_show.exit_code == 0, res_show.output
    assert json.loads(res_show.output)["schema_version"] == METRICS_SCHEMA_VERSION

    cmp_out = tmp_path / "cmp.json"
    res_cmp = runner.invoke(main, ["metrics", "compare", "cli_run_a", "cli_run_b", "--metrics-dir", str(mdir), "--output", str(cmp_out)])
    assert res_cmp.exit_code == 0, res_cmp.output
    assert cmp_out.exists()
    res_cmp_deny = runner.invoke(main, ["metrics", "compare", "cli_run_a", "cli_run_b", "--metrics-dir", str(mdir), "--output", str(cmp_out)])
    assert res_cmp_deny.exit_code != 0


def test_scenario_66_no_metrics_preserves_verification_and_security(tmp_path: Path) -> None:
    """S66: Disabling metrics returns metrics=None while verification and security remain strictly enforced."""
    unverified_fin = GenerationResponse(
        content="",
        model="qwen2.5:3b",
        finish_reason=FinishReason.TOOL_CALLS,
        tool_calls=[ToolCall(id="fin1", function=FunctionCall(name="finish_task", arguments={"summary": "Claim"}))],
    )
    agent, _prov, _ = _build_workspace_agent(
        tmp_path / "no_met",
        [unverified_fin],
        require_finish=True,
        require_verification=True,
        enable_metrics=False,
        max_steps=1,
    )
    (agent.settings.workspace_root / "app.py").write_text("print('ok')\n", encoding="utf-8")
    res_no_met = agent.run("Write app.py")
    assert res_no_met.metrics is None
    assert res_no_met.verified is False


def test_scenario_67_config_metrics_and_trace_sections(tmp_path: Path) -> None:
    """S67: [metrics] and [trace] TOML sections load cleanly and reject invalid trace_level."""
    cfg_file = tmp_path / "yok_ai.toml"
    cfg_file.write_text(
        "[metrics]\nenable_metrics = true\nmetrics_dir = 'custom_metrics'\n\n"
        "[trace]\ntrace_level = 'debug-redacted'\nmax_trace_bytes = 262144\nredact_telemetry = true\n",
        encoding="utf-8",
    )
    loaded_cfg = load_settings(config_file=cfg_file)
    assert loaded_cfg.enable_metrics is True
    assert loaded_cfg.metrics_dir == Path("custom_metrics")
    assert loaded_cfg.trace_level == TraceVerbosity.DEBUG_REDACTED.value
    assert loaded_cfg.max_trace_bytes == 262144

    with pytest.raises(Exception):
        load_settings(trace_level="invalid_verbosity")
