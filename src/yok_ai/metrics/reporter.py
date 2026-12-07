"""Human-readable CLI formatting for RunMetrics summaries and historical inspection."""

from __future__ import annotations

from typing import List, Optional

from yok_ai.metrics.types import RunMetrics


def _fmt_num(value: Optional[int]) -> str:
    return "N/A" if value is None else str(value)


def _fmt_secs(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.3f}s"


def _fmt_rate(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _fmt_tps(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value:.2f} tok/s"


def format_cli_metrics_summary(
    metrics: RunMetrics,
    *,
    detailed: bool = False,
    metrics_export_path: Optional[str] = None,
    trace_path: Optional[str] = None,
) -> str:
    """Format RunMetrics cleanly for CLI output using N/A whenever measurements are absent."""
    lines: List[str] = []
    bm = metrics.budget_metrics
    tm = metrics.tool_metrics
    tok = metrics.token_metrics
    rm = metrics.recovery_metrics
    sm = metrics.stagnation_metrics
    vm = metrics.verification_metrics
    fm = metrics.filesystem_metrics
    cm = metrics.checkpoint_metrics
    tim = metrics.timing_metrics
    comp = metrics.telemetry_completeness

    models_desc = ", ".join(
        f"{k}={v}" for k, v in metrics.configured_models.items() if v
    ) or "N/A"

    lines.append("Telemetry & Metrics Summary")
    lines.append(f"  Run ID:                  {metrics.run_id}")
    lines.append(f"  Session IDs:             {len(metrics.execution_session_ids)} ({metrics.execution_session_ids[-1] if metrics.execution_session_ids else 'N/A'})")
    lines.append(f"  Execution Mode:          {metrics.execution_mode}")
    lines.append(f"  Configured Models:       {models_desc}")
    lines.append(f"  Terminal Status:         {metrics.terminal_status}")
    lines.append(f"  Completion Outcome:      {metrics.completion_outcome or 'N/A'}")
    lines.append(f"  Verification Scope:      {vm.verification_scope or 'N/A'}")
    lines.append(f"  Independently Verified:  {'Yes' if vm.independently_verified else 'No'}")
    lines.append(f"  Active Execution Time:   {_fmt_secs(tim.active_execution_seconds)}")
    lines.append(f"  Logical Wall Time:       {_fmt_secs(tim.logical_run_wall_seconds)}")
    lines.append(
        f"  Steps / Budget:          {bm.steps_consumed}/{bm.authorized_step_budget} "
        f"(util: {_fmt_rate(bm.step_budget_utilization)})"
    )
    lines.append(f"  Model Invocations:       {bm.model_invocations_consumed}")

    for role_name, rm_stats in metrics.model_metrics.items():
        if rm_stats.attempted_invocations == 0 and role_name not in ("single", "planner", "coder"):
            continue
        lines.append(
            f"    [{role_name}] calls={rm_stats.attempted_invocations} "
            f"(ok={rm_stats.successful_invocations}, fail={rm_stats.failed_invocations}, regen={rm_stats.recovery_regenerations}), "
            f"tokens=prompt:{_fmt_num(rm_stats.prompt_tokens)}/comp:{_fmt_num(rm_stats.completion_tokens)}/total:{_fmt_num(rm_stats.total_tokens)} "
            f"[{rm_stats.token_metadata_status}], "
            f"mean_lat={_fmt_secs(rm_stats.latency_stats.mean_seconds)}, "
            f"p95_lat={_fmt_secs(rm_stats.latency_stats.p95_seconds)} (n={rm_stats.latency_stats.sample_count}), "
            f"throughput={_fmt_tps(rm_stats.generation_tokens_per_second)}"
        )

    lines.append(
        f"  Token Totals ({tok.completeness_label}):  "
        f"prompt={_fmt_num(tok.reported_prompt_tokens)}, "
        f"completion={_fmt_num(tok.reported_completion_tokens)}, "
        f"total={_fmt_num(tok.reported_total_tokens)}"
    )
    lines.append(
        f"  Tool Lifecycle:          requested={tm.requested_calls}, executed={tm.executed_calls}, "
        f"ok={tm.successful_executions}, fail={tm.failed_executions}, "
        f"denied={tm.user_denied_calls + tm.policy_denied_calls} "
        f"(policy={tm.policy_denied_calls}, user={tm.user_denied_calls}), "
        f"arg_rejected={tm.argument_validation_rejections}"
    )
    lines.append(
        f"  Tool Rates:              exec_success={_fmt_rate(tm.execution_success_rate)}, "
        f"fulfillment={_fmt_rate(tm.request_fulfillment_rate)}, "
        f"policy_denial={_fmt_rate(tm.policy_denial_rate)}"
    )
    lines.append(
        f"  Recovery & Stagnation:   attempts={rm.total_recovery_attempts}, "
        f"interventions={sm.intervention_attempts}, "
        f"episodes={rm.episodes_started} (resolved={rm.episodes_resolved}, unresolved={rm.episodes_unresolved}, unknown={rm.episodes_unknown})"
    )
    lines.append(
        f"  Workspace Changes:       created={fm.files_created}, modified={fm.files_modified}, "
        f"deleted={fm.files_deleted}, dirs={fm.directories_created}"
    )
    lines.append(
        f"  Verification Checks:     planned={vm.planned_checks}, required={vm.required_checks}, "
        f"executed={vm.executed_checks}, fresh_pass={vm.fresh_passed_checks}, failed={vm.failed_checks}, "
        f"stale={vm.stale_checks}, unavail={vm.unavailable_checks}, skipped={vm.skipped_checks}, "
        f"not_run={vm.not_run_checks}, pass_rate={_fmt_rate(vm.verification_pass_rate)}"
    )
    lines.append(
        f"  Checkpoint Stats:        saves={cm.successful_saves}/{cm.save_attempts} (fail={cm.failed_saves}), "
        f"resumes={cm.successful_restorations}/{cm.resume_attempts}, extensions={cm.explicit_budget_extensions}"
    )
    if metrics_export_path:
        lines.append(f"  Metrics Export Path:     {metrics_export_path}")
    if trace_path:
        lines.append(f"  Trace Path:              {trace_path}")

    if comp.warnings or metrics.telemetry_warnings:
        all_w = list(dict.fromkeys(list(comp.warnings) + list(metrics.telemetry_warnings)))
        lines.append(f"  Completeness Warnings:   {len(all_w)}")
        for w in all_w[:5]:
            lines.append(f"    - {w}")

    if detailed:
        lines.append("  Detailed Timing Breakdown (overlapping categories not summed to 100%):")
        lines.append(f"    Planner Model Time:    {_fmt_secs(tim.planner_invocation_seconds)}")
        lines.append(f"    Coder Model Time:      {_fmt_secs(tim.coder_invocation_seconds)}")
        lines.append(f"    Single Model Time:     {_fmt_secs(tim.single_invocation_seconds)}")
        lines.append(f"    Tool Execution Time:   {_fmt_secs(tim.tool_execution_seconds)}")
        lines.append(f"    Verification Time:     {_fmt_secs(tim.verification_seconds)} (includes verification commands)")
        lines.append(f"    Checkpoint Save Time:  {_fmt_secs(tim.checkpoint_persistence_seconds)}")
        lines.append(f"    Approval Wait Time:    {_fmt_secs(tim.approval_waiting_seconds)}")
        lines.append(f"    Controller Overhead:   {_fmt_secs(tim.controller_overhead_seconds)}")

        used_tools = [t for t in tm.by_tool.values() if t.requested_calls > 0 or t.executed_calls > 0]
        if used_tools:
            lines.append("  Per-Tool Breakdown:")
            for pt in used_tools:
                lines.append(
                    f"    - {pt.tool_name:18s} req={pt.requested_calls} exec={pt.executed_calls} "
                    f"ok={pt.successful_executions} fail={pt.failed_executions} denied={pt.denial_count} "
                    f"mean_dur={_fmt_secs(pt.mean_duration_seconds)} max_dur={_fmt_secs(pt.max_duration_seconds)}"
                )

    return "\n".join(lines)


def format_metrics_list_table(runs: List[RunMetrics]) -> str:
    """Format stored RunMetrics entries concisely for `yok metrics list`."""
    if not runs:
        return "No recorded metrics runs found."
    header = (
        f"{'RUN_ID':28s}  {'MODE':12s}  {'STATUS':18s}  {'VERIFIED':18s}  "
        f"{'TOKENS':10s}  {'ACTIVE_S':9s}  {'STEPS':7s}"
    )
    lines = [header, "-" * len(header)]
    for m in runs:
        tok_s = _fmt_num(m.token_metrics.reported_total_tokens)
        if m.token_metrics.completeness_label == "partial" and tok_s != "N/A":
            tok_s = f"{tok_s}*"
        ver_s = m.verification_metrics.overall_verification_status or "N/A"
        step_s = f"{m.budget_metrics.steps_consumed}/{m.budget_metrics.authorized_step_budget}"
        lines.append(
            f"{m.run_id[:28]:28s}  {m.execution_mode[:12]:12s}  {m.terminal_status[:18]:18s}  "
            f"{ver_s[:18]:18s}  {tok_s:10s}  {_fmt_secs(m.timing_metrics.active_execution_seconds):9s}  {step_s:7s}"
        )
    if any(m.token_metrics.completeness_label == "partial" for m in runs):
        lines.append("* indicates partial token metadata across invocations.")
    return "\n".join(lines)
