"""Historical run inspection and comparison reporting without fabricated equivalences."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.metrics.types import RunMetrics


class MetricComparisonDelta(BaseModel):
    """Comparison row for one numerical metric across two historical runs."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str
    run_a_value: Optional[float] = None
    run_b_value: Optional[float] = None
    absolute_delta: Optional[float] = None
    percent_delta: Optional[float] = None
    comparable: bool = True
    note: Optional[str] = None


class RunComparisonReport(BaseModel):
    """Structured comparison between two RunMetrics snapshots with compatibility warnings."""

    model_config = ConfigDict(extra="forbid")

    run_a_id: str
    run_b_id: str
    run_a_mode: str
    run_b_mode: str
    run_a_models: str
    run_b_models: str
    run_a_status: str
    run_b_status: str
    run_a_verification_scope: Optional[str] = None
    run_b_verification_scope: Optional[str] = None
    run_a_overall_verification: Optional[str] = None
    run_b_overall_verification: Optional[str] = None
    compatibility_warnings: List[str] = Field(default_factory=list)
    metrics_deltas: List[MetricComparisonDelta] = Field(default_factory=list)
    interpretation_disclaimer: str = Field(
        default=(
            "Single-run telemetry comparison reflects observed execution only and does not constitute "
            "statistical evidence of general model or architecture superiority or coding accuracy."
        )
    )


def _compute_delta_row(
    name: str,
    val_a: Optional[float],
    val_b: Optional[float],
    *,
    comparable: bool = True,
    note: Optional[str] = None,
) -> MetricComparisonDelta:
    if not comparable or val_a is None or val_b is None:
        return MetricComparisonDelta(
            metric_name=name,
            run_a_value=val_a,
            run_b_value=val_b,
            absolute_delta=None,
            percent_delta=None,
            comparable=False if not comparable else False,
            note=note or ("Incompatible or missing measurement." if (val_a is None or val_b is None) else note),
        )
    abs_d = round(float(val_b) - float(val_a), 6)
    pct_d: Optional[float] = None
    if float(val_a) != 0.0:
        pct_d = round((abs_d / float(val_a)) * 100.0, 2)
    return MetricComparisonDelta(
        metric_name=name,
        run_a_value=float(val_a),
        run_b_value=float(val_b),
        absolute_delta=abs_d,
        percent_delta=pct_d,
        comparable=True,
        note=note,
    )


def compare_runs(run_a: RunMetrics, run_b: RunMetrics) -> RunComparisonReport:
    """Compare two recorded RunMetrics objects cleanly while checking compatibility."""
    warnings: List[str] = []

    if (run_a.task_summary or "") != (run_b.task_summary or ""):
        warnings.append("Tasks differ between Run A and Run B; resource usage is not directly normalized.")
    if (run_a.workspace_root or "") != (run_b.workspace_root or ""):
        warnings.append("Workspace roots differ between runs; starting files may differ.")
    if run_a.verification_metrics.verification_mode != run_b.verification_metrics.verification_mode:
        warnings.append(
            f"Verification modes differ ('{run_a.verification_metrics.verification_mode}' vs "
            f"'{run_b.verification_metrics.verification_mode}')."
        )
    if run_a.budget_metrics.authorized_step_budget != run_b.budget_metrics.authorized_step_budget:
        warnings.append(
            f"Authorized step budgets differ ({run_a.budget_metrics.authorized_step_budget} vs "
            f"{run_b.budget_metrics.authorized_step_budget})."
        )
    if (
        run_a.token_metrics.completeness_label != run_b.token_metrics.completeness_label
        or run_a.token_metrics.completeness_label != "complete"
    ):
        warnings.append(
            f"Token metadata completeness differs or is incomplete ('{run_a.token_metrics.completeness_label}' "
            f"vs '{run_b.token_metrics.completeness_label}')."
        )

    tokens_comp = (
        run_a.token_metrics.completeness_label != "unavailable"
        and run_b.token_metrics.completeness_label != "unavailable"
        and run_a.token_metrics.completeness_label == run_b.token_metrics.completeness_label
    )
    tok_note = (
        None
        if tokens_comp
        else "Token comparison marked non-comparable due to unavailable or mismatched metadata completeness."
    )

    deltas: List[MetricComparisonDelta] = [
        _compute_delta_row(
            "active_execution_seconds",
            run_a.timing_metrics.active_execution_seconds,
            run_b.timing_metrics.active_execution_seconds,
        ),
        _compute_delta_row(
            "reported_total_tokens",
            (
                float(run_a.token_metrics.reported_total_tokens)
                if run_a.token_metrics.reported_total_tokens is not None
                else None
            ),
            (
                float(run_b.token_metrics.reported_total_tokens)
                if run_b.token_metrics.reported_total_tokens is not None
                else None
            ),
            comparable=tokens_comp,
            note=tok_note,
        ),
        _compute_delta_row(
            "reported_prompt_tokens",
            (
                float(run_a.token_metrics.reported_prompt_tokens)
                if run_a.token_metrics.reported_prompt_tokens is not None
                else None
            ),
            (
                float(run_b.token_metrics.reported_prompt_tokens)
                if run_b.token_metrics.reported_prompt_tokens is not None
                else None
            ),
            comparable=tokens_comp,
            note=tok_note,
        ),
        _compute_delta_row(
            "reported_completion_tokens",
            (
                float(run_a.token_metrics.reported_completion_tokens)
                if run_a.token_metrics.reported_completion_tokens is not None
                else None
            ),
            (
                float(run_b.token_metrics.reported_completion_tokens)
                if run_b.token_metrics.reported_completion_tokens is not None
                else None
            ),
            comparable=tokens_comp,
            note=tok_note,
        ),
        _compute_delta_row(
            "tool_execution_success_rate",
            run_a.tool_metrics.execution_success_rate,
            run_b.tool_metrics.execution_success_rate,
        ),
        _compute_delta_row(
            "tool_request_fulfillment_rate",
            run_a.tool_metrics.request_fulfillment_rate,
            run_b.tool_metrics.request_fulfillment_rate,
        ),
        _compute_delta_row(
            "recovery_attempts",
            float(run_a.recovery_metrics.total_recovery_attempts),
            float(run_b.recovery_metrics.total_recovery_attempts),
        ),
        _compute_delta_row(
            "step_budget_utilization",
            run_a.budget_metrics.step_budget_utilization,
            run_b.budget_metrics.step_budget_utilization,
        ),
        _compute_delta_row(
            "verification_pass_rate",
            run_a.verification_metrics.verification_pass_rate,
            run_b.verification_metrics.verification_pass_rate,
        ),
    ]

    models_a = ", ".join(f"{k}={v}" for k, v in run_a.configured_models.items() if v) or "N/A"
    models_b = ", ".join(f"{k}={v}" for k, v in run_b.configured_models.items() if v) or "N/A"

    return RunComparisonReport(
        run_a_id=run_a.run_id,
        run_b_id=run_b.run_id,
        run_a_mode=run_a.execution_mode,
        run_b_mode=run_b.execution_mode,
        run_a_models=models_a,
        run_b_models=models_b,
        run_a_status=run_a.terminal_status,
        run_b_status=run_b.terminal_status,
        run_a_verification_scope=run_a.verification_metrics.verification_scope,
        run_b_verification_scope=run_b.verification_metrics.verification_scope,
        run_a_overall_verification=run_a.verification_metrics.overall_verification_status,
        run_b_overall_verification=run_b.verification_metrics.overall_verification_status,
        compatibility_warnings=warnings,
        metrics_deltas=deltas,
    )


def format_comparison_report(report: RunComparisonReport) -> str:
    """Render a RunComparisonReport cleanly for CLI display."""
    lines: List[str] = [
        "============================================================",
        "Historical Run Comparison",
        "============================================================",
        f"Run A:              {report.run_a_id} ({report.run_a_mode}) [{report.run_a_models}]",
        f"  Status / Verif:   {report.run_a_status} | {report.run_a_overall_verification or 'N/A'} ({report.run_a_verification_scope or 'N/A'})",
        f"Run B:              {report.run_b_id} ({report.run_b_mode}) [{report.run_b_models}]",
        f"  Status / Verif:   {report.run_b_status} | {report.run_b_overall_verification or 'N/A'} ({report.run_b_verification_scope or 'N/A'})",
        "------------------------------------------------------------",
        f"{'METRIC':30s}  {'RUN A':12s}  {'RUN B':12s}  {'DELTA':12s}  {'DELTA %':10s}",
    ]
    for row in report.metrics_deltas:
        a_s = "N/A" if row.run_a_value is None else f"{row.run_a_value:.4g}"
        b_s = "N/A" if row.run_b_value is None else f"{row.run_b_value:.4g}"
        if not row.comparable or row.absolute_delta is None:
            d_s = "N/A"
            p_s = "N/A"
        else:
            d_s = f"{row.absolute_delta:+.4g}"
            p_s = "N/A" if row.percent_delta is None else f"{row.percent_delta:+.1f}%"
        lines.append(f"{row.metric_name:30s}  {a_s:12s}  {b_s:12s}  {d_s:12s}  {p_s:10s}")
        if not row.comparable and row.note:
            lines.append(f"  [note] {row.note}")

    if report.compatibility_warnings:
        lines.append("\nCompatibility Warnings:")
        for w in report.compatibility_warnings:
            lines.append(f"  - {w}")

    lines.append(f"\nNote: {report.interpretation_disclaimer}")
    lines.append("============================================================")
    return "\n".join(lines)
