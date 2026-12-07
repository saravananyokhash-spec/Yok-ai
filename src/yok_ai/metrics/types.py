"""Versioned schemas for YOK AI Phase 6 runtime metrics, tracing verbosity, and telemetry."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

METRICS_SCHEMA_VERSION = 1
TRACE_SCHEMA_VERSION = 2


class TraceVerbosity(str, Enum):
    """Configurable verbosity levels governing trace content persisted on disk."""

    OFF = "off"
    METADATA = "metadata"
    DEBUG_REDACTED = "debug_redacted"


class LatencyStatistics(BaseModel):
    """Client-observed latency distribution computed over observed invocations."""

    model_config = ConfigDict(extra="forbid")

    sample_count: int = Field(default=0, ge=0)
    min_seconds: Optional[float] = Field(default=None, ge=0.0)
    max_seconds: Optional[float] = Field(default=None, ge=0.0)
    mean_seconds: Optional[float] = Field(default=None, ge=0.0)
    median_seconds: Optional[float] = Field(default=None, ge=0.0)
    p95_seconds: Optional[float] = Field(default=None, ge=0.0)
    total_seconds: float = Field(default=0.0, ge=0.0)
    percentile_method: str = Field(
        default="linear_interpolation_inclusive",
        description="Deterministic R-7 percentile formula using sorted samples and index 0.95*(n-1).",
    )


class ModelInvocationRecord(BaseModel):
    """Normalized record of a single model generation attempt with reported provider metrics."""

    model_config = ConfigDict(extra="forbid")

    invocation_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    role: str = Field(..., min_length=1)
    configured_model: str = Field(..., min_length=1)
    reported_model: Optional[str] = None
    step: int = Field(default=0, ge=0)
    is_recovery_regeneration: bool = False
    is_planning: bool = False
    succeeded: bool = True
    empty_response: bool = False
    truncated_response: bool = False
    malformed_tool_call: bool = False
    finish_reason: Optional[str] = None
    tool_call_source: Optional[str] = None
    prompt_tokens_reported: Optional[int] = Field(default=None, ge=0)
    completion_tokens_reported: Optional[int] = Field(default=None, ge=0)
    request_latency_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_total_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_load_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_prompt_eval_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_eval_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    error_message: Optional[str] = None


class ModelRoleMetrics(BaseModel):
    """Aggregated model performance, invocation, token, and timing stats for one role."""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(..., description="'single', 'planner', or 'coder'")
    configured_model: str
    reported_models: List[str] = Field(default_factory=list)
    attempted_invocations: int = Field(default=0, ge=0)
    successful_invocations: int = Field(default=0, ge=0)
    failed_invocations: int = Field(default=0, ge=0)
    empty_responses: int = Field(default=0, ge=0)
    truncated_responses: int = Field(default=0, ge=0)
    malformed_tool_call_responses: int = Field(default=0, ge=0)
    recovery_regenerations: int = Field(default=0, ge=0)
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    completion_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    invocations_with_complete_tokens: int = Field(default=0, ge=0)
    invocations_with_partial_tokens: int = Field(default=0, ge=0)
    invocations_without_tokens: int = Field(default=0, ge=0)
    token_metadata_status: str = Field(default="unavailable")
    latency_stats: LatencyStatistics = Field(default_factory=LatencyStatistics)
    provider_total_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_load_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_prompt_eval_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    provider_eval_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    generation_tokens_per_second: Optional[float] = Field(default=None, ge=0.0)
    throughput_measured_invocations: int = Field(default=0, ge=0)


class TokenAccountingMetrics(BaseModel):
    """Run-wide, per-role, per-model, and per-session measured token accounting."""

    model_config = ConfigDict(extra="forbid")

    reported_prompt_tokens: Optional[int] = Field(default=None, ge=0)
    reported_completion_tokens: Optional[int] = Field(default=None, ge=0)
    reported_total_tokens: Optional[int] = Field(default=None, ge=0)
    invocations_total: int = Field(default=0, ge=0)
    invocations_complete_metadata: int = Field(default=0, ge=0)
    invocations_partial_metadata: int = Field(default=0, ge=0)
    invocations_without_metadata: int = Field(default=0, ge=0)
    completeness_label: str = Field(
        default="unavailable",
        description="'complete', 'partial', or 'unavailable'",
    )
    by_role: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    by_model: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    by_session: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    configured_limits: Dict[str, Optional[int]] = Field(default_factory=dict)


class PerToolMetrics(BaseModel):
    """Detailed lifecycle metrics for a single registered tool name."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    requested_calls: int = Field(default=0, ge=0)
    argument_validation_rejections: int = Field(default=0, ge=0)
    approval_required_calls: int = Field(default=0, ge=0)
    approved_calls: int = Field(default=0, ge=0)
    user_denied_calls: int = Field(default=0, ge=0)
    policy_denied_calls: int = Field(default=0, ge=0)
    executed_calls: int = Field(default=0, ge=0)
    successful_executions: int = Field(default=0, ge=0)
    failed_executions: int = Field(default=0, ge=0)
    timed_out_executions: int = Field(default=0, ge=0)
    launch_failures: int = Field(default=0, ge=0)
    cancelled_or_uncertain_executions: int = Field(default=0, ge=0)
    denial_count: int = Field(default=0, ge=0)
    error_category_distribution: Dict[str, int] = Field(default_factory=dict)
    mean_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    max_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)
    duration_sample_count: int = Field(default=0, ge=0)
    truncated_output_count: int = Field(default=0, ge=0)


class ToolExecutionMetrics(BaseModel):
    """Aggregate and per-tool execution counts plus strictly defined rate metrics."""

    model_config = ConfigDict(extra="forbid")

    requested_calls: int = Field(default=0, ge=0)
    argument_validation_rejections: int = Field(default=0, ge=0)
    approval_required_calls: int = Field(default=0, ge=0)
    approved_calls: int = Field(default=0, ge=0)
    user_denied_calls: int = Field(default=0, ge=0)
    policy_denied_calls: int = Field(default=0, ge=0)
    policy_evaluated_calls: int = Field(default=0, ge=0)
    executed_calls: int = Field(default=0, ge=0)
    completed_executed_calls: int = Field(default=0, ge=0)
    successful_executions: int = Field(default=0, ge=0)
    failed_executions: int = Field(default=0, ge=0)
    timed_out_executions: int = Field(default=0, ge=0)
    launch_failures: int = Field(default=0, ge=0)
    cancelled_or_uncertain_executions: int = Field(default=0, ge=0)
    truncated_output_count: int = Field(default=0, ge=0)
    total_duration_seconds: float = Field(default=0.0, ge=0.0)
    mean_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    max_duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    error_category_distribution: Dict[str, int] = Field(default_factory=dict)
    execution_success_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    request_fulfillment_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    policy_denial_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rate_denominators: Dict[str, str] = Field(
        default_factory=lambda: {
            "execution_success_rate": "successful_executions / completed_executed_calls",
            "request_fulfillment_rate": "successful_executions / requested_calls",
            "policy_denial_rate": "policy_denied_calls / policy_evaluated_calls",
        }
    )
    by_tool: Dict[str, PerToolMetrics] = Field(default_factory=dict)


class RecoveryEpisode(BaseModel):
    """Attribution record linking an anomaly/failure episode to its observed resolution outcome."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str = Field(..., min_length=1)
    step_started: int = Field(..., ge=0)
    step_ended: Optional[int] = Field(default=None, ge=0)
    classification: str = Field(..., min_length=1)
    action_type: str = Field(..., min_length=1)
    status: str = Field(
        default="unresolved",
        description="'resolved', 'unresolved', or 'unknown'",
    )
    target_tool: Optional[str] = None
    target_path: Optional[str] = None
    note: str = ""


class RecoveryMetrics(BaseModel):
    """Recovery attempts, type breakdown, and episode resolution attribution."""

    model_config = ConfigDict(extra="forbid")

    total_recovery_attempts: int = Field(default=0, ge=0)
    classification_distribution: Dict[str, int] = Field(default_factory=dict)
    inline_response_regenerations: int = Field(default=0, ge=0)
    corrective_react_turns: int = Field(default=0, ge=0)
    provider_retries: int = Field(default=0, ge=0)
    tool_argument_repair_attempts: int = Field(default=0, ge=0)
    syntax_repair_attempts: int = Field(default=0, ge=0)
    verification_repair_attempts: int = Field(default=0, ge=0)
    stagnation_interventions: int = Field(default=0, ge=0)
    planner_replanning_attempts: int = Field(default=0, ge=0)
    exhausted_recovery_budgets: int = Field(default=0, ge=0)
    episodes_started: int = Field(default=0, ge=0)
    episodes_resolved: int = Field(default=0, ge=0)
    episodes_unresolved: int = Field(default=0, ge=0)
    episodes_unknown: int = Field(default=0, ge=0)
    episodes: List[RecoveryEpisode] = Field(default_factory=list)


class StagnationMetrics(BaseModel):
    """Observed stagnation detections, interventions, progress, and terminal stalls."""

    model_config = ConfigDict(extra="forbid")

    duplicate_action_detections: int = Field(default=0, ge=0)
    repeated_failure_detections: int = Field(default=0, ge=0)
    noop_edits: int = Field(default=0, ge=0)
    read_without_progress_detections: int = Field(default=0, ge=0)
    circular_loop_detections: int = Field(default=0, ge=0)
    unchanged_verification_failures: int = Field(default=0, ge=0)
    repeated_finish_rejections: int = Field(default=0, ge=0)
    intervention_attempts: int = Field(default=0, ge=0)
    stalled_terminations: int = Field(default=0, ge=0)
    measurable_progress_events: int = Field(default=0, ge=0)


class VerificationMetrics(BaseModel):
    """Technology-aware verification execution, freshness, and pass-rate accounting."""

    model_config = ConfigDict(extra="forbid")

    detected_technology: Optional[str] = None
    verification_mode: Optional[str] = None
    planned_checks: int = Field(default=0, ge=0)
    required_checks: int = Field(default=0, ge=0)
    executed_checks: int = Field(default=0, ge=0)
    passed_checks: int = Field(default=0, ge=0)
    failed_checks: int = Field(default=0, ge=0)
    unavailable_checks: int = Field(default=0, ge=0)
    skipped_checks: int = Field(default=0, ge=0)
    stale_checks: int = Field(default=0, ge=0)
    not_run_checks: int = Field(default=0, ge=0)
    fresh_passed_checks: int = Field(default=0, ge=0)
    historical_passed_checks: int = Field(default=0, ge=0)
    reverification_attempts: int = Field(default=0, ge=0)
    verification_duration_seconds: float = Field(default=0.0, ge=0.0)
    verification_pass_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overall_verification_status: Optional[str] = None
    independently_verified: bool = False
    verification_scope: Optional[str] = None
    rate_definition: str = Field(
        default="passed_completed / completed_definitive_checks (excludes unavailable, skipped, stale, not_run)"
    )


class FilesystemMetrics(BaseModel):
    """Observed workspace file and directory mutations vs start baseline."""

    model_config = ConfigDict(extra="forbid")

    files_created: int = Field(default=0, ge=0)
    files_modified: int = Field(default=0, ge=0)
    files_deleted: int = Field(default=0, ge=0)
    directories_created: int = Field(default=0, ge=0)
    noop_writes: int = Field(default=0, ge=0)
    rejected_writes: int = Field(default=0, ge=0)
    syntax_rejected_mutations: int = Field(default=0, ge=0)
    mutation_operations_count: int = Field(default=0, ge=0)
    unique_affected_paths: List[str] = Field(default_factory=list)
    unique_affected_path_count: int = Field(default=0, ge=0)
    net_changed_paths: List[str] = Field(default_factory=list)
    observability_note: str = Field(
        default=(
            "Counts observed tool mutations and bounded scoped fingerprint diffs; "
            "arbitrary shell side effects outside scanned scope are not guaranteed observable."
        )
    )


class CheckpointMetrics(BaseModel):
    """Checkpoint persistence, restoration, and session lifecycle counters."""

    model_config = ConfigDict(extra="forbid")

    save_attempts: int = Field(default=0, ge=0)
    successful_saves: int = Field(default=0, ge=0)
    failed_saves: int = Field(default=0, ge=0)
    resume_attempts: int = Field(default=0, ge=0)
    successful_restorations: int = Field(default=0, ge=0)
    rejected_restorations: int = Field(default=0, ge=0)
    interrupted_sessions: int = Field(default=0, ge=0)
    resumed_sessions: int = Field(default=0, ge=0)
    explicit_budget_extensions: int = Field(default=0, ge=0)


class TimingMetrics(BaseModel):
    """Distinct execution timings preserving overlapping interval semantics transparently."""

    model_config = ConfigDict(extra="forbid")

    logical_run_wall_seconds: Optional[float] = Field(default=None, ge=0.0)
    active_execution_seconds: float = Field(default=0.0, ge=0.0)
    planner_invocation_seconds: float = Field(default=0.0, ge=0.0)
    coder_invocation_seconds: float = Field(default=0.0, ge=0.0)
    single_invocation_seconds: float = Field(default=0.0, ge=0.0)
    tool_execution_seconds: float = Field(default=0.0, ge=0.0)
    verification_seconds: float = Field(default=0.0, ge=0.0)
    checkpoint_persistence_seconds: float = Field(default=0.0, ge=0.0)
    approval_waiting_seconds: Optional[float] = Field(default=None, ge=0.0)
    controller_overhead_seconds: Optional[float] = Field(default=None, ge=0.0)
    overlapping_categories_note: str = Field(
        default=(
            "Timing categories represent measured intervals and are not mutually exclusive: "
            "verification_seconds includes verification run_command executions already included "
            "in tool_execution_seconds. Active execution excludes time between interrupted and resumed sessions."
        )
    )


class BudgetMetrics(BaseModel):
    """Step, invocation, and recovery budget utilization metrics."""

    model_config = ConfigDict(extra="forbid")

    steps_consumed: int = Field(default=0, ge=0)
    authorized_step_budget: int = Field(default=0, ge=0)
    step_budget_utilization: Optional[float] = Field(default=None, ge=0.0)
    model_invocations_consumed: int = Field(default=0, ge=0)
    max_model_invocations: Optional[int] = Field(default=None, ge=0)
    recovery_attempts_consumed: int = Field(default=0, ge=0)
    max_total_recovery_attempts: Optional[int] = Field(default=None, ge=0)


class TelemetryCompleteness(BaseModel):
    """Explicit completeness, redaction, and failure visibility indicators."""

    model_config = ConfigDict(extra="forbid")

    token_metadata: str = Field(default="unavailable")
    timing_metadata: str = Field(default="unavailable")
    checkpoint_restored: bool = False
    trace_write_failures: int = Field(default=0, ge=0)
    metrics_export_failures: int = Field(default=0, ge=0)
    secret_redactions_applied: int = Field(default=0, ge=0)
    warnings: List[str] = Field(default_factory=list)


class RunMetrics(BaseModel):
    """Top-level authoritative versioned telemetry record for a single logical agent run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=METRICS_SCHEMA_VERSION, ge=1)
    run_id: str = Field(..., min_length=1)
    execution_session_ids: List[str] = Field(default_factory=list)
    execution_mode: str = Field(..., description="'single_model' or 'dual_model'")
    configured_models: Dict[str, Optional[str]] = Field(default_factory=dict)
    task_summary: Optional[str] = None
    workspace_root: Optional[str] = None
    started_at: str
    finished_at: Optional[str] = None
    terminal_status: str
    completion_outcome: Optional[str] = None
    model_metrics: Dict[str, ModelRoleMetrics] = Field(default_factory=dict)
    token_metrics: TokenAccountingMetrics = Field(default_factory=TokenAccountingMetrics)
    tool_metrics: ToolExecutionMetrics = Field(default_factory=ToolExecutionMetrics)
    recovery_metrics: RecoveryMetrics = Field(default_factory=RecoveryMetrics)
    stagnation_metrics: StagnationMetrics = Field(default_factory=StagnationMetrics)
    verification_metrics: VerificationMetrics = Field(default_factory=VerificationMetrics)
    checkpoint_metrics: CheckpointMetrics = Field(default_factory=CheckpointMetrics)
    filesystem_metrics: FilesystemMetrics = Field(default_factory=FilesystemMetrics)
    timing_metrics: TimingMetrics = Field(default_factory=TimingMetrics)
    budget_metrics: BudgetMetrics = Field(default_factory=BudgetMetrics)
    telemetry_completeness: TelemetryCompleteness = Field(default_factory=TelemetryCompleteness)
    telemetry_warnings: List[str] = Field(default_factory=list)
