# YOK AI — Telemetry & Event Schemas (Phase 6)

## 1. Versioned Schema Identifiers

- `METRICS_SCHEMA_VERSION = 1` ([`metrics/types.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/types.py))
- `EVENT_SCHEMA_VERSION = 1` ([`metrics/events.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/events.py))
- `TRACE_SCHEMA_VERSION = 2` ([`metrics/types.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/types.py))

All Pydantic models set `ConfigDict(extra="forbid")`. Invalid JSON payloads or unsupported `schema_version` integers fail explicitly with `TelemetryError`.

---

## 2. `RunMetrics` Schema (`schema_version = 1`)

Top-level fields serialized by `RunMetrics`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `schema_version` | `int` (`1`) | Version identifier validated on load. |
| `run_id` | `str` | Logical run identifier preserved across checkpoint resume. |
| `execution_session_ids` | `list[str]` | Ordered session IDs spanning initial and resumed runs. |
| `execution_mode` | `str` | `"single_model"` or `"dual_model"`. |
| `configured_models` | `dict[str, str \| null]` | Active configured model mapping (`single` or `planner` + `coder`). |
| `task_summary` | `str \| null` | Redacted, bounded task excerpt (`<= 240` chars). |
| `workspace_root` | `str \| null` | Resolved workspace directory path string. |
| `started_at`, `finished_at` | `str` / `str \| null` | UTC ISO-8601 timestamps for logical run bounds. |
| `terminal_status` | `str` | `AgentStatus` value (`completed`, `blocked`, `interrupted`, `stalled`, `incomplete`, `max_steps_exceeded`, `error`, `cancelled`). |
| `completion_outcome` | `str \| null` | `CompletionOutcome` classification when terminal. |
| `model_metrics` | `dict[str, ModelRoleMetrics]` | Per-role invocations, failures/regenerations, tokens, latency distributions (`min`, `max`, `mean`, `median`, `p95`, `percentile_method="linear_interpolation_inclusive"`), Ollama provider durations, and throughput. |
| `token_metrics` | `TokenAccountingMetrics` | Measured reported token sums (`reported_prompt_tokens`, `reported_completion_tokens`, `reported_total_tokens`), metadata completeness counts & label (`"complete"`, `"partial"`, `"unavailable"`), plus `by_role`, `by_model`, `by_session`, `configured_limits`. |
| `tool_metrics` | `ToolExecutionMetrics` | Lifecycle totals, explicit `rate_denominators`, `execution_success_rate`, `request_fulfillment_rate`, `policy_denial_rate`, error category distribution, and `by_tool: dict[str, PerToolMetrics]`. |
| `recovery_metrics` | `RecoveryMetrics` | Recovery counters by mechanism/classification and attributed `RecoveryEpisode[]` (`resolved`, `unresolved`, `unknown`). |
| `stagnation_metrics` | `StagnationMetrics` | Counts for all 7 `StagnationType` classifications, `intervention_attempts`, `stalled_terminations`, `measurable_progress_events`. |
| `verification_metrics` | `VerificationMetrics` | Detected stack, verification mode, check counts (`planned`, `required`, `executed`, `passed`, `failed`, `unavailable`, `skipped`, `stale`, `not_run`, `fresh_passed`, `historical_passed`), `reverification_attempts`, `verification_pass_rate`, and `rate_definition`. |
| `checkpoint_metrics` | `CheckpointMetrics` | `save_attempts`, `successful_saves`, `failed_saves`, `resume_attempts`, `successful_restorations`, `rejected_restorations`, `interrupted_sessions`, `resumed_sessions`, `explicit_budget_extensions`. |
| `filesystem_metrics` | `FilesystemMetrics` | Baseline fingerprint diff counts (`files_created`, `files_modified`, `files_deleted`, `net_changed_paths`) plus tool write stats (`directories_created`, `noop_writes`, `rejected_writes`, `syntax_rejected_mutations`, `mutation_operations_count`). |
| `timing_metrics` | `TimingMetrics` | Separate overlapping timing buckets plus explicit `overlapping_categories_note`. |
| `budget_metrics` | `BudgetMetrics` | `steps_consumed`, `authorized_step_budget`, `step_budget_utilization`, `model_invocations_consumed`, `max_model_invocations`, `recovery_attempts_consumed`, `max_total_recovery_attempts`. |
| `telemetry_completeness` | `TelemetryCompleteness` | Metadata statuses (`token_metadata`, `timing_metadata`), `checkpoint_restored`, `trace_write_failures`, `metrics_export_failures`, `secret_redactions_applied`, `warnings`. |
| `telemetry_warnings` | `list[str]` | Explicit diagnostics (missing/partial metadata, Phase 5 checkpoint migration, write/export failures). |

---

## 3. Execution Event Schema (`ExecutionEventType`, `schema_version = 1`)

Each line in `traces/<run_id>.events.jsonl` is an `ExecutionEvent` with `schema_version`, `event_id`, `run_id`, `session_id`, monotonic `sequence`, UTC `timestamp`, `event_type`, optional `step`, `model_role`, `model_id`, `invocation_id`, `tool_call_id`, `duration_seconds`, and redacted JSON-safe `metadata`:

- **Run lifecycle:** `run_started`, `run_finished`, `run_interrupted`
- **Model & planning:** `model_request_started`, `model_request_finished`, `model_request_failed`, `plan_created`, `plan_rejected`
- **Tool lifecycle:** `tool_requested`, `tool_approved`, `tool_denied`, `tool_execution_started`, `tool_execution_finished`, `tool_execution_failed`
- **Recovery & stagnation:** `recovery_started`, `recovery_finished`, `stagnation_detected`, `stagnation_intervention`
- **Verification & completion:** `verification_started`, `verification_finished`, `verification_invalidated`, `completion_requested`, `completion_accepted`, `completion_rejected`
- **Checkpointing:** `checkpoint_saved`, `checkpoint_save_failed`, `checkpoint_restored`
