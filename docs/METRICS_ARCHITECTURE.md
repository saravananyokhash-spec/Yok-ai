# YOK AI — Metrics Architecture (Phase 6)

## 1. Architectural Overview

Phase 6 introduces a modular, backward-compatible observability package under [`src/yok_ai/metrics/`](file:///D:/YOK%20AI/src/yok_ai/metrics/__init__.py) shared across both single-model and dual-model execution modes:

```text
User Task / --resume
   │
   ▼
Agent Controller (controller.py) / TaskPlanner (planner.py)
   ├── TelemetryCollector (metrics/collector.py)
   │      ├── ExecutionEvent stream (metrics/events.py) ──► RunTracer (.events.jsonl + .json)
   │      ├── ModelInvocationRecord & Role Aggregation (metrics/aggregation.py)
   │      ├── Tool Lifecycle State Machine & Denominator-Explicit Rates
   │      ├── Recovery Episode Attribution & Stagnation Counters
   │      ├── Verification Evidence & Filesystem Baseline Diff
   │      └── Active Execution vs Logical Wall Time Accounting
   ├── RunMetrics Schema v1 (metrics/types.py)
   ├── Secret Redaction Engine (metrics/redaction.py)
   ├── Atomic Safe Exporter & Loader (metrics/exporter.py)
   └── CLI Formatter & Historical Comparison (metrics/reporter.py, metrics/comparison.py)
```

---

## 2. Package Responsibilities

| Module | Responsibility | Key Components |
| :--- | :--- | :--- |
| [`metrics/types.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/types.py) | Versioned Pydantic v2 telemetry contracts (`extra="forbid"`) | `RunMetrics` (`schema_version=1`), `ModelRoleMetrics`, `TokenAccountingMetrics`, `ToolExecutionMetrics`, `RecoveryMetrics`, `StagnationMetrics`, `VerificationMetrics`, `CheckpointMetrics`, `FilesystemMetrics`, `TimingMetrics`, `BudgetMetrics`, `TelemetryCompleteness`, `TraceVerbosity` |
| [`metrics/events.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/events.py) | Typed lifecycle event log (`EVENT_SCHEMA_VERSION=1`) | `ExecutionEventType` (27 event categories), `ExecutionEvent`, `_coerce_json_safe` |
| [`metrics/redaction.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/redaction.py) | Recursive secret sanitization on deep copies | `redact_text`, `redact_payload`, `redact_payload_with_stats`, `bound_and_redact_text`, `REDACTION_LIMITATIONS_DISCLOSURE` |
| [`metrics/aggregation.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/aggregation.py) | Exact statistical & throughput math | `ns_to_seconds`, `safe_rate`, `compute_generation_throughput`, `compute_percentile_inclusive` (R-7), `compute_latency_stats`, `aggregate_model_role_metrics`, `aggregate_token_metrics` |
| [`metrics/collector.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/collector.py) | Controller-synchronized state accumulation & resume migration | `TelemetryCollector`, `to_state()`, `from_state()`, `from_phase5_checkpoint()` |
| [`metrics/exporter.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/exporter.py) | Safe JSON persistence, discovery & schema validation | `validate_metrics_export_path`, `save_run_metrics`, `save_redacted_json`, `persist_session_metrics`, `load_run_metrics`, `list_stored_metrics` |
| [`metrics/reporter.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/reporter.py) | CLI rendering with strict `N/A` handling | `format_cli_metrics_summary`, `format_metrics_list_table` |
| [`metrics/comparison.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/comparison.py) | Historical comparative analysis & guardrails | `compare_runs`, `RunComparisonReport`, `MetricComparisonDelta`, `format_comparison_report` |

---

## 3. Lifecycle Synchronization & Invariants

1. **Non-Fabrication Rule:** Missing provider tokens (`prompt_tokens_reported`, `completion_tokens_reported`), missing durations, zero-denominator rates, and zero/non-positive `eval_duration` throughputs are stored strictly as `None` and rendered as `N/A` in CLI reports.
2. **Idempotent Attribution & Deduplication:** `TelemetryCollector` keys model invocations by `invocation_id` and tool lifecycles by `tool_call_id` (gating `_fs_counts` and `_reverification_attempts` via `outcome_recorded`), preventing duplicate counting across terminal reconciliation and checkpoint resume.
3. **Checkpoint State Continuity (`schema_version = 1`):** [`TaskCheckpoint`](file:///D:/YOK%20AI/src/yok_ai/agent/checkpoint.py) carries optional `metrics_state: Optional[Dict[str, Any]] = None` (redacted on save). Legacy Phase 5 checkpoints (`metrics_state=None`) restore cleanly with an explicit migration warning (`from_phase5_checkpoint`).
4. **Independence of Controls under `--no-metrics`:** Disabling metrics omits `RunMetrics` collection and export while keeping technology-aware verification, `ApprovalPolicy`, syntax validation, and checkpointing completely unchanged.
