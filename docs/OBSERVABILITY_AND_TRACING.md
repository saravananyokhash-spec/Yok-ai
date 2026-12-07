# YOK AI — Observability and Execution Tracing (Phase 6)

## 1. Execution Tracing Architecture ([`src/yok_ai/agent/tracer.py`](file:///D:/YOK%20AI/src/yok_ai/agent/tracer.py))

`RunTracer` (`trace_schema_version = 2`) persists execution summaries (`traces/<run_id>.json`) and live chronological event streams (`traces/<run_id>.events.jsonl`) with configurable verbosity, byte bounds, secret redaction, and non-blocking error handling.

---

## 2. Trace Verbosity Modes (`TraceVerbosity`)

| Mode | CLI Flag | Config Value | Persisted Trace Content |
| :--- | :--- | :--- | :--- |
| **OFF** | `--trace-level off` | `off` | Writes zero `.json` and zero `.events.jsonl` files (`trace_path = None`). `RunMetrics` still runs if `--metrics` is enabled. |
| **METADATA** *(default)* | `--trace-level metadata` | `metadata` | Writes redacted `request_summary` / `response_summary`, token/timing metadata, `parsed_tool_calls`, `tool_results` (preserving backward-compatible `syntax_status` and `approval_decision`), recovery events, verification/checkpoint summaries, metrics, and `.events.jsonl`. Excludes raw `request_json` prompt lists and `response_json` thinking/raw response blobs. |
| **DEBUG_REDACTED** | `--trace-level debug-redacted` | `debug_redacted` | Includes bounded, recursively redacted `request_json` and `response_json` payloads per step in addition to full metadata and JSONL events. |

---

## 3. Configuration & Environment Variables ([`src/yok_ai/config.py`](file:///D:/YOK%20AI/src/yok_ai/config.py))

TOML `[metrics]` and `[trace]` sections plus `YOK_*` environment overrides:

- `enable_metrics` (`YOK_ENABLE_METRICS`, default `True`)
- `metrics_dir` (`YOK_METRICS_DIR`, default `traces/metrics`)
- `trace_level` (`YOK_TRACE_LEVEL`, `"off"` | `"metadata"` | `"debug_redacted"`, default `"metadata"`)
- `trace_dir` (`YOK_TRACE_DIR`, default `traces`)
- `max_trace_bytes` (`YOK_MAX_TRACE_BYTES`, default `2097152`)
- `max_trace_text_chars` (`YOK_MAX_TRACE_TEXT_CHARS`, default `2000`)
- `max_trace_output_chars` (`YOK_MAX_TRACE_OUTPUT_CHARS`, default `4000`)
- `redact_telemetry` (`YOK_REDACT_TELEMETRY`, default `True`)

---

## 4. Bounds, Atomic Writes & Non-Blocking Error Tolerance

1. **Text Bounding First After Redaction:** Secrets are redacted *before* truncation via `bound_and_redact_text` so truncated credential tails cannot bypass regex matching.
2. **Hard Trace Size Enforcement (`max_bytes`):** If serialized trace JSON exceeds `max_bytes`, `_save()` progressively strips debug `request_json`/`response_json` payloads, halves older in-memory `events`, trims oldest `steps` (recording `steps_trimmed` and `size_capped=True` in `truncation_metadata`), and falls back to compact JSON encoding if still tight.
3. **JSONL Stream Bounding:** Each event written via `record_event()` checks `events_path.stat().st_size + len(line) <= max_bytes` prior to appending.
4. **Non-Blocking Failure Handling:** Filesystem or reparse-point errors during trace/JSONL writes populate `tracer.last_write_error`, invoke `collector.record_trace_write_failure()`, and emit warnings in `RunMetrics.telemetry_completeness` without crashing the autonomous execution loop.
5. **Pre-Phase 6 Traces Notice:** Existing `.json` trace files written in `traces/` prior to Phase 6 are preserved as historical artifacts and may contain unredacted payloads.

---

## 5. CLI Usage Summary

```powershell
# Run with detailed metrics report and explicit redacted JSON export
yok run "Add calc.py and tests" -w D:\proj --metrics-detail --metrics-json D:\out\run.json

# Export overwrite guard (fails unless --overwrite-metrics is supplied)
yok run "Re-run task" -w D:\proj --metrics-json D:\out\run.json --overwrite-metrics

# Disable telemetry metrics while preserving verification and security policy
yok run "Verify project" -w D:\proj --no-metrics

# Enable redacted debug step request/response tracing
yok run "Debug prompt flow" -w D:\proj --trace-level debug-redacted

# Historical inspection and run comparison
yok metrics list -w D:\proj
yok metrics show <run_id_or_path> --json
yok metrics compare <run_a> <run_b> --output comparison.json
```
