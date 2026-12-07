# YOK AI — Metrics Semantics and Evaluation Definitions (Phase 6)

## 1. Exact Mathematical & Denominator Definitions

1. **Nanosecond Conversion (`ns_to_seconds`):**
   Converts valid non-negative integer Ollama nanosecond counters (`total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration`) via `round(ns / 1_000_000_000.0, 9)`. Negative, boolean, or non-integer inputs return `None`.
2. **Generation Throughput (`compute_generation_throughput`):**
   $$\text{tokens\_per\_sec} = \frac{\text{eval\_tokens}}{\text{eval\_duration\_seconds}} \quad (\text{strictly requires } \text{eval\_duration\_seconds} > 0 \text{ and } \text{eval\_tokens} \ge 0)$$
   Returns `None` / `"N/A"` otherwise.
3. **Latency Percentiles (`compute_percentile_inclusive`):**
   Uses deterministic R-7 linear interpolation on sorted client-observed `request_latency_seconds`:
   $$\text{index} = p \cdot (n - 1), \quad \text{value} = x_{\lfloor \text{index} \rfloor} + (\text{index} - \lfloor \text{index} \rfloor) \cdot (x_{\lceil \text{index} \rceil} - x_{\lfloor \text{index} \rfloor})$$
   - For `n = 0`: `None` (`N/A`).
   - For `n = 1`: exact single value (`min = max = mean = median = p95`).
4. **Tool Lifecycle Rates (`ToolExecutionMetrics`):**
   - `execution_success_rate = successful_executions / completed_executed_calls` (excludes denied, argument-rejected, unexecuted, and uncertain/interrupted calls).
   - `request_fulfillment_rate = successful_executions / requested_calls` (reflects all requested tool calls including policy/user denials and validation rejections).
   - `policy_denial_rate = policy_denied_calls / policy_evaluated_calls`.
   - Zero denominators always yield `None` (`N/A`).
5. **Verification Pass Rate (`VerificationMetrics`):**
   - Denominator = completed definitive checks (`fresh_passed + failed`).
   - Excludes `unavailable`, `skipped`, `stale`, and `not_run` checks so absent optional tools or unexecuted tests do not artificially pass or inflate scores.
6. **Overlapping Time Intervals (`TimingMetrics`):**
   `verification_seconds` includes verification `run_command` executions that are also counted inside `tool_execution_seconds`. `active_execution_seconds` sums monotonic session run intervals only and excludes idle wall time between paused/interrupted and resumed sessions (`logical_run_wall_seconds >= active_execution_seconds`).

---

## 2. Recovery Episode Attribution Rules

- Each recoverable failure or anomaly creates a `RecoveryEpisode` with initial status `"unresolved"`.
- Inline anomalies (`provider_retry`, `inline_regeneration`) resolve when subsequent model generation succeeds cleanly in the loop.
- Text-only corrective turns resolve when the model subsequently produces structured tool calls.
- Tool execution failures (e.g. `syntax_error`, `argument_error`) only resolve when a later tool call matching the same `(tool_name, path)` (or matching `write_file`/`edit_file` target path) succeeds — unrelated tool calls on other files leave the episode `"unresolved"`.
- Verification failures resolve only when a verification command passes or `finish_task` passes controller verification.
- Open episodes remaining upon interruption/cancellation/block transition to `"unknown"`, never `"resolved"`.

---

## 3. Historical Run Comparison Guardrails (`compare_runs`)

- Emits explicit `compatibility_warnings` when comparing runs with different tasks, workspace roots, verification modes, step budgets, or token completeness labels.
- Marks `reported_total_tokens` / `reported_prompt_tokens` / `reported_completion_tokens` deltas `comparable = False` if completeness is `unavailable` or mismatched across Run A and Run B.
- Always outputs `interpretation_disclaimer`: *"Single-run telemetry comparison reflects observed execution only and does not constitute statistical evidence of general model or architecture superiority or coding accuracy."*
