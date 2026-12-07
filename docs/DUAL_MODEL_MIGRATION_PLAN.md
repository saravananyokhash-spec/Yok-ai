# YOK-AI Dual-Model Migration & Implementation Plan

**Target Repository:** `D:\YOK AI`  
**Reference Repository (Read-Only):** `D:\YOK-AI-2`  
**Baseline Archive:** `D:\YOK AI\.backups\yok_ai_pre_dual_model_baseline.zip` (`998` files verified)  
**Verified Starting Baseline:** `672 passed, 3 skipped` (`675 collected` in `32.64s`), `0` AST syntax errors across `38` `.py` files.

---

## 1. Execution Principles

1. **Incremental Delivery:** Implement one phase at a time, preserving all existing passing tests (`tests/test_*.py`) after every change.
2. **Target Architecture First:** Build modular, typed components matching `D:\YOK AI` idioms (`pydantic` v2, `BaseTool`, `LLMProvider`, `ConversationContext`, `RunTracer`) rather than importing monolithic blocks from `D:\YOK-AI-2`.
3. **Zero Benchmark Hardcoding & Zero Experimental Scope:** Exclude `D:\YOK-AI-2/multi_agent/`, `multi_model.py`, `mvp_cli.py`, `tools/mvp.py`, `tools/isolated.py`, and benchmark-specific deliverable evaluators.
4. **No Fake Passing Evidence:** Do not report live model acceptance as passing without executing actual Ollama runs against `qwen2.5:3b`, `qwen3:4b`, and `qwen2.5-coder:7b`.

---

## 2. Phase-by-Phase Migration Plan

### Phase 1 — Audit and Baseline (**Completed**)
- **Deliverables Created:**
  - Verified baseline backup `D:\YOK AI\.backups\yok_ai_pre_dual_model_baseline.zip`
  - `docs/DUAL_MODEL_AUDIT.md`
  - `docs/DUAL_MODEL_ARCHITECTURE.md`
  - `docs/DUAL_MODEL_MIGRATION_PLAN.md`
- **Gate Check:** `pytest` baseline unchanged (`672 passed, 3 skipped`); zero production source files edited.

---

### Phase 2 — Dual-Model Configuration, Planner, Coder Prompts, and Model Routing (**Completed**)
- **Objective:** Enable explicit `--dual-model` (`qwen3:4b` planner + `qwen2.5-coder:7b` coder) while preserving single-model (`qwen2.5:3b`) behavior unchanged.
- **Implemented Files:**
  - `Modified` `src/yok_ai/config.py`: `dual_model`, `planner_model`, `coder_model`, `planner_timeout`, `planner_temperature`, `coder_temperature`, `planner_max_tokens`, `coder_max_tokens`, `planner_max_retries`, `planner_max_steps`, `planner_thinking`, `coder_thinking`, `single_thinking`, `model_thinking`, and TOML/JSON `config_file` precedence (`CLI/kwargs > YOK_* env > .env > config_file > defaults`).
  - `Modified` `src/yok_ai/llm/types.py`: optional `model`, `response_format`, `think`, `timeout` on `GenerationRequest`; `model`, `thinking`, `latency_seconds`, `metadata`, `tool_call_source` on `GenerationResponse`; unfabricated `prompt_tokens_reported` / `completion_tokens_reported` on `TokenUsage`.
  - `Created` `src/yok_ai/llm/thinking.py`: `separate_thinking` / `strip_thinking` handling both `<think>`/`<thinking>` blocks and Ollama `message.thinking`, failing closed on malformed tags.
  - `Modified` `src/yok_ai/llm/providers/ollama.py`: per-request model routing, `format`, thinking-support filtering (`supports_thinking_parameter`), monotonic latency timing, native-first tool parsing + conservative `extract_fallback_tool_calls`, parameterized `check_health`/`check_generation`/`get_capabilities`. Cleaned 2 `F401` unused imports.
  - `Created` `src/yok_ai/llm/router.py` & updated `src/yok_ai/llm/__init__.py`: `ModelRole`, `RoleGenerationConfig`, `ModelRoleRouter`.
  - `Created` `src/yok_ai/agent/prompts.py`: `DEFAULT_CODING_AGENT_SYSTEM_PROMPT`, `PLANNER_SYSTEM_PROMPT`, `DUAL_MODEL_CODER_GUIDANCE`, `build_effective_system_prompt`, `build_planner_user_prompt`, `format_plan_for_coder`, `build_coder_task_prompt`.
  - `Created` `src/yok_ai/agent/planner.py` & updated `src/yok_ai/agent/__init__.py`: `TaskPlan`, `ModuleContract`, `PlanningResult`, `PlanValidationError`, `TaskPlanner`, `collect_read_only_workspace_context`.
  - `Modified` `src/yok_ai/agent/context.py`, `src/yok_ai/agent/tracer.py`, `src/yok_ai/agent/controller.py`, `src/yok_ai/cli.py`: `Agent` dual-model planning integration + `AgentResult` telemetry; `RunTracer.record_planning`; `--dual-model`, `--planner-model`, `--coder-model`, conflict validation, and startup banner.
- **Verification Gate Outcome:**
  - `716 passed, 3 skipped` (`719` collected; all `672` baseline tests plus `44` new Phase 2 unit & mocked-HTTPX integration tests passing).
  - Live Ollama smoke tests verified (`qwen2.5:3b`, `qwen3:4b`, `qwen2.5-coder:7b`, and end-to-end 3-step `hello.py` orchestration).
  - See [PHASE_2_IMPLEMENTATION_REPORT.md](file:///D:/YOK%20AI/docs/PHASE_2_IMPLEMENTATION_REPORT.md) for complete evidence.

---

### Phase 3 — Tool Engine, Argument Validation, and Security Integration
- **Objective:** Close tool argument, filesystem editing, shell working-directory (`Known Defect #3`), and approval policy (`Known Defect #6`) gaps.
- **Target Files:**
  - `Modify` `src/yok_ai/tools/base.py`: configure `extra="forbid"` contract enforcement so unknown/malformed keys produce actionable `ToolArgumentError` guidance.
  - `Modify` `src/yok_ai/tools/security.py`: harden ancestor traversal against Windows directory junctions / reparse points (`FILE_ATTRIBUTE_REPARSE_POINT`) alongside symlinks.
  - `Create` `src/yok_ai/tools/policy.py`: `ToolPermissionClass`, `ApprovalPolicy` (`InteractivePolicy`, `AutoApprovePolicy`, `ReadOnlyPolicy`), non-bypassable dangerous command blocklist (`is_command_prohibited`), explicit non-OS-sandbox security metadata.
  - `Modify` `src/yok_ai/tools/workspace.py`:
    - Add `start_line`/`end_line` to `ReadFileTool`.
    - Add `EditFileTool` and `SearchFilesTool`.
    - Add pre-commit Markdown-fence sanitization & AST (`ast.parse`) / JS (`node --check` when available) validation in `WriteFileTool` and `EditFileTool` using atomic `.tmp` staging.
    - Improve `RunCommandTool` non-directory `cwd` error guidance and hook `ApprovalPolicy` without silent cwd substitution.
    - Clean up unused `F401 msvcrt` import.
  - `Modify` `src/yok_ai/cli.py` & `src/yok_ai/agent/controller.py`: wire `edit_file`, `search_files`, and unified `ApprovalPolicy` consistently across all `MUTATING` and `SHELL` tools.
- **Verification Gate:**
  - Unit tests verifying: rejected unexpected args, `EditFileTool` atomicity/syntax rollback, `SearchFilesTool` workspace isolation, junction/symlink rejection, `'hello.py'` passed as `cwd` rejected with clear error without running command, prohibited commands blocked even with `--auto-approve`, and full `test_workspace_tools.py` Job-Object suite passes.

---

### Phase 4 — Autonomous Execution, Response Recovery, and Stall Detection
- **Objective:** Eliminate premature failures on empty/truncated/text-only turns (`Known Defects #1, #2`) and cyclic stalls (`Known Defect #5`).
- **Target Files:**
  - `Modify` `src/yok_ai/exceptions.py`: add `AgentStalledError` / recovery taxonomy fields cleanly while preserving `YokAIError` compatibility.
  - `Modify` `src/yok_ai/agent/controller.py` (`AgentStatus`): add `AgentStatus.STALLED` (`"stalled"`) cleanly.
  - `Create` `src/yok_ai/agent/recovery.py`: classify `EMPTY_RESPONSE`, `TRUNCATED_LENGTH`, `MALFORMED_TOOL_CALL`, `TEXT_ONLY`, `PROVIDER_FAILURE`; build bounded recovery prompts without corrupting `ConversationContext` pairing.
  - `Create` `src/yok_ai/agent/stagnation.py`: adapt `StagnationDetector` (`DUPLICATE_ACTION`, `NOOP_EDIT`, `CIRCULAR_LOOP`, `READ_WITHOUT_PROGRESS`, `UNCHANGED_VERIFICATION_FAILURE`) with accurate `READ_ONLY_TOOLS` set and generic failure categories.
  - `Modify` `src/yok_ai/agent/controller.py`: integrate planner handoff, `recovery.py`, and `stagnation.py` inside `_run_loop()` while keeping existing `_drain_unresolved_calls` and `_reconcile_records` transactional guarantees intact.
- **Verification Gate:**
  - Regression tests (`tests/test_recovery.py`, `tests/test_stagnation.py`, updated `tests/test_agent.py`) proving recovery from empty & length-truncated responses, bounded exit after repeated text-only replies, termination on duplicate/alternating loops (`AgentStatus.STALLED`), and cancellation safety during recovery.

---

### Phase 5 — Technology-Aware Verification, Checkpointing, and Completion
- **Objective:** Deliver stack-aware verification (`Known Defect #4`), full `--resume` persistence (`Known Defect #7`), and accurate `--verify`/`--no-verify` completion (`Known Defect #8`).
- **Target Files:**
  - `Create` `src/yok_ai/verifier.py` (or `src/yok_ai/verifier/` package integrated cleanly with `src/yok_ai/validator.py`):
    - Stack classification (`python`, `javascript`, `node`, `web_static`, `mixed`, `empty`).
    - Inspect `package.json`, `pyproject.toml`, HTML `<script>`/`<link>` assets (`HTMLParser`), JS static checks (`const` reassignment, unbound handlers), and optional `node --check` execution without ever claiming unexecuted browser runs.
    - Explicit rule preventing `pytest` suggestions or auto-execution on non-Python workspaces.
  - `Create` `src/yok_ai/agent/checkpoint.py`: `TaskCheckpoint` (`schema_version=1`), `CheckpointManager` atomic save/load/clear under `.yok_ai/checkpoint.json`, persisting `ConversationContext.to_dict()`, task, plan, exact model config, limits, approval policy, recovery counters, metrics, and sanitized pending approval.
  - `Modify` `src/yok_ai/agent/controller.py` & `src/yok_ai/cli.py`:
    - Connect tech-aware verification & workspace file-hash freshness tracking into `_verify_completion` (`FinishTaskTool`).
    - Enforce honest `--no-verify` reporting (`verified=False`).
    - Add `--resume` CLI option making positional `TASK` optional; implement compatibility checks and safe pending-approval re-validation on resume.
- **Verification Gate:**
  - Unit tests (`tests/test_verifier.py`, `tests/test_checkpoint.py`, updated `tests/test_cli.py`, `tests/test_agent.py`): Python vs Node/JS vs static HTML/CSS/JS verification selection, `--no-verify` explicit unverified reporting, interrupted run -> `--resume` without re-typing task, mismatched model/workspace checkpoint rejection, and unauthorized pending command not replayed blindly.

---

### Phase 6 — Metrics, Observability, and Execution Tracing *(Completed)*
- **Objective:** Implement complete, non-fabricated runtime metrics, typed execution event streaming, secret-redacted tracing, and historical CLI run inspection.
- **Delivered Files:**
  - Modular package `src/yok_ai/metrics/` (`types.py`, `events.py`, `redaction.py`, `aggregation.py`, `collector.py`, `exporter.py`, `reporter.py`, `comparison.py`, `__init__.py`), `src/yok_ai/exceptions.py` (`TelemetryError`), `src/yok_ai/llm/types.py` (`ProviderTimingMetadata`), `src/yok_ai/llm/providers/ollama.py`, `src/yok_ai/agent/planner.py`, `src/yok_ai/config.py`, `src/yok_ai/agent/tracer.py` (`TraceVerbosity`), `src/yok_ai/agent/checkpoint.py` (`metrics_state`), `src/yok_ai/agent/controller.py`, `src/yok_ai/cli.py`, `tests/test_metrics.py`, `tests/test_observability.py`.
- **Verification Gate:**
  - `67` deterministic scenarios covering `RunMetrics` v1 aggregation, Ollama ns timings, redaction without live context/tool mutation, `TraceVerbosity` (`off`/`metadata`/`debug_redacted`), Phase 5 checkpoint migration, CLI flags (`--metrics`/`--no-metrics`/`--metrics-json`/`--trace-level`) and `yok metrics list|show|compare`, plus live Ollama acceptance (`Tests A–H`) (`910 passed, 3 skipped` full pytest baseline).

---

### Phase 7 — Regression, Code Hygiene, and Live Ollama Acceptance Testing
- **Objective:** Validate end-to-end reliability across unit tests and real local Ollama models (`qwen2.5:3b`, `qwen3:4b`, `qwen2.5-coder:7b`).
- **Scope:**
  - Run full automated unit & integration regression suite (`pytest`).
  - Clean up minor unused `F401`/`F841`/`E402` lint warnings introduced or flagged during baseline (`pyproject.toml` optional `[tool.ruff]` configuration if approved).
  - Run live Ollama acceptance scenarios against running Ollama daemon (isolated workspaces):
    1. **Single-model (`qwen2.5:3b`) Python task** (with pytest verification).
    2. **Dual-model (`qwen3:4b` + `qwen2.5-coder:7b`) Python multi-file task** (verifying planner read-only isolation + coder tool execution + verification).
    3. **Dual-model JavaScript / Node or HTML/CSS/JS task** (verifying zero `pytest` invocation + Node/static asset verification).
    4. **Checkpoint & `--resume` interruption test** (verifying resume without re-entering task).
    5. **Missing-model failure test** (verifying clean error, zero silent fallback).
- **Verification Gate:** Zero failed unit tests, clean lint check, and verified logs/traces from actual live acceptance executions (any skipped external tests explicitly reported).

---

## 3. Dependency & Ordering Summary

```text
Phase 1 (Audit & Backup)
   │
   ▼
Phase 2 (Config, LLM Types, Thinking, Ollama Extensions, Router, Planner, Prompts)
   │
   ▼
Phase 3 (Tool Schemas, Edit/Search, Pre-Commit Syntax, Security & Approval Policy)
   │
   ▼
Phase 4 (Controller Recovery State Machine & Stagnation Engine)
   │
   ▼
Phase 5 (Tech-Aware Verifier, Checkpoint/Resume, Finish Gating)
   │
   ▼
Phase 6 (Per-Role RunMetrics, Redacted Tracer, CLI Summary)
   │
   ▼
Phase 7 (Full Regression, Lint Hygiene, Live Single & Dual-Model Acceptance)
```

| Phase | Status | Summary |
| :--- | :--- | :--- |
| Phase 1 — Audit & Snapshot | Completed | Read-only reference audit, architecture spec, baseline backup (`yok_ai_pre_dual_model_baseline.zip`). |
| Phase 2 — Dual-Model Foundation & Routing | Completed | Config, `TaskPlan`, `ModelRoleRouter`, `TaskPlanner`, extended `OllamaProvider`, prompt composition, dual-model tracing & CLI wiring (`716 passed, 3 skipped`). |
| Phase 3 — Tool Engine, Argument Validation & Security | **Completed** | Strict `extra="forbid"` schemas, `edit_file`, `search_files`, `read_file` line ranges, atomic commits, `.py`/Node syntax checks, hardened `WorkspacePathValidator` (UNC/device/drive-relative/reparse-junction checks), composable non-bypassable `ApprovalPolicy`, direct-argv `run_command` + non-dir `cwd` recovery, `ToolExecutionOutcome`, controller/CLI/prompt integration, and Phase 3 test suite (`784 passed, 3 skipped` verified — see `PHASE_3_IMPLEMENTATION_REPORT.md`). |
| Phase 4 — Recovery & Stagnation Engine | **Completed** | `recovery.py` anomaly taxonomy & `RecoveryBudgetTracker`, `stagnation.py` (`StagnationDetector` & bounded `FileFingerprint`), `ConversationContext.to_recovery_generation_request`, `AgentStatus.STALLED`, optional `enable_planner_replanning=False`, `RunTracer` & CLI updates, `test_recovery.py` + `test_stagnation.py` (`810 passed, 3 skipped` verified — see `PHASE_4_IMPLEMENTATION_REPORT.md`). |
| Phase 5 — Verifier & Checkpointing | **Completed** | Modular `verifier/` (`detector.py`, `python_verifier.py`, `javascript_verifier.py`, `web_verifier.py`, `planner.py`, `freshness.py`, `evidence.py`), controller-owned `finish_task` verification + SHA-256 staleness gating, honest `--verify`/`--no-verify` & `PARTIALLY_VERIFIED`, `checkpoint.py` (`TaskCheckpoint` v1 + `CheckpointManager` + CLI `--resume`/`--extend-budget`/`--extra-retries`), Windows CRLF `edit_file` & `sys.executable -m pytest` fixes (`843 passed, 3 skipped` verified — see `PHASE_5_IMPLEMENTATION_REPORT.md`). |
| Phase 6 — Metrics, Observability & Tracing | **Completed** | Modular `metrics/` package (`RunMetrics` v1, `ExecutionEvent` v1, recursive secret redaction, ns-to-s Ollama timing, inclusive latency percentiles, tool/recovery/verification/fs metrics, active vs wall time, historical `compare_runs`), `RunTracer` v2 (`OFF`/`METADATA`/`DEBUG_REDACTED`), `metrics_state` checkpoint continuity + Phase 5 fallback, CLI flags & `yok metrics list\|show\|compare`, and `67` deterministic tests (`910 passed, 3 skipped` — see `PHASE_6_IMPLEMENTATION_REPORT.md`). |
| Phase 7 — Final Acceptance & Hygiene | Pending | Full E2E multi-file/stack live acceptance & repository hygiene. |

---

## 4. Backup & Rollback Strategy

- **Baseline Archive:** `D:\YOK AI\.backups\yok_ai_pre_dual_model_baseline.zip` (`998` files captured prior to any `src/` or `tests/` modification).
- **Pre-Phase Checkpoints:** Before beginning Phase 2 edits, verify backup integrity (`python -m zipfile -t .backups\yok_ai_pre_dual_model_baseline.zip`). Initializing local version control or creating per-phase backup snapshots before major controller refactors ensures instant rollback of `src/`, `tests/`, and `pyproject.toml` to any verified milestone.
- **Full Restore Procedure (Windows PowerShell):**
  ```powershell
  Expand-Archive -Path "D:\YOK AI\.backups\yok_ai_pre_dual_model_baseline.zip" -DestinationPath "D:\YOK AI" -Force
  ```
  Followed by re-running `D:\YOK AI\.venv\Scripts\python.exe -m pytest` to confirm restoration of the exact `672 passed, 3 skipped` baseline.
