# YOK-AI Target Dual-Model Architecture

**Target Project:** `D:\YOK AI`  
**Inference Backend:** Local Ollama REST API (`/api/tags`, `/api/show`, `/api/chat`)  
**Scope:** Production dual-model (`qwen3:4b` + `qwen2.5-coder:7b`) and single-model (`qwen2.5:3b`) autonomous coding agent architecture (excluding 3-model/4-model experimental pipelines, multi-agent swarms, cloud providers, and UI layers).  
**Implementation Status:** Phases 1–5 (Audit, Dual-Model Foundation, Hardened Tool Engine & Policy, Recovery/Stagnation Engine, Technology-Aware Verifier & Checkpointing/`--resume`) **Completed**; Phases 6–7 **Pending**.

---

## 1. Architectural Principles

1. **Preserve Core Invariants of `D:\YOK AI`:** Maintain `ConversationContext` strict turn-alternation & `to_dict()`/`from_dict()` replay validation, transactional tool draining/reconciliation (`_drain_unresolved_calls`, `_reconcile_records`, `_finalize_terminal`), `WorkspacePathValidator`, Job-Object `RunCommandTool`, and explicit `FinishTaskTool` completion gating.
2. **Role Separation Without Tool Privilege Escalation:**
   - **Planner Role (`qwen3:4b`):** Pure analytical planning (`tools=[]`, read-only context supplied by controller). Cannot invoke `write_file`, `edit_file`, `create_directory`, or `run_command`.
   - **Coder Role (`qwen2.5-coder:7b`):** Autonomous ReAct implementation agent with access to registered workspace tools (`list_directory`, `read_file`, `search_files`, `write_file`, `edit_file`, `create_directory`, `run_command`, `validate_project`, `finish_task`).
   - **Single-Model Mode (`qwen2.5:3b`):** Direct ReAct execution using existing `Agent` loop enhanced with recovery, stagnation, tech-aware verification, metrics, and checkpointing.
3. **Authoritative User Intent:** Planner output is validated against `TaskPlan` and delivered to the coder as **advisory guidance**. The original user task remains authoritative.
4. **Fail-Closed Model Integrity:** Pre-flight health check verifies the active model(s) on Ollama before execution. The router **never silently switches models** when a configured model fails, errors, or is missing.
5. **Honest Security & Telemetry:** Distinguish application-level workspace restrictions from OS/container isolation; record only directly measured runtime metrics without fabricated scores.

---

## 2. High-Level Dual-Model Execution Pipeline

```text
+-------------------------------------------------------------------------+
| CLI Entry (`yok run [TASK] --dual-model / --resume / ...`)              |
|  - Loads Settings (`YOK_*`) + CLI overrides                              |
|  - Displays Architecture, Active Models, Workspace, Limits, Policy      |
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| Pre-Flight Checks & Checkpoint Restoration                              |
|  - If `--resume`: load `.yok_ai/checkpoint.json`, validate schema/model/|
|    workspace compatibility; restore context, plan & pending approval     |
|  - Verify Ollama reachability & exact configured model(s) installed      |
|    (No silent model fallback)                                            |
+------------------------------------+------------------------------------+
                                     |
           +-------------------------+-------------------------+
           | dual_model == True & no active plan yet           | single_model == True
           v                                                   |
+-----------------------------------------------------+        |
| PLANNER PHASE (`qwen3:4b`, tools=[])                |        |
|  - Input: Original task + bounded workspace tree/   |        |
|    manifest summary (read-only snapshot)            |        |
|  - JSON Schema (`TaskPlan`) + `<think>` stripping   |        |
|  - Validation + bounded corrective retries          |        |
+--------------------------+--------------------------+        |
                           | Advisory TaskPlan                 |
                           v                                   v
+-------------------------------------------------------------------------+
| CODER REACT LOOP (`qwen2.5-coder:7b` or single `qwen2.5:3b`)            |
|  - System prompt (role rules from registered tools)                     |
|  - Authoritative User Task + Advisory TaskPlan (when dual-model)        |
|  - Loop up to `max_agent_steps`:                                        |
|      1. `ModelRoleRouter` -> `OllamaProvider.generate(model=...)`       |
|         - Measures latency, extracts native OR fallback `<tool_call>`   |
|      2. Response Classifier & Bounded Recovery:                         |
|         - Empty / Length / Malformed tool call / Conversational text    |
|      3. Tool Validation (`extra="forbid"`) & `ApprovalPolicy` Gate       |
|         - Path containment + junction check + dangerous command block   |
|         - Pre-commit syntax validation on `.py`/`.js` writes & edits    |
|      4. `StagnationDetector` checks duplicate/no-op/cycles/no-progress  |
|      5. Save Checkpoint after turn updates                              |
|      6. `finish_task` -> Technology-Aware Verifier (`--verify`/`--no-verify`)
+------------------------------------+------------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| Completion, Verification Summary & Observability                        |
|  - Finalize `AgentResult` + `RunMetrics` (per-role calls, tokens,       |
|    latency, tool counts, recoveries, verification outcome, duration)    |
|  - Save secret-redacted `traces/run_*.json`                             |
+-------------------------------------------------------------------------+
```

---

## 3. Subsystem Specifications

### 3.1 Configuration (`src/yok_ai/config.py`) — *Implemented in Phase 2*

`Settings(BaseSettings)` (`env_prefix="YOK_"`) preserves all single-model defaults while adding explicit dual-model configuration and precedence (`CLI / kwargs > YOK_* env > .env > optional TOML/JSON config_file > defaults`):

| Setting | Type / Default | Purpose |
|---|---|---|
| `model_name` | `str = "qwen2.5:3b"` | Default model in single-model mode |
| `dual_model` | `bool = False` | Enables Planner -> Coder pipeline |
| `planner_model` | `str = "qwen3:4b"` | Model routed for planning phase |
| `coder_model` | `str = "qwen2.5-coder:7b"` | Model routed for coding ReAct phase |
| `planner_timeout` | `Optional[float] = None` | Optional planner request timeout (falls back to `request_timeout=120.0`) |
| `planner_temperature` | `float = 0.0` | Sampling temperature for `PLANNER` role |
| `coder_temperature` | `Optional[float] = None` | Optional coder temperature (defaults to `temperature=0.1`) |
| `planner_max_tokens` | `int = 1536` | Output token budget for structured planning |
| `coder_max_tokens` | `Optional[int] = None` | Optional coder token budget (defaults to `max_tokens=4096`) |
| `planner_max_retries` | `int = 3` | Bounded retries for malformed/invalid planner outputs |
| `planner_max_steps` | `int = 15` | Maximum steps permitted in a validated `TaskPlan` |
| `planner_thinking` | `Optional[bool] = False` | Thinking setting applied only when planner model supports thinking |
| `coder_thinking` | `Optional[bool] = None` | Optional thinking toggle for `CODER` role |
| `single_thinking` | `Optional[bool] = None` | Optional thinking toggle for `SINGLE` role |
| `model_thinking` | `Dict[str, bool] = {}` | Optional per-model thinking overrides keyed by model name |
| `config_file` | `Optional[Path] = None` | Optional `.toml`/`.json` config path |

*(Phase 3–5 additions scheduled later: `max_empty_responses`, `max_stagnation_repeats`, `checkpoint_dir`, `enable_checkpointing`.)*

---

### 3.2 LLM Request/Response Extensions, Router & Ollama Adapter (`src/yok_ai/llm/`) — *Implemented in Phase 2*

1. **`types.py` Extensions:**
   - `GenerationRequest`: optional `model: Optional[str]`, `response_format: Optional[Union[str, Dict[str, Any]]]`, `think: Optional[bool]`, and `timeout: Optional[float]`.
   - `TokenUsage`: retains zero defaults on `prompt_tokens`/`completion_tokens`/`total_tokens` for compatibility while exposing `prompt_tokens_reported` and `completion_tokens_reported` (`None` when omitted by server — never fabricated).
   - `GenerationResponse`: exposes `model`, `thinking`, `latency_seconds` (monotonic `perf_counter()`), `metadata` (actual keys reported by server), and `tool_call_source` (`"native"`, `"fallback"`, `"none"`).
2. **`thinking.py` Reasoning Separation:**
   - `separate_thinking(content, raw_thinking)` and `strip_thinking(content)` extract both native Ollama `message.thinking` and leading `<think>`/`<thinking>` XML blocks while failing closed (`ModelResponseError`) on unterminated or interleaved tags. Tool-like tags inside reasoning blocks are never treated as executable tool calls.
3. **`OllamaProvider` Updates (`llm/providers/ollama.py`):**
   - Resolves per-request `request.model` or falls back to `settings.model_name`.
   - Passes Ollama `format` when specified and passes `think` **only** when non-`None` and supported by the target model (`supports_thinking_parameter` via `/api/show` cache or known thinking families like `qwen3`; omitted for `qwen2.5` / non-thinking models).
   - Measures request latency with `time.perf_counter()`.
   - Parses native `tool_calls` first (`tool_call_source="native"`). When absent AND registered tools exist on the request (`allowed_tool_names`), `extract_fallback_tool_calls` conservatively extracts `<tool_call>{...}</tool_call>`, ` ```tool_call ... ``` `, or standalone JSON payloads referencing registered tools, never promoting Markdown examples or arbitrary JSON.
   - `check_health(model_name=...)`, `check_generation(model_name=...)`, and `get_capabilities(model_name=...)` accept optional per-model checks.
4. **`ModelRoleRouter` (`llm/router.py`):**
   - Defines explicit `ModelRole` values (`SINGLE`, `PLANNER`, `CODER`) and `RoleGenerationConfig`.
   - Shares the injected `LLMProvider` instance without duplicating HTTP clients.
   - Validates active role model availability upfront (`validate_models`), forbids silent model fallback, rejects conflicting request model overrides, and ensures `PLANNER` requests never expose or dispatch tools.

---

### 3.3 Planner Engine (`src/yok_ai/agent/planner.py`) — *Implemented in Phase 2*

1. **Pydantic Schemas (`ModuleContract`, `TaskPlan`, `PlanningResult`):**
   - `objective`: non-empty goal summary
   - `requirements`: explicit user requirements
   - `constraints`: technical/workspace constraints
   - `steps`: ordered bounded steps (`1 <= len <= planner_max_steps`)
   - `expected_deliverables`: relative deliverable paths (validated against traversal escapes)
   - `step_dependencies`: optional ordering dependencies
   - `verification_strategy`: suggested verification steps
   - `module_contracts`: optional `ModuleContract(file, responsibility, exports, dependencies)`
   - `required_directories`: directory-only paths (file extensions filtered automatically)
2. **Read-Only Planner Isolation:**
   - `collect_read_only_workspace_context()` inspects directories and bounded manifest snippets (`pyproject.toml`, `package.json`, `requirements.txt`, `README.md`) via `WorkspacePathValidator`, strictly delimited as untrusted data. No shell commands or mutations occur.
   - `TaskPlanner.plan_with_metadata()` sends `tools=None` and `response_format=TaskPlan.model_json_schema()` via `ModelRole.PLANNER`, retrying malformed/empty/schema-invalid plans up to `planner_max_retries` (never retrying connection or missing-model failures) and failing cleanly with `PlanValidationError`.
3. **Authoritative Prompt Composition (`src/yok_ai/agent/prompts.py`):**
   - `PLANNER_SYSTEM_PROMPT`, `DEFAULT_CODING_AGENT_SYSTEM_PROMPT`, `DUAL_MODEL_CODER_GUIDANCE`, `format_plan_for_coder`, and `build_coder_task_prompt` preserve the authoritative user prompt above the advisory plan while avoiding benchmark-specific examples.

---

### 3.4 Tool Engine & Security Architecture (`src/yok_ai/tools/`) — **Implemented (Phase 3)**

1. **Strict Schema Enforcement & Structured Results (`base.py`, `results.py`, `registry.py`):**
   - Every built-in Pydantic `args_schema` (`ListDirectoryArgs`, `ReadFileArgs`, `WriteFileArgs`, `EditFileArgs`, `SearchFilesArgs`, `RunCommandArgs`, `CreateDirectoryArgs`, `ValidateProjectArgs`, `FinishTaskArgs`) configures `model_config = ConfigDict(extra="forbid")`, surfacing allowed and required parameters in `ToolArgumentError` for both native and fallback tool calls.
   - `ToolRegistry` exposes `execute(...) -> str` cleanly alongside `last_result` and `execute_structured(...) -> ToolExecutionOutcome` (`tool_name`, `success`, `error_category`, `error_message`, `path`, `approval_decision`, `exit_code`, `duration_seconds`, `truncated`, `syntax_status`).
2. **New & Enhanced Workspace Tools (`workspace.py`, `syntax.py`):**
   - **`ReadFileTool`:** Adds optional 1-based inclusive `start_line`/`end_line`, `include_line_numbers`, and `max_output_chars` while returning exact decoded strings when range/line-number options are omitted.
   - **`EditFileTool`:** Deterministic exact-match replacement (`path`, `old_text`, `new_text`, `replace_all=False`, optional `start_line`/`end_line`, optional `validate_syntax`), rejecting missing targets, identical edits, binaries, ambiguous matches (reporting exact matching line numbers), and syntax errors before atomic `temp + os.fsync() + os.replace()`.
   - **`SearchFilesTool`:** Bounded text/regex search (`pattern`, `path="."`, `file_glob`, `regex=False`, `case_sensitive=False`, `max_results=50`) enforcing glob traversal safety, ReDoS nested-quantifier limits, symlink/reparse skipping, binary skips, and ignored directories (`.venv`, `.git`, `node_modules`, `traces`, `.backups`, `.yok_ai`).
   - **Configurable Pre-Commit Syntax Validation (`syntax.py`, `Settings.enable_syntax_validation`):**
     - Validates `.py` via `ast.parse()` and `.js`/`.mjs`/`.cjs` via `node --check` honoring `.mjs`/`.cjs` extensions and nearest `package.json` `"type"` cleanly inside a stripped-env temp directory with bounded timeout. Reports `SyntaxStatus.UNAVAILABLE` if Node is missing and honors explicit opt-out (`validate_syntax=False` / config).
   - **`RunCommandTool` Working Directory & Execution Integrity:**
     - Uses direct argument-vector execution (`shell=False`) for safe unqualified executables (`python`, `pytest`, `node`, `git`) without shell metacharacters, preserving Windows Job Object cleanup and `_BoundedStreamCollector`.
     - Explicit file-as-`cwd` errors include `"Path is not a directory"` plus a suggested valid directory (`cwd='.'`) without silent fallback.
3. **Security Hardening & Composable Authorization (`security.py`, `policy.py`):**
   - **Windows & Path Containment Hardening (`WorkspacePathValidator`):** Rejects UNC shares, Windows device namespaces (`\\.\`, `\\?\`), drive-relative paths (`C:file.txt`), ADS colons, reserved DOS device names, and intermediate/terminal escaping symlinks or Windows junctions/reparse points (`is_reparse_point` checking `FILE_ATTRIBUTE_REPARSE_POINT`).
   - **Composable Authorization Policy (`ApprovalPolicy`):** Classifies `ALLOW`, `REQUIRE_APPROVAL`, and non-bypassable `DENY` across `READ_ONLY`, `VALIDATION`, `COMPLETION`, `MUTATING`, and `SHELL_EXECUTION` risk classes (`Agent.PROTECTED_TOOLS = {"write_file", "edit_file", "run_command", "create_directory"}`). Neither `--auto-approve` nor interactive confirmation can override `DENY`.
   - **Explicit Boundary:** Architecture docs, CLI banner, and security docstrings state plainly that YOK AI uses **application-level workspace and command restrictions**, not OS/container sandboxing.

---

### 3.5 Autonomous Recovery & Stall Detection Engine (`src/yok_ai/agent/`) — **Implemented (Phase 4)**

1. **Response Anomaly Classifier & Bounded Recovery (`recovery.py`, `context.py`):**
   - Classifies `EMPTY_RESPONSE`, `TRUNCATED_LENGTH`, `MALFORMED_TOOL_CALL`, `TEXT_ONLY`, `PROVIDER_FAILURE`, `TOOL_ARGUMENT_ERROR`, `TOOL_EXECUTION_ERROR`, `SYNTAX_ERROR`, `AMBIGUOUS_EDIT`, `VERIFICATION_FAILURE`, and `POLICY_DENIED` with explicit `RecoveryDisposition` (`RETRYABLE`, `REQUIRES_CHANGED_ACTION`, `REQUIRES_USER_INTERVENTION`, `NON_RETRYABLE`, `SECURITY_DENIED`).
   - Enforces per-anomaly limits (`max_empty_response_retries=2`, `max_truncated_response_retries=2`, `max_malformed_response_retries=2`, `max_consecutive_text_replies=2`, `max_stagnation_interventions=2`, `max_transient_provider_retries=1`) AND cumulative `max_total_recovery_attempts=8` via `RecoveryBudgetTracker`.
   - Uses `ConversationContext.to_recovery_generation_request(...)` for ephemeral response-retry directives without polluting committed `ConversationContext` messages, executing truncated tool calls, or inserting fake `Role.TOOL` messages.
   - `enable_planner_replanning=False` keeps recovery coder-driven by default while optionally supporting bounded read-only replanning (`tools=None`).
2. **Stagnation Detector & Bounded Progress (`stagnation.py`):**
   - Tracks `ActionSignatureRecord` using canonical JSON argument normalization (`canonicalize_arguments`) and single-path bounded SHA-256 `FileFingerprint` checks (skipping reparse points/junctions via `is_reparse_point`).
   - `READ_ONLY_TOOLS = frozenset({"read_file", "list_directory", "search_files", "validate_project"})`.
   - Detects `duplicate_action`, `repeated_failure`, `noop_edit`, `circular_loop` (2- and 3-step cycles), `read_without_progress`, `unchanged_verification_failure`, and `repeated_finish_rejection`, ignoring distinct meaningful inspections and resetting local streaks cleanly only upon measurable progress (without resetting cumulative recovery totals).
   - Injects structured intervention directives via `build_stagnation_intervention_directive`; exhaustion terminates with `AgentStatus.STALLED` and an 8-field `stagnation_summary` recorded in `AgentResult`, `RunTracer`, and CLI output.

---

### 3.6 Technology-Aware Verifier & Completion Gating (`src/yok_ai/verifier/`, `controller.py`) — *(Implemented in Phase 5)*

1. **Project Stack Detection (`detect_project_technology(workspace_root)`):**
   - Scans workspace files (excluding `.venv`, `.git`, `node_modules`, `.yok_ai`, `__pycache__`, caches, and unsafe symlinks/reparse junctions) + manifests (`pyproject.toml`, `setup.py`, `requirements*.txt`, `package.json`).
   - Classifies stack as `python`, `javascript`, `node`, `web_static`, `mixed`, `empty`, or `unknown`.
2. **Stack-Appropriate Verification Rules (`build_verification_plan`):**
   - **Python:** Runs `validator.validate_project()`; requires executed pytest exit code `0` (`py_pytest`) when tests exist (rejecting exit code `5` empty collection and `UNAVAILABLE` runtime), or clean syntax/execution evidence (`py_execution`) for script-only projects.
   - **JavaScript / Node.js:** **Never auto-runs or demands `pytest`.** Inspects `package.json` cleanly via `inspect_package_json` (filtering npm's placeholder `no test specified && exit 1`), probes `node`, and runs `node --check` cleanly (reporting `UNAVAILABLE` rather than `PASSED` when missing).
   - **HTML / CSS / JS Static Apps:** Parses HTML (`HTMLParser`) to verify referenced local `<script src>` / `<link href>` targets exist cleanly, tolerates external URLs, runs `node --check` on scripts, checks static inline handler/ID diagnostics, and keeps optional headless browser execution disabled by default (`PARTIALLY_VERIFIED` without over-claiming browser DOM execution).
3. **Controller Evidence Authority & Modes (`VerificationEvidenceRegistry` + `finish_task`):**
   - With `require_verification=True` (`--verify`, default): `_evaluate_completion_v2` relies on controller/tool-engine evidence records rather than requiring duplicate model-supplied `verification_evidence`, rejects missing/stale verification after latest file mutation (bounded SHA-256 fingerprint comparison), and enforces `max_finish_rejections`.
   - With `require_verification=False` (`--no-verify`): permits completion once known static/command errors are resolved, strictly setting `AgentResult.verified = False` (`overall_verification_status="unverified"`).

---

### 3.7 Checkpoint & Resume Architecture (`src/yok_ai/agent/checkpoint.py`) — *(Implemented in Phase 5)*

1. **Checkpoint File:** `<workspace>/.yok_ai/checkpoint.json` (atomic sibling staging + `fsync()` + `os.replace()`, protected against reparse/symlink traversal).
2. **Schema (`TaskCheckpoint`, `schema_version: int = 1`):**
   - `run_id`, `schema_version`, `created_at`, `updated_at`, canonical `workspace_root`, authoritative `original_task`, `architecture`, model config, serialized `execution_config` (`max_agent_steps`, `require_verification`, etc.), serialized `task_plan`, `current_step`, `tool_executions`, `verification_plan`, `verification_evidence`, `pending_operation`, `recovery_tracker_state`, `stagnation_state`, `model_invocations`, sanitized `provider_config`, and `context` (`ConversationContext.to_dict()` / `from_dict()`).
3. **Resume Behavior & Safety (`CheckpointManager` + CLI `--resume`):**
   - CLI `yok run --resume` forbids supplying positional `TASK` (authoritative task comes from checkpoint) and validates schema version, canonical `workspace_root`, model/architecture conflicts, completed-checkpoint exclusion, and explicit `--extend-budget` (`--max-steps`, `--extra-retries`) rules for `STALLED` / `MAX_STEPS_EXCEEDED` runs without zeroing cumulative recovery totals.
   - Re-evaluates `awaiting_approval` operations against current `ApprovalPolicy` (`DENY` stays blocked even with `--auto-approve`) and strict `Tool.validate_arguments()`, inspects `uncertain_interrupted` mutating calls on disk rather than blindly re-executing, prevents replay of already-completed tool IDs, and flags external workspace changes as stale before execution resumes.

---

### 3.8 Observability, Metrics & CLI (`src/yok_ai/metrics/`, `tracer.py`, `cli.py`) — *(Implemented in Phase 6)*

1. **Modular Telemetry Package ([`src/yok_ai/metrics/`](file:///D:/YOK%20AI/src/yok_ai/metrics/__init__.py)):**
   - [`TelemetryCollector`](file:///D:/YOK%20AI/src/yok_ai/metrics/collector.py) tracks per-role invocations (`"planner"`, `"coder"`, `"single"`), Ollama nanosecond-to-seconds timing (`ProviderTimingMetadata`), strict reported tokens without fabrication (`None` -> `N/A`), inclusive R-7 latency percentiles (`min`, `max`, `mean`, `median`, `p95`), throughput (`eval_tokens / eval_duration_seconds`), per-tool lifecycle & rate denominators, attributed recovery episodes, stagnation counts, verification & filesystem baseline diffs, checkpoint persistence stats, and active execution vs logical wall-clock time across interruptions/resumes.
   - `AgentResult` includes `metrics` (`RunMetrics` schema v1 dict), `metrics_path`, `trace_path`, `plan`, `verified`, `verification_summary`, and `checkpoint_path`.
   - `TaskCheckpoint` stores optional redacted `metrics_state` (`schema_version = 1`), preserving full backward compatibility with Phase 5 checkpoints (`from_phase5_checkpoint`).
   - Recursive deep-copy redaction (`redact_payload`, `redact_text`) sanitizes API keys, bearer headers, URLs with secrets, PEM keys, and env assignments across traces, JSONL events, exported metrics JSON, checkpoints, and CLI outputs without mutating live `ConversationContext` or tool arguments.
2. **`RunTracer` (`trace_schema_version = 2`) & Verbosity Modes:**
   - Supports `--trace-level off | metadata (default) | debug-redacted` (`TraceVerbosity`), byte-capped trace persistence (`max_trace_bytes`), live `.events.jsonl` streaming (`ExecutionEvent` schema v1), and non-blocking `trace_write_failures` reporting.
3. **CLI Startup, Telemetry Reporting & History (`yok run`, `yok metrics`):**
   - `yok run` adds `--metrics / --no-metrics`, `--metrics-json PATH`, `--overwrite-metrics`, `--metrics-detail`, and `--trace-level LEVEL` (`off | metadata | debug-redacted`), upholding verification, policy, and checkpointing even under `--metrics=False`.
   - `yok metrics list | show | compare` provides historical run inspection and comparative deltas with explicit compatibility warnings and non-statistical caveats.
