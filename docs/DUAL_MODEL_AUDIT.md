# YOK-AI Dual-Model Integration Audit (`D:\YOK AI` vs `D:\YOK-AI-2`)

**Audit Phase:** Phase 1 (Read-only inspection + baseline + documentation only)  
**Target Repository:** `D:\YOK AI` (original YOK-AI)  
**Reference Repository:** `D:\YOK-AI-2` (YOK-AI 2.0, treated strictly read-only)  
**Baseline Backup Archive:** `D:\YOK AI\.backups\yok_ai_pre_dual_model_baseline.zip` (`998` archived entries, `5.076 MB`, `zipfile.testzip()` passed)

---

## 1. Executive Audit Summary

1. **Dual-Model Readiness of Target (`D:\YOK AI`):** Confirmed **zero existing dual-model implementation** in `D:\YOK AI`. Searches across `src/` for `dual`, `planner`, `coder`, `multi_model`, `checkpoint`, `stagnation`, and `resume` match only docstrings in `src/yok_ai/llm/providers/ollama.py` referencing example `qwen2.5-coder` model tags.
2. **Baseline Test Health:** `675 collected` -> **`672 passed, 3 skipped in 32.64s`** (`D:\YOK AI\.venv\Scripts\python.exe -m pytest`). The 3 skipped tests are environment-conditional third-party import tests (`requests`, `numpy`, `fastapi`) in `tests/test_validator.py`.
3. **Baseline Syntax & Lint Health:**
   - AST syntax check (`ast.parse` across all `38` Python files in `src/` and `tests/`): **`0` errors**.
   - No linters (`ruff`, `flake8`, `mypy`, `pylint`, `black`) are installed in `D:\YOK AI\.venv` or system `PATH`.
   - Read-only `ruff check --isolated --no-cache --select E4,E7,E9,F` (executed via the reference virtualenv's `ruff.exe`) reported **`43` warnings**: only **`3`** in `src/` (unused `F401` imports in `src/yok_ai/llm/providers/ollama.py` [x2] and `src/yok_ai/tools/workspace.py` [x1]) and **`40`** in `tests/` (`29` `F401`, `10` `F841`, `1` `E402`). Extended style checks (`UP*`, `E501`, `BLE001`, `I001`, `PIE790`, `S110`, `SIM*`) reported `581` diagnostics (without `E501`) and `1,447` `E501` line-length diagnostics (`pyproject.toml` has no `[tool.ruff]` section).
4. **Core Finding:** `D:\YOK AI` has a cleaner transactional core (`ConversationContext` serialization/replay, Windows Job-Object `RunCommandTool`, transactional tool draining/reconciliation, environment-aware `validator.py`, `FinishTaskTool`) than `D:\YOK-AI-2`, whose monolithic `controller.py` (`4,691` lines) and `prompts.py` contain benchmark-specific hardcoding and experimental 3/4-model/swarm code. Dual-model capabilities should therefore be **selectively adapted** into `D:\YOK AI`'s clean architecture rather than copied wholesale.

---

## 2. Baseline Verification & Environment Inventory

### 2.1 Directory & Runtime Status

| Item | Observed Status |
|---|---|
| `D:\YOK AI` | Exists (`23` Python source files in `src/yok_ai/`, `14` test files in `tests/`, `4` existing files in `docs/`, `921` JSON trace files in `traces/`, plus ad-hoc acceptance directories at root; no `.git` directory) |
| `D:\YOK-AI-2` | Exists (`89` files in `src/`, `81` test files across `unit`/`acceptance`/`integration`, `.git` present; untouched read-only) |
| Target Python Environment | `D:\YOK AI\.venv\Scripts\python.exe` (Python `3.12.10`, `pytest 9.2.0`, `pytest-mock 3.17.0`, `httpx 0.28.1`, `pydantic 2.14.3`, `pydantic-settings 2.16.3`, `click 8.5.1`) |
| Ollama Runtime Status | `ollama.EXE` present on host (`C:\Users\sarav\AppData\Local\Programs\Ollama\ollama.EXE`), HTTP API `http://localhost:11434/api/tags` connection refused (`WinError 10061` — Ollama service not running during Phase 1 audit) |

### 2.2 Baseline Test Suite Breakdown (`D:\YOK AI`)

Executed command: `& "D:\YOK AI\.venv\Scripts\python.exe" -m pytest`  
Result: **`672 passed, 3 skipped in 32.64s`** (`675 collected`)

| Test File | Collected | Passed | Skipped | Notes |
|---|---:|---:|---:|---|
| `tests/test_ollama_provider.py` | 145 | 145 | 0 | HTTPX mocking, health/capability checks, errors |
| `tests/test_agent.py` | 113 | 113 | 0 | ReAct loop, cancellation, reconciliation, finish gating |
| `tests/test_context.py` | 109 | 109 | 0 | Turn alternation, truncation, pruning, `to_dict`/`from_dict` |
| `tests/test_workspace_tools.py` | 77 | 77 | 0 | Workspace tools, Job Object cleanup, `PeekNamedPipe` collectors |
| `tests/test_cli.py` | 60 | 60 | 0 | Click `chat` & `run`, banners, approval prompts |
| `tests/test_llm_types.py` | 42 | 42 | 0 | Pydantic LLM schemas and message validators |
| `tests/test_llm_factory.py` | 29 | 29 | 0 | Provider registry and factory instantiation |
| `tests/test_validator.py` | 26 | 23 | 3 | Skips `requests`, `numpy`, `fastapi` import checks (not installed in `.venv`) |
| `tests/test_tools.py` | 25 | 25 | 0 | `BaseTool`, `ToolRegistry`, `WorkspacePathValidator` |
| `tests/test_chat.py` | 18 | 18 | 0 | Interactive text-only `ChatSession` |
| `tests/test_config.py` | 13 | 13 | 0 | `Settings` (`YOK_` env prefix) & `load_settings()` |
| `tests/test_llm_base.py` | 10 | 10 | 0 | `LLMProvider` ABC contract |
| `tests/test_exceptions.py` | 7 | 7 | 0 | `YokAIError` exception hierarchy |
| `tests/test_tracer.py` | 1 | 1 | 0 | `RunTracer` atomic JSON trace output |
| **Total** | **675** | **672** | **3** | **0 failed** |

### 2.3 Exact Skipped Baseline Cases

- `tests/test_validator.py::test_external_imports_requests_when_installed` (`SKIPPED` — `requests` not installed in `.venv`)
- `tests/test_validator.py::test_external_imports_numpy_when_installed` (`SKIPPED` — `numpy` not installed in `.venv`)
- `tests/test_validator.py::test_external_imports_fastapi_when_installed` (`SKIPPED` — `fastapi` not installed in `.venv`)

---

## 3. Target vs Reference Source Architecture Inspection

### 3.1 Target Project (`D:\YOK AI`) Module Inventory

- **`pyproject.toml` (`51` lines):** Package `yok-ai` (`0.1.0`), `requires-python >= 3.10`, dependencies `httpx`, `pydantic`, `pydantic-settings`, `click`, dev deps `pytest`, `pytest-mock`; script entry `yok = "yok_ai.cli:main"`; `testpaths = ["tests"]`. No `[tool.ruff]` section and no `jsonschema` dependency.
- **`src/yok_ai/config.py` (`131` lines):** `Settings(BaseSettings)` (`env_prefix="YOK_"`). Supports single `model_name="qwen2.5:3b"`, `ollama_base_url`, `request_timeout=120.0`, `max_agent_steps=10`, `shell_timeout=30.0`, `num_ctx=8192`, `temperature=0.1`, `max_tokens=4096`, `max_consecutive_text_replies=2`, `max_finish_rejections=3`, `max_tool_output_chars=10000`, `require_verification=True`, `enable_finish_tool=True`. Missing dual-model settings, planner budgets, stagnation thresholds, checkpoint options, and policy selection.
- **`src/yok_ai/cli.py` (`566` lines):** Click commands `chat` and `run`. Existing `run` flags: `-w/--workspace`, `-m/--model`, `--base-url`, `--max-steps`, `-y/--yes/--auto-approve`, `-s/--system-prompt`, `--require-finish/--no-require-finish`, `--verify/--no-verify`. Contains `DEFAULT_CODING_AGENT_SYSTEM_PROMPT`. Missing `--dual-model`, `--planner-model`, `--coder-model`, `--resume`, and startup architecture/role/policy display.
- **`src/yok_ai/llm/` (`base.py`, `factory.py`, `types.py`, `providers/ollama.py` — `1,338` lines total):**
  - `LLMProvider` ABC + `create_provider` factory + Pydantic `GenerationRequest` / `GenerationResponse` / `Message` / `ToolCall`.
  - **Key Gap:** `GenerationRequest` cannot specify a per-request `model`, JSON `format`/schema, or `think` toggle; `OllamaProvider` binds `self.settings.model_name` on every `/api/chat` call, lacks `<think>` block stripping (`qwen3:4b`), lacks fallback `<tool_call>`/JSON parsing for models when native tool parsing is absent, and does not capture per-call response latency.
- **`src/yok_ai/agent/` (`controller.py`, `context.py`, `tracer.py`, `chat.py` — `2,800` lines total):**
  - **Strong Reusable Core:** `ConversationContext` (`766` lines) enforces turn alternation invariants, tracks `_pending_tool_calls`, bounds tool outputs, and already implements `to_dict()` / `from_dict()` replay validation. `Agent` (`1,694` lines) provides two-pass tool ID normalization, transactional `_drain_unresolved_calls` + `_reconcile_records` + `_finalize_terminal`, `PROTECTED_TOOLS`, and `_verify_completion` (`FinishTaskTool` gating). `RunTracer` (`116` lines) writes atomic JSON run traces.
  - **Key Gaps:** No planner stage, immediate fatal failure on empty/truncated responses, no cyclic/repeated-action stall detection, Python/pytest-biased verification detection, no checkpointing/resume, and no aggregated per-role metrics in `AgentResult`.
- **`src/yok_ai/tools/` & `validator.py` (`2,562` lines total):**
  - `WorkspacePathValidator` enforces root containment, symlink checks (`_is_contained` + ancestor walk), Windows reserved names, ADS `:`, and control chars.
  - `workspace.py` provides `ListDirectoryTool`, `ReadFileTool` (whole file only — no `start_line`/`end_line`), `WriteFileTool` (no pre-commit syntax guard), `CreateDirectoryTool`, `RunCommandTool` (Job-Object cleanup + `PeekNamedPipe` collectors; invokes `powershell.exe -NoProfile -NonInteractive -Command`), and `ValidateProjectTool` (`validator.py`).
  - **Key Gaps:** Missing `EditFileTool` and `SearchFilesTool`; `BaseTool.validate_arguments()` inherits Pydantic's `extra="ignore"` behavior (silently dropping unexpected args rather than rejecting them); no pre-commit AST/JS syntax validation on writes; no command authorization policy layer beyond binary approval callback; Python-only `validator.py`.

### 3.2 Reference Project (`D:\YOK-AI-2`) Architecture Triage

`D:\YOK-AI-2` spans `89` files in `src/` and `81` test files (`64` unit, `15` acceptance, `2` integration). It contains **three overlapping generations** of orchestration:
1. **Relevant Dual-Model + Recovery Core (Target for Selective Adaptation):**
   - `config.py` (`ModelsConfig`, `ExecutionConfig`, `VerificationConfig`), `agent/planner.py` (`TaskPlanner`, `TaskPlan`, `ModuleContract`, `PlanValidationError`, `format_plan_for_coder`), `llm/thinking.py` (`actionable_content`), `llm/ollama.py` (`_extract_fallback_tool_calls`), `llm/registry.py` (`ModelRouter` routing & provider status), `agent/stagnation.py` (`StagnationDetector`, `ActionRecord`, `StagnationReport`), `agent/checkpoint.py` (`TaskCheckpoint`, `CheckpointManager`), `agent/validation.py` + `syntax_repair.py` + `tools/filesystem.py` (`EditFileTool`, `SearchFilesTool`, `_commit_source`, `_javascript_error`), `agent/static_analysis.py` + `dependency_checks.py` (`AssetParser`, JS static checks), `tools/shell.py` (`ScopedCommandAuthorizer`, `InteractiveAuthorizer`, `AllowAllAuthorizer`, `SafeTestCommandAuthorizer`, blocked command checks), `agent/failure.py` + `recovery.py`, and `agent/results.py` (`VerificationEvidence`, `StepDiagnosticRecord`).
2. **Defective / Benchmark-Hardcoded Logic (Do NOT Migrate):**
   - `agent/controller.py` (`4,691` lines) & `agent/interactive.py` (`2,280` lines) embed hardcoded evaluators for specific benchmark scripts (`evaluate_calculator_deliverable`, `evaluate_bmi_deliverable`, `evaluate_grade_manager_deliverable`, etc.) and `prompts.py` includes task-specific hints (`menu.py`, `Option 4`, `Rs.800`).
3. **Out-of-Scope Experimental Subsystems (Explicitly Excluded):**
   - `agent/multi_model.py` (`4,090` lines), `mvp_cli.py`, `tools/mvp.py`, `tools/isolated.py`, `scripts/mvp/Dockerfile`, and `src/yok_ai/multi_agent/` (entire 3-model / 4-model / 6-specialist-role framework).
   - Cloud LLM adapters (`llm/providers/gemini.py`, `llm/providers/openai.py`) unless explicitly requested later; local Ollama inference is the specified target.

---

## 4. Audit of All 8 Known Defects

| # | Known Defect | Status in Target (`D:\YOK AI`) | Findings in Reference (`D:\YOK-AI-2`) | Required Resolution |
|---|---|---|---|---|
| **1** | **Empty model responses** | **Present:** `Agent._validate_response` raises `ModelResponseError` and terminates immediately (`AgentStatus.ERROR`) on empty content without tool calls or `FinishReason.LENGTH`. | `ReActAgent` tracks bounded `empty_response_retries` and injects recovery nudges, distinguishing empty vs truncated responses. | Implement anomaly classification (`empty`, `length_truncated`, `malformed_tool_call`, `conversational`, `provider_error`) and bounded recovery retries with actionable instructions. |
| **2** | **Text-only responses** | **Partial:** `Agent` recovers text-only turns only when `enable_finish_tool=True` (via `max_consecutive_text_replies`); no distinct guidance for partial acknowledgements vs malformed calls. | `ReActAgent` tracks `text_only_retries` and injects directive nudges until retry limit, then terminates cleanly. | Enforce bounded `text_only_retries` with role-aware corrective nudges even when finish tool semantics vary, terminating gracefully cleanly without infinite loops. |
| **3** | **Invalid shell working directory (`Path is not a directory: 'hello.py'`)** | **Partial:** `RunCommandTool.execute` validates `must_be_dir=True` and returns error, while schema docs/argument validation don't reject unexpected extras cleanly and feedback can be clearer. | Reference `RunShellCommandTool` catches non-dir `cwd`, suggests valid workspace dirs, and prevents silent fallback to root on explicit bad `cwd`. | Enforce strict `extra="forbid"` schemas on `RunCommandArgs`, validate `cwd` is an existing directory inside workspace, and return explicit directory-correction guidance with zero silent cwd fallback. |
| **4** | **Technology-aware verification** | **Deficient:** `is_verification_command` and `_verify_completion` heavily favor Python/`pytest`, and `validator.py` returns `structure_type="empty"` (`is_valid=True`) for non-Python workspaces without JS/Node/HTML checks. | `controller.py` checks `package.json`, `filesystem.py` runs `node --check` (`_javascript_error`), `dependency_checks.py` parses HTML `<script>`/`<link>` assets (`AssetParser`), `static_analysis.py` checks JS errors; however `general_verifier.py` and some heuristics remain Python-centric. | Classify project stack from actual workspace files & manifests (`pyproject.toml`, `package.json`, `.js/.mjs/.cjs`, `.html/.css`), never invoke `pytest` on JS-only projects, inspect `package.json` scripts, and only report browser checks if truly executed. |
| **5** | **Stall detection** | **Missing:** Only `max_agent_steps`, `max_consecutive_text_replies`, and `max_finish_rejections` exist; identical failed tool calls or A-B cycles burn all remaining steps. | `StagnationDetector` catches `DUPLICATE_ACTION`, `NOOP_EDIT`, `REPEATED_REJECTED_OPERATION`, `UNCHANGED_TEST_FAILURE`, `CIRCULAR_LOOP`, but `READ_ONLY_TOOLS` omits `search_files`/`validate_project` and couples to Python-specific error text. | Port and clean up `StagnationDetector` with generic error taxonomy, read-without-progress and repeated-verification-without-change detection, and clean `AgentStatus.STALLED` termination report. |
| **6** | **Approval consistency** | **Incomplete:** CLI `--auto-approve` approves `PROTECTED_TOOLS` unconditionally; `RunCommandTool` passes strings to `powershell.exe` without a command deny/policy filter. | `tools/shell.py` adds `AllowAllAuthorizer`, `InteractiveAuthorizer`, `SafeTestCommandAuthorizer`, `ScopedCommandAuthorizer` + blocked substring rules, though interactive CLI auth loop adds complexity in `cli.py`. | Add composable command authorization policy (`interactive` vs `auto-approve` vs `safe-read-only`) paired with non-bypassable dangerous-operation blocks; clarify policy applies to all mutating/shell actions consistently (`edit_file` included). |
| **7** | **Checkpoint and resume** | **Missing:** `ConversationContext.to_dict()`/`from_dict()` exists in memory only; no disk checkpoint or `--resume` CLI option. | `CheckpointManager` (`D:\YOK-AI-2`) persists partial fields to `.yok_ai/checkpoint.json`, **but omits `ConversationContext` messages, model configuration (`planner_model`/`coder_model`/`dual_model`), and exact approval policy**, and `cli.py` still forces positional `task` on `--resume`! | Implement versioned checkpoint persisting `task`, `plan`, workspace path, full `ConversationContext`, model roles, recovery budgets, verification state, and sanitized pending approval; make CLI `task` optional when `--resume` is used and validate checkpoint compatibility before replay. |
| **8** | **Task completion** | **Mostly Implemented:** `FinishTaskTool` + `_verify_completion` rejects unverified claims when `require_verification=True` and honors `--no-verify`. | `ReActAgent` enforces artifact, test, execution, and contract evidence, though entangled with benchmark evaluators. | Combine `FinishTaskTool` gating with tech-aware verification evidence; when `--no-verify` is set, explicitly mark `verified=False` and report `"Verification skipped (--no-verify)"` without claiming verification passed. |

---

## 5. Security Audit & Honest Isolation Boundaries

1. **Application-Level Containment vs OS Sandboxing (Critical Distinction):**
   - `D:\YOK AI` implements **application-level workspace validation** (`WorkspacePathValidator`), process-tree termination (`JobObject`), and bounded output capture (`_BoundedStreamCollector`). It does **not** run inside an OS sandbox, Docker container, AppContainer, seccomp profile, or chroot.
   - Because `RunCommandTool` spawns `powershell.exe -NoProfile -NonInteractive -Command`, a permitted shell command can execute PowerShell cmdlets that reference arbitrary host paths unless constrained by OS virtualization. Documentation, startup banners, and summaries must state explicitly that `D:\YOK AI` enforces **application-level workspace and command restrictions**, not OS/container sandboxing.
2. **Symlink & Windows Junction / Reparse Point Escapes:**
   - `WorkspacePathValidator` resolves paths and checks ancestor symlinks, which handles standard symlinks well, but Windows directory junctions (`FILE_ATTRIBUTE_REPARSE_POINT`) can require explicit realpath containment re-checks across every ancestor component and post-open verification before read/write mutations.
3. **Auto-Approve Bypass Risk:**
   - Enabling `--auto-approve` (`-y`) must suppress interactive human confirmation prompts **only** for ordinary permitted operations; it must **never** weaken `WorkspacePathValidator`, dangerous shell blocklists (e.g., destructive system commands, recursive outside-workspace operations, shell chaining bypasses), or disallowed planner actions.
4. **Unexpected Tool Arguments (`extra="ignore"` vs `"forbid"`):**
   - Currently `BaseTool.validate_arguments()` validates Pydantic schemas where defaults allow extra unexpected arguments to be silently dropped rather than returning structured `ToolArgumentError` feedback to the model. Tightening schemas with `extra="forbid"` prevents silent misexecution (especially important for smaller local coder models).
5. **Untrusted Planner / Workspace Input (Prompt Injection):**
   - In dual-model mode, planner output and workspace file contents are untrusted data. Restricting `qwen3:4b` to zero mutating tools (`tools=[]`) and framing the validated `TaskPlan` as advisory keeps the coder anchored to the authoritative user request.
6. **Trace & Log Secret Hygiene:**
   - `RunTracer` stores full request/response JSON in `traces/*.json` without secret scrubbing. Adding credential pattern redaction before trace/checkpoint persistence reduces secret leakage risk.

---

## 6. Feature Migration Matrix

| Feature | Reference Source Module (`D:\YOK-AI-2`) | Target Module (`D:\YOK AI`) | Dependencies | Current Status in `D:\YOK AI` | Known Defects in Reference | Proposed Changes |
|---|---|---|---|---|---|---|
| **Dual-model configuration & CLI flags** | `config.py`, `cli.py` | `src/yok_ai/config.py`, `src/yok_ai/cli.py` | `pydantic-settings`, `click` | Missing (`model_name="qwen2.5:3b"` only) | `cli.py` requires positional `task` even on `--resume`; TOML/role matrix mixes 6-agent experimental configs | Add `dual_model`, `planner_model="qwen3:4b"`, `coder_model="qwen2.5-coder:7b"`, recovery/stagnation/checkpoint settings; add `--dual-model`, `--planner-model`, `--coder-model`, `--resume` (optional `task`), startup role/policy banner |
| **Per-request model routing & fail-closed checks** | `llm/registry.py`, `llm/schemas.py` | `src/yok_ai/llm/types.py`, `src/yok_ai/llm/router.py` | `httpx`, `pydantic` | Missing (`OllamaProvider` binds single `settings.model_name`) | `ModelRouter` contains cloud-provider quota logic unneeded for local Ollama; `multi_model.py` mixes 4-role routing | Extend `GenerationRequest` with `model`, `response_format`, `think`; add `ModelRoleRouter` to verify configured models upfront via `/api/tags` and forbid silent fallback |
| **Ollama fallback tool parsing, `<think>` stripping & latency** | `llm/ollama.py`, `llm/thinking.py`, `llm/exceptions.py` | `src/yok_ai/llm/providers/ollama.py`, `src/yok_ai/llm/thinking.py` | `httpx`, `json`, `re`, `time` | Partial (native `tool_calls` only; no `<think>` parser; no latency tracking) | None major in `thinking.py`; `ollama.py` fallback parser needs strict unit tests against false-positive code blocks | Port `<think>` stripper (fail closed on unterminated tags), fallback `<tool_call>`/JSON extraction when native `tool_calls` absent, structured `format` support, and `latency_seconds` timing |
| **Structured planning (`TaskPlanner`)** | `agent/planner.py` | `src/yok_ai/agent/planner.py` | `llm`, `pydantic`, `tools` (read-only tree summary) | Missing | Imports `KNOWN_FILE_EXTENSIONS` from `tools/filesystem.py`; `PROMPTS` contains minor task examples; skips pre-supplied context summary | Implement `TaskPlanner` (`qwen3:4b`, `tools=[]`, `TaskPlan` + `ModuleContract` Pydantic validation, retry budget, advisory coder formatting); keep planner purely read-only |
| **Role-specific coding prompts** | `agent/prompts.py` | `src/yok_ai/agent/prompts.py` | `tools/registry.py` | Partial (`DEFAULT_CODING_AGENT_SYSTEM_PROMPT` in `cli.py`) | Hardcodes benchmark examples (`menu.py`, `Option 4`, `Rs.800`) and excess prompt bloat | Move prompt assembly to `agent/prompts.py`, derive tool rules from actually registered tools, remove benchmark bias, inject advisory plan cleanly |
| **Surgical file editing & workspace search tools** | `tools/filesystem.py` (`EditFileTool`, `SearchFilesTool`, `ReadFileTool` ranges) | `src/yok_ai/tools/workspace.py` | `WorkspacePathValidator` | Missing (`edit_file`, `search_files`, line-ranged `read_file` absent) | `EditFileTool` ties syntax errors loosely to `_commit_source`; `SearchFilesTool` skips ignore checks on some root files unless filtered | Add `EditFileTool`, `SearchFilesTool`, and `start_line`/`end_line` to `ReadFileTool`; apply `extra="forbid"` to all `BaseTool` arg schemas; add atomic pre-commit AST/JS validation on `.py`/`.js` writes/edits |
| **Shell cwd validation & command policy** | `tools/shell.py`, `tools/sandbox.py` | `src/yok_ai/tools/security.py`, `src/yok_ai/tools/workspace.py`, `src/yok_ai/tools/policy.py` | Windows Job Object + `WorkspacePathValidator` | Partial (`RunCommandTool` checks `must_be_dir=True`, but no command blocklist or policy abstraction; symlink check only) | Reference couples CLI interactive broker directly into `cli.py` and overloads `AllowAllAuthorizer` without dangerous-command filter | Strengthen junction/reparse-point validation, forbid extra tool args, split `ApprovalPolicy` (`interactive` / `auto_approve`) + non-bypassable blocked commands, never silently substitute bad `cwd` |
| **Empty, truncated & text-only response recovery** | `agent/controller.py` | `src/yok_ai/agent/controller.py`, `src/yok_ai/agent/recovery.py` | `llm/types.py`, `agent/context.py` | Deficient (aborts immediately on empty/truncated response; text recovery tied to `finish_task`) | Inline `ReActAgent` recovery counters live in 4,691-line monolith mixed with domain evaluators | Extract clean anomaly classifier (`empty`, `length`, `malformed_tool_call`, `text_only`) and bounded retry nudges preserving `ConversationContext` pairing invariants |
| **Repeated-action & cyclic stall detection** | `agent/stagnation.py`, `agent/failure.py` | `src/yok_ai/agent/stagnation.py`, `src/yok_ai/agent/failure.py` | `agent/controller.py` | Missing | `READ_ONLY_TOOLS` misses `search_files`/`validate_project`; couples to Python-only test/production phrases | Adapt `StagnationDetector` + generic `FailureCategory`; detect duplicate calls, no-op edits, A-B circular loops, repeated failed commands, and unchanged verification failures; exit as `AgentStatus.STALLED` |
| **Technology-aware project verification** | `agent/static_analysis.py`, `agent/dependency_checks.py`, `tools/filesystem.py` (`_javascript_error`) | `src/yok_ai/validator.py`, `src/yok_ai/verifier/` | `ast`, `json`, `html.parser`, optional `node`/`pytest` | Partial (`validator.py` Python-only; `is_verification_command` pytest-biased) | Reference `controller.py` & `general_verifier.py` mix hardcoded benchmark evaluators & Python-only assumptions | Build generic stack detector (`python`, `javascript`, `node`, `web_static`, `mixed`), inspect `package.json`, run `node --check` only when Node exists (explicit status if missing), HTML asset/script checks, never run `pytest` on JS-only projects |
| **Evidence-based completion gating (`--verify`/`--no-verify`)** | `agent/controller.py`, `agent/results.py` | `src/yok_ai/agent/controller.py`, `src/yok_ai/tools/finish.py` | `FinishTaskTool`, verifier | Implemented for Python (`_verify_completion`) | Over-coupled to `interactive.py` benchmark coverage verifiers | Unify `FinishTaskTool` verification against tech-aware verifier evidence + required artifact checks; cleanly mark `--no-verify` runs as `"Not independently verified"` |
| **Checkpoint & `--resume` engine** | `agent/checkpoint.py`, `cli.py` | `src/yok_ai/agent/checkpoint.py`, `src/yok_ai/agent/controller.py`, `src/yok_ai/cli.py` | `ConversationContext.to_dict`/`from_dict`, `pydantic` | Missing | Omits `ConversationContext` history, model config (`dual_model`, `planner_model`, `coder_model`), approval policy; CLI forces user to re-type task | Persist full versioned `TaskCheckpoint` including `ConversationContext`, model roles, workspace, plan, step/recovery state, and pending approval; make `task` optional on `--resume` and validate compatibility & re-check authorization |
| **Observability, metrics & execution traces** | `agent/results.py`, `multi_agent/audit.py` (schema ideas only) | `src/yok_ai/agent/metrics.py`, `src/yok_ai/agent/tracer.py`, `src/yok_ai/cli.py` | `RunTracer`, `AgentResult` | Partial (`RunTracer` logs raw JSON per step; `AgentResult` lacks per-role/latency/recovery metrics) | Reference lacks per-role wall-clock latency aggregation and mixes experimental diagnostic records | Add `RunMetrics` capturing per-role invocations, tokens, response latency, tool pass/fail/denied, steps, recovery attempts, verification results, duration, final status; redact secrets; never fabricate scores |
| **Experimental multi-agent / 3-4 model / Studio UI** | `multi_agent/`, `agent/multi_model.py`, `mvp_cli.py`, `tools/mvp.py`, `tools/isolated.py` | *(Excluded)* | — | Not present | Out of scope experimental frameworks and 4-role orchestrators | **Do not migrate.** Explicitly excluded per Phase 1 specification. |

---

## 7. Audit Conclusions

`D:\YOK AI` provides a reliable foundational kernel (`ConversationContext`, `BaseTool`, Job-Object `RunCommandTool`, `WorkspacePathValidator`, `FinishTaskTool`, and environment-aware `validator.py`). Closing the `8` known defects and delivering full dual-model (`qwen3:4b` + `qwen2.5-coder:7b`) + single-model (`qwen2.5:3b`) capability requires **incremental integration across Phases 2–7**, avoiding reference benchmark bloat and maintaining honest security and metric boundaries.
