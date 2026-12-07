# YOK-AI Phase 2 Implementation Report — Dual-Model Foundation & Model Orchestration

**Target Repository:** `D:\YOK AI`  
**Reference Repository (Read-Only):** `D:\YOK-AI-2`  
**Phase Scope:** Dual-model configuration, LLM request/response extensions, `<think>` separation, Ollama fallback parsing & latency measurement, fail-closed `ModelRoleRouter`, read-only `TaskPlanner`, role-specific prompts, `Agent` controller integration, CLI flags/banner, unit/integration tests, and live smoke checks.  
**Phase Status:** Completed and verified (`716 passed, 3 skipped`).

---

## 1. Architecture Implemented

YOK AI now supports two clean, fail-closed execution modes sharing one ReAct loop (`Agent`), one `ConversationContext`, and one shared `LLMProvider` connection pool:

```text
Single-Model Mode (default: dual_model=False)
  User Task -> ModelRoleRouter (SINGLE: qwen2.5:3b) -> Agent ReAct Loop -> ToolRegistry -> AgentResult

Dual-Model Mode (--dual-model / dual_model=True)
  User Task
    -> ModelRoleRouter.validate_models(PLANNER + CODER) [fail-closed upfront check]
    -> collect_read_only_workspace_context(ws_root) [bounded, untrusted data]
    -> TaskPlanner (ModelRole.PLANNER: qwen3:4b, tools=None, response_format=TaskPlan JSON schema)
    -> Validated TaskPlan -> build_coder_task_prompt(authoritative_task, advisory_plan)
    -> Agent ReAct Loop (ModelRole.CODER: qwen2.5-coder:7b) -> ToolRegistry -> FinishTaskTool -> AgentResult
```

Key guarantees enforced by design:
- **No silent model switching:** Missing or offline configured models raise actionable errors (`ollama pull <model>`) without falling back to another model.
- **Planner isolation:** `TaskPlanner` runs via `ModelRole.PLANNER` with `tools=None` and `ModelRoleRouter` rejects both outbound tools and any hallucinated planner `tool_calls` before dispatch.
- **Authoritative user task:** Coder prompts frame the original user request as strictly authoritative and the validated plan as advisory guidance.
- **Single ReAct controller:** All tool normalization, unresolved call draining, context reconciliation, approval prompts, and `finish_task` verification remain intact inside `Agent`.

---

## 2. Files Created and Modified

### Source Files (`src/yok_ai/`)

| Action | File | Purpose |
|---|---|---|
| Created | `src/yok_ai/llm/thinking.py` | Safe separation of `<think>`/`<thinking>` XML blocks and Ollama `message.thinking`; fails closed on unterminated/interleaved tags |
| Created | `src/yok_ai/llm/router.py` | `ModelRole` (`SINGLE`, `PLANNER`, `CODER`), `RoleGenerationConfig`, and fail-closed `ModelRoleRouter` |
| Created | `src/yok_ai/agent/prompts.py` | `DEFAULT_CODING_AGENT_SYSTEM_PROMPT`, `PLANNER_SYSTEM_PROMPT`, `DUAL_MODEL_CODER_GUIDANCE`, `build_effective_system_prompt`, `build_planner_user_prompt`, `format_plan_for_coder`, `build_coder_task_prompt` |
| Created | `src/yok_ai/agent/planner.py` | `TaskPlan`, `ModuleContract`, `PlanningResult`, `PlanValidationError`, `TaskPlanner`, `extract_plan_json`, `collect_read_only_workspace_context` |
| Modified | `src/yok_ai/config.py` | Added dual-model settings (`dual_model`, `planner_model`, `coder_model`, temperatures, token limits, `planner_max_retries`, `planner_max_steps`, `planner_timeout`, thinking flags, `model_thinking`), TOML/JSON file config loader, and precedence enforcement (`kwargs/CLI > YOK_* env > .env > config_file > defaults`) |
| Modified | `src/yok_ai/llm/types.py` | Extended `GenerationRequest` (`model`, `response_format`, `think`, `timeout`), `TokenUsage` (`prompt_tokens_reported`, `completion_tokens_reported`), and `GenerationResponse` (`model`, `thinking`, `latency_seconds`, `metadata`, `tool_call_source`) |
| Modified | `src/yok_ai/llm/providers/ollama.py` | Added per-request model routing, `format`, thinking support filtering (`supports_thinking_parameter`), monotonic `latency_seconds`, native-first + conservative fallback tool-call parsing (`extract_fallback_tool_calls`), parameterized `check_health`/`check_generation`/`get_capabilities`; removed 2 unused imports |
| Modified | `src/yok_ai/llm/__init__.py` | Exported `ModelRole`, `ModelRoleRouter`, `RoleGenerationConfig` |
| Modified | `src/yok_ai/agent/__init__.py` | Exported `TaskPlan`, `TaskPlanner`, `ModuleContract`, `PlanningResult`, `PlanValidationError`, `collect_read_only_workspace_context` |
| Modified | `src/yok_ai/agent/context.py` | Added optional `model`, `response_format`, `think` parameters to `to_generation_request()` |
| Modified | `src/yok_ai/agent/tracer.py` | Added dual-model metadata (`architecture`, `planner_model`, `coder_model`), `record_planning()`, and per-step `role`, `model`, `latency_seconds` |
| Modified | `src/yok_ai/agent/controller.py` | Integrated `ModelRoleRouter`, read-only context snapshot, and `TaskPlanner` into `Agent.run()`, added architecture/model/plan/invocation metadata to `AgentResult` |
| Modified | `src/yok_ai/cli.py` | Added `--dual-model`, `--planner-model`, `--coder-model`, CLI conflict validation, model preflight checks, architecture/policy startup banner, and summary details |

### Test & Documentation Files

| Action | File | Purpose |
|---|---|---|
| Created | `tests/test_ollama_dual_model.py` | Thinking separation, per-request model/format/think serialization, fallback tool calls, arbitrary JSON rejection, native precedence, latency & unfabricated metadata (`15` tests) |
| Created | `tests/test_router.py` | `ModelRoleRouter` fail-closed validation, missing planner/coder errors, offline errors, role binding, planner tool isolation (`4` tests) |
| Created | `tests/test_planner.py` | `TaskPlan` validation, bounded retries, exhausted retries, planner tool rejection, read-only bounded workspace context, authoritative user task preservation (`7` tests) |
| Created | `tests/test_dual_model_orchestration.py` | End-to-end mocked HTTPX transport orchestration (`qwen3:4b` -> `qwen2.5-coder:7b`), CLI conflict detection, missing model CLI exits, planner failure abort, single-model compat, telemetry (`6` tests) |
| Modified | `tests/test_config.py` | Dual-model defaults, precedence (`CLI > env > config_file > defaults`), contradictory config rejection, invalid bounds (`+10` tests) |
| Modified | `tests/test_llm_types.py` | `GenerationRequest` & `GenerationResponse` Phase 2 fields and unfabricated reporting (`+2` tests) |
| Updated | `docs/DUAL_MODEL_ARCHITECTURE.md`, `docs/DUAL_MODEL_MIGRATION_PLAN.md` | Marked Phase 2 completed with exact contracts |
| Created | `docs/PHASE_2_IMPLEMENTATION_REPORT.md` | This report |

---

## 3. Contracts, Routing, Planner Schema & Execution Flow

### Request & Response Contracts (`yok_ai.llm.types`)
- **`GenerationRequest`:** Backward compatible; adds optional `model` (non-whitespace), `response_format` (`"json"` or non-empty JSON schema dict), `think` (`bool`), and `timeout` (`> 0`).
- **`GenerationResponse`:** Preserves `content`, `tool_calls`, `finish_reason`, `usage`, `raw_response`; adds `model`, `thinking`, `latency_seconds` (`time.perf_counter()`), `metadata` (only server-returned keys), and `tool_call_source` (`"native"` | `"fallback"` | `"none"`).
- **`TokenUsage`:** Keeps `0` defaults for `prompt_tokens`/`completion_tokens`/`total_tokens` while adding `prompt_tokens_reported` and `completion_tokens_reported` (`None` when omitted by Ollama).

### Model Routing Behavior (`ModelRoleRouter`)
- `ModelRole.SINGLE` -> `settings.model_name` (`qwen2.5:3b`)
- `ModelRole.PLANNER` -> `settings.planner_model` (`qwen3:4b`), `planner_temperature` (`0.0`), `planner_max_tokens` (`1536`), `planner_thinking` (`False` when model supports `think`)
- `ModelRole.CODER` -> `settings.coder_model` (`qwen2.5-coder:7b`), `effective_coder_temperature` (`0.1`), `effective_coder_max_tokens` (`4096`), `coder_thinking` (`None`, omitted on non-thinking models)
- `supports_thinking_parameter()` inspects cached `/api/show` capabilities or known families (`qwen3`, `qwq`, `deepseek-r1`), preventing `"think"` from being sent to `qwen2.5:3b` or `qwen2.5-coder:7b`.

### Planner Schema (`TaskPlan`)
- Required fields: `objective` (`str`), `steps` (`list[str]`, `1 <= len <= planner_max_steps`).
- Optional fields (practical defaults for 4B local models): `requirements`, `constraints`, `expected_deliverables`, `step_dependencies`, `verification_strategy`, `module_contracts` (`ModuleContract`), `required_directories`.
- Accepts common aliases (`goal`, `required_files`, `verification_criteria`, `dependencies`), validates relative paths against `..`/absolute traversal, filters file extensions out of `required_directories`, and retries malformed outputs up to `planner_max_retries`.

---

## 4. Configuration Options & CLI Usage

- **Precedence:** Explicit CLI flags / `kwargs` > `YOK_*` environment variables > `.env` > optional `.toml`/`.json` `config_file` (`[models]`, `[execution]`, `[planner]`, `[coder]`, `[thinking]`) > built-in defaults.
- **Conflicting Option Rules:**
  - `--dual-model` + `-m/--model` → rejected (`Exit Code 2`).
  - `--planner-model` or `--coder-model` without `--dual-model` (and `dual_model=False`) → rejected (`Exit Code 2`).
  - `YOK_DUAL_MODEL=true` (or config `mode = "dual"`) + CLI `-m/--model` → rejected (`Exit Code 2`).

**CLI Examples:**
```powershell
# Single-model mode (default: qwen2.5:3b)
yok run --model qwen2.5:3b --workspace "D:\path\to\ws" "TASK"

# Dual-model mode (defaults: planner=qwen3:4b, coder=qwen2.5-coder:7b)
yok run --dual-model --workspace "D:\path\to\ws" --max-steps 35 "TASK"

# Custom dual-model roles
yok run --dual-model --planner-model qwen3:4b --coder-model qwen2.5-coder:7b --workspace "D:\path\to\ws" "TASK"
```

---

## 5. Verification, Lint & Live-Model Smoke Results

### Full Automated Test Suite (Mocked Transport / Unit & Integration)
- Command: `& "D:\YOK AI\.venv\Scripts\python.exe" -m pytest`
- **Result:** **`716 passed, 3 skipped in 33.36s`** (`719` collected).
  - Preserved all `672` baseline passing tests with zero regressions.
  - Added `44` new Phase 2 unit & HTTPX-mocked integration tests covering all 28 required scenarios.
  - Exact `3` expected skips remain unchanged in `tests/test_validator.py` (`test_external_imports_requests_when_installed`, `test_external_imports_numpy_when_installed`, `test_external_imports_fastapi_when_installed` — packages absent in `.venv`).

### AST Syntax & Targeted Lint Checks
- AST check (`ast.parse` across all `46` Python files in `src/` and `tests/`): **`0` syntax errors**.
- Targeted read-only Ruff (`& "D:\YOK-AI-2\.venv\Scripts\ruff.exe" check --isolated --no-cache --select E4,E7,E9,F`) across all `19` Phase 2 modified/created source and test files: **`All checks passed!` (`0` errors)**.

### Live Ollama Smoke Checks (Isolated Temporary Workspace, Temporary Local Daemon)
Locally installed models verified via `/api/tags` & `/api/show`: `qwen2.5:3b` (`3.1B`, `Q4_K_M`, `adv_tools=True`), `qwen3:4b` (`4.0B`, `Q4_K_M`, `adv_tools=True`), `qwen2.5-coder:7b` (`7.6B`, `Q4_K_M`, `adv_tools=True`).

| Smoke Test | Model(s) | Outcome | Observed Evidence |
|---|---|---|---|
| Single-model text reply | `qwen2.5:3b` | Passed | `content='OK'`, `latency=8.67s`, tokens `(36, 2)` |
| Structured `TaskPlan` (`tools=None`, `think=False`) | `qwen3:4b` | Passed (`1` attempt) | Valid JSON `TaskPlan`, `3` steps, `deliverables=['hello.py']`, `latency=9.17s`, tokens `(887, 137)` |
| Tool-call generation | `qwen2.5-coder:7b` | Passed | `tool_call_source='fallback'` (`<tool_call>` parsed cleanly to `write_file {'path': 'hello.py', ...}`), `latency=18.94s`, tokens `(163, 27)` |
| End-to-end dual-model orchestration | `qwen3:4b` -> `qwen2.5-coder:7b` | Passed (`3` coder steps) | `status='completed'`, `write_file` -> `run_command('python hello.py', Exit Code 0)` -> `finish_task`, `verified=True`, `hello.py` created and executed cleanly |

*(Note: These live runs were minimal smoke checks in an isolated temp workspace while Ollama daemon was started temporarily and stopped cleanly afterward — NOT full Phase 7 acceptance certification.)*

---

## 6. Remaining Limitations & Phase 3 Prerequisites

1. **Scope intentionally deferred per Phase 2 boundary:**
   - Missing `edit_file`, `search_files`, line-ranged `read_file`, and pre-commit `.py`/`.js` AST/syntax guards (**Phase 3**).
   - Missing `extra="forbid"` strict tool argument enforcement, Windows junction hardening, shell `cwd` guidance polish, and non-bypassable command `ApprovalPolicy` (**Phase 3**).
   - No bounded empty/length response recovery loop or cyclic `StagnationDetector` yet (**Phase 4**).
   - No technology-aware non-Python verifier, `--resume` / `.yok_ai/checkpoint.json` engine, or aggregated `RunMetrics` dashboard (**Phases 5–6**).
2. **Real Ollama Runtime Dependency:** Live inference requires `ollama serve` (or Ollama desktop service) running at `http://localhost:11434`. In default local execution on this machine, Ollama was stopped until started for smoke verification. Notice also that `qwen2.5-coder:7b` emitted textual `<tool_call>` tags on Smoke Test 3 (handled automatically by `extract_fallback_tool_calls`).
3. **Phase 3 Prerequisites Met:** Clean `716 passed, 3 skipped` baseline, `ModelRoleRouter` and `TaskPlanner` isolated from mutating tools, and recoverable Phase 1 zip backup preserved at `D:\YOK AI\.backups\yok_ai_pre_dual_model_baseline.zip`.
