# YOK AI — Phase 3 Tool Engine Contracts

**Target Project:** `D:\YOK AI`  
**Phase:** Phase 3 — Tool Engine, Argument Validation and Security Integration

---

## 1. Strict Argument Contract Enforcement (`extra="forbid"`)

Every built-in tool schema configures Pydantic `ConfigDict(extra="forbid")` in `src/yok_ai/tools/workspace.py` and `src/yok_ai/tools/finish.py`:

- `ListDirectoryArgs`
- `ReadFileArgs`
- `WriteFileArgs`
- `EditFileArgs`
- `SearchFilesArgs`
- `RunCommandArgs`
- `CreateDirectoryArgs`
- `ValidateProjectArgs`
- `FinishTaskArgs`

`BaseTool.validate_arguments()` (`src/yok_ai/tools/base.py`) enforces schema validation prior to any tool execution for both native provider `tool_calls` and parsed XML/text fallback `<tool_call>` invocations. Invalid or unexpected fields raise `ToolArgumentError` including:
- the underlying Pydantic validation failure (`Extra inputs are not permitted`, `Field required`, etc.), and
- explicit contract hints listing `Allowed parameters` and `Required parameters`.

---

## 2. Registered Workspace Tools (`register_workspace_tools`)

`register_workspace_tools(...)` (`src/yok_ai/tools/workspace.py`) registers core tools in deterministic order:

1. `list_directory` (`ListDirectoryTool`) — Read-only directory listing (recursive depth cap `3`, entry cap `500`, skips following external symlinks).
2. `read_file` (`ReadFileTool`) — Read-only text inspection with optional `start_line`, `end_line` (1-based inclusive), `include_line_numbers`, `max_output_chars`, `max_bytes` (1 B to 10 MB), encoding checks, and binary `\x00` detection.
   - When `start_line`, `end_line`, and `include_line_numbers` are omitted (and output does not exceed `max_output_chars`), returns exact decoded text cleanly for backward compatibility.
   - Rejects `end_line < start_line` (`ToolArgumentError`) and `start_line > total_lines` (`ToolExecutionError`). Clamps `end_line > total_lines` with an EOF notice and sets `truncated=True`.
3. `write_file` (`WriteFileTool`) — Protected mutating file creation/overwrite (`create_parents=True`, `overwrite=False` default, optional `validate_syntax` override).
   - Preserves newline exactness (`newline=""`) across Windows/POSIX, commits overwrites via temp file + `flush()` + `os.fsync()` + revalidation + `os.replace()`, and uses exclusive creation (`open(..., "x")`) when `overwrite=False`.
4. `edit_file` (`EditFileTool`) — Protected deterministic exact-match text replacement (`path`, `old_text`, `new_text`, optional `replace_all=False`, optional 1-based `start_line`/`end_line`, optional `validate_syntax` override).
   - Rejects missing targets, directory targets, identical `old_text == new_text`, missing `old_text`, binary files, and ambiguous multi-matches (when `replace_all=False` and line bounds do not disambiguate).
   - Preserves UTF-8 BOM (`utf-8-sig`) and CRLF vs LF line endings without mangling, validates pre-commit syntax before touching target, and replaces atomically.
5. `search_files` (`SearchFilesTool`) — Read-only bounded workspace search (`pattern`, `path="."`, optional `file_glob`, `regex=False`, `case_sensitive=False`, `max_results=50`).
   - Ignores `.venv`, `venv`, `.git`, `__pycache__`, `.pytest_cache`, `.ruff_cache`, `.mypy_cache`, `node_modules`, `traces`, `.backups`, `.yok_ai`.
   - Rejects traversal/drive/root globs (`WorkspaceSecurityError`) and catastrophic nested-quantifier regex constructs (`ToolArgumentError`).
   - Skips binaries (`\x00`), files > 2 MB, unreadable files, symlinks, and Windows reparse points/junctions via `os.walk(..., followlinks=False)` + `is_reparse_point`.
6. `run_command` (`RunCommandTool`) — Protected command runner (`command`, `cwd=None`, `timeout=None`).
   - Uses direct argument-vector execution (`shell=False`) cleanly when safe unqualified direct executables (`python`, `python3`, `pytest`, `node`, `git`) appear without unquoted shell metacharacters or wildcards; falls back to PowerShell (`nt`) or `/bin/sh -c` (`posix`) for shell expressions/pipelines/builtins.
   - Rejects file targets passed as `cwd` with `"Path is not a directory"` plus a valid directory example (e.g. `cwd='.'`) without falling back silently.
   - Preserves Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and `_BoundedStreamCollector` pipe draining.
   - Enforces non-bypassable `ApprovalPolicy` `DENY` checks prior to process launch.
7. `create_directory` (`CreateDirectoryTool`) — Protected folder creation (`parents=True`, `exist_ok=False`).
8. Optional `validate_project` (`ValidateProjectTool`) — Registered when `include_validator=True` (enabled by CLI).
9. Optional `finish_task` (`FinishTaskTool`) — Registered separately when `Settings.enable_finish_tool=True`.

---

## 3. Configurable Pre-Commit Syntax Validation (`src/yok_ai/tools/syntax.py`)

Configured via `Settings.enable_syntax_validation` (default `True`), `Settings.syntax_validation_timeout` (default `10.0`), `[tools]` config keys, and per-call `validate_syntax` override:

- **`.py` files:** Validated in-process via `ast.parse()`, returning `SyntaxStatus.VALID` or `SyntaxStatus.INVALID` with line and column diagnostics. Invalid Python is rejected before target files are created or modified.
- **`.js`, `.mjs`, `.cjs` files:** Validated via `[node, "--check", "--input-type=...", "-"]` in a clean temp directory with minimal environment (omitting `NODE_OPTIONS` / `NODE_PATH` and bounded by `syntax_validation_timeout`) so source code is never executed.
  - `.mjs` forces `"module"`, `.cjs` forces `"commonjs"`, and `.js` resolves the nearest `package.json` `"type"` walking upward within `workspace_root` (defaulting to `"commonjs"`).
  - If `node` is unavailable on `PATH` or verification times out, returns `SyntaxStatus.UNAVAILABLE` and reports `"Syntax Check: unavailable"` rather than claiming syntax passed.
- Opting out (`validate_syntax=False` or `enable_syntax_validation=False`) returns `SyntaxStatus.SKIPPED`.

---

## 4. Structured Tool Results (`src/yok_ai/tools/results.py`)

`ToolRegistry.execute(...)` continues returning `str` for full API compatibility while recording `ToolRegistry.last_result: Optional[ToolExecutionOutcome]`. `ToolRegistry.execute_structured(name, arguments, *, raise_on_error=False)` returns `ToolExecutionOutcome` containing:

- `tool_name`, `success`, `output`
- `error_category: ToolErrorCategory` (`none`, `argument_error`, `security_error`, `approval_denied`, `policy_denied`, `not_found`, `syntax_error`, `execution_error`, `timeout`, `launch_failure`, `io_error`, `unknown`)
- `error_message`, `path`, `approval_decision`, `exit_code`, `duration_seconds`, `truncated`, `syntax_status`, `metadata`

`Agent` (`src/yok_ai/agent/controller.py`) propagates `approval_decision`, `error_category`, `duration_seconds`, `truncated`, and `syntax_status` into both `ToolExecutionRecord` and `RunTracer` step JSON traces.
