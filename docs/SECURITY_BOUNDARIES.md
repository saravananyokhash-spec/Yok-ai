# YOK AI — Phase 3 Security Boundaries & Authorization Policy

**Target Project:** `D:\YOK AI`  
**Phase:** Phase 3 — Security Hardening and Non-Bypassable Policy Integration

---

## 1. Execution Trust Model & Explicit Non-Sandbox Disclosure

**Critical Architectural Reality:**
- YOK AI executes workspace tools and `run_command` **directly under the host operating system user's privileges**.
- Setting `cwd` inside the workspace directory and validating paths/commands in Python are **application-level controls only**.
- YOK AI does **NOT** provide an OS-level sandbox, container, VM, AppContainer, chroot, or kernel namespace isolation in Phase 3.
- Approved shell commands (`run_command`) run with full OS user permissions and can access external paths, environment variables, or network interfaces permitted to the active user account.

This boundary is disclosed consistently in code docstrings (`src/yok_ai/tools/workspace.py`, `src/yok_ai/tools/policy.py`), system prompts (`src/yok_ai/agent/prompts.py`), and CLI startup banners (`src/yok_ai/cli.py`).

---

## 2. Hardened Workspace Path Containment (`src/yok_ai/tools/security.py`)

`WorkspacePathValidator` enforces strict canonical path containment against `workspace_root`:

1. **Null Bytes, Invalid Characters & Reserved Names:**
   - Rejects null bytes (`\x00`), Alternate Data Stream (`:`) syntax beyond valid Windows drive anchors, invalid characters (`< > " | ? *` and control chars `< 32`), and reserved Windows DOS device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9`).
2. **Windows Special Path Rejection:**
   - Rejects extended-length / device namespaces (`\\.\...`, `\\?\...`, `//./...`, `//?/...`).
   - Rejects UNC network shares (`\\server\share`, `//server/share`).
   - Rejects drive-relative paths (`C:foo.txt`, matched by `^[A-Za-z]:(?![\\/])`) to avoid implicit per-drive working directory escapes.
3. **Symlinks & Windows NTFS Junctions / Reparse Points:**
   - `is_reparse_point(path)` inspects `os.lstat(path)` without following the target link, checking both `stat.S_ISLNK(st.st_mode)` and Windows `FILE_ATTRIBUTE_REPARSE_POINT` (`0x0400`).
   - `validate_path` inspects intermediate components under `workspace_root` prior to full resolution and verifies canonical containment using both `Path.is_relative_to`, `os.path.normcase`, and `os.path.realpath`. Broken/unreadable links and escaping symlinks/junctions raise `WorkspaceSecurityError`.
   - `SearchFilesTool` uses `os.walk(..., followlinks=False)` and skips symlinked or reparse-point files and subdirectories.
4. **Windows Case Normalization & Non-Existing Targets:**
   - Uses `os.path.normcase` + `os.path.commonpath` alongside `Path.is_relative_to` so valid Windows case-folded paths remain allowed cleanly while escapes stay blocked.
   - For non-existing destination paths (`validate_for_write`), resolves the deepest existing ancestor, rejects file ancestors (`is_dir() == False`), and enforces `create_parents`.
   - Wraps `PermissionError` and `OSError` safely in `WorkspaceSecurityError` rather than leaking raw tracebacks.

### Residual Limitations (TOCTOU Disclosure)
Standard user-space path checks and atomic writes (`temp + os.fsync() + os.replace()`) reduce crash corruption and race windows (and `WriteFileTool` revalidates immediately before `os.replace()`), but they **cannot eliminate kernel-level Time-Of-Check to Time-Of-Use (TOCTOU) races** if concurrent host processes mutate symlinks, junctions, or file locks mid-operation.

---

## 3. Composable Authorization Policy (`src/yok_ai/tools/policy.py`)

`ApprovalPolicy` evaluates tool calls prior to execution into three explicit `ApprovalDecision` states:

| Decision | Applies To (Default) | Auto-Approve (`-y`) Behavior | Interactive Callback Behavior |
| :--- | :--- | :--- | :--- |
| **`ALLOW`** | `list_directory`, `read_file`, `search_files`, `validate_project`, `finish_task` | Executes immediately without prompting | Executes immediately without prompting |
| **`REQUIRE_APPROVAL`** | `write_file`, `edit_file`, `create_directory`, allowed `run_command` | Permitted (`auto_approvable=True`) when `auto_approve=True` | Prompts user (`approval_callback`); fails closed if `None` |
| **`DENY`** | Explicit `denied_tools`; prohibited shell rules (`-EncodedCommand`, `Invoke-Expression`/`FromBase64String`, `curl\|sh`, `iwr\|iex`, `rm -rf /`, `format`, `diskpart`, `shutdown`, UNC/device args, `../` path traversal in args, external system redirection, optional strict chaining/nested-interpreter rules) | **NON-BYPASSABLE:** Denied immediately before callback or execution | **NON-BYPASSABLE:** Never reaches interactive confirmation; always denied |

### Shell Inspection Warnings & Scope
`ApprovalPolicy._evaluate_shell` additionally surfaces non-fatal `warnings` on `PolicyDecision` when permitted shell commands use chaining (`&&`, `||`, `;`), nested interpreters (`cmd /c`, `powershell -Command`, `bash -c`), stream redirection (`>`, `>>`, `Out-File`), or environment variable manipulation (`$env:`, `export `, `set `). Optional constructor flags `deny_shell_chaining=True`, `deny_nested_interpreters=True`, `denied_tools`, and `extra_shell_deny_patterns` allow strict policy hardening.

**Explicit Boundary:** Static command pattern matching is **defense-in-depth only** and is **NOT a complete security boundary** against arbitrary shell or script payloads executed once `run_command` is approved.
