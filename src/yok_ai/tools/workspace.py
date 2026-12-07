"""Core workspace tools for YOK AI: file inspection, modification, directory creation, and command execution.

Implements:
- ListDirectoryTool: Inspects workspace directory structures.
- ReadFileTool: Reads UTF-8 or specified encoding text files within the workspace.
- WriteFileTool: Atomically creates or overwrites workspace files.
- RunCommandTool: Executes shell commands within the workspace directory.
- CreateDirectoryTool: Creates directory structures within the workspace.

Residual Security Limitations (Shell Execution Disclosure):
Setting `cwd` to the workspace root does NOT provide OS-level containerization or process
sandboxing. Shell commands execute with the privileges of the active operating system user
and may access files outside the workspace, inspect system environment variables, establish
network connections, or manipulate local system state. Command timeouts, bounded output
capture, and strict cwd validation mitigate denial-of-service and accidental escape, but
true sandboxing requires OS-level container isolation.
"""

import codecs
import collections
import fnmatch
import importlib.util
import io
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from typing import Any, IO, List, Optional, Set, Union

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.windll.kernel32

    # Explicit ctypes signatures to prevent 64-bit handle truncation
    _kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE

    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL

    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL

    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    _kernel32.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    _kernel32.PeekNamedPipe.restype = wintypes.BOOL

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryLimit", ctypes.c_size_t),
            ("PeakJobMemoryLimit", ctypes.c_size_t),
        ]

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    JobObjectExtendedLimitInformation = 9
else:
    _kernel32 = None  # type: ignore

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.exceptions import (
    ToolArgumentError,
    ToolExecutionError,
    WorkspaceSecurityError,
)
from yok_ai.tools.base import BaseTool
from yok_ai.tools.policy import ApprovalDecision, ApprovalPolicy
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.results import ToolErrorCategory
from yok_ai.tools.security import WorkspacePathValidator, is_reparse_point
from yok_ai.tools.syntax import SyntaxStatus, validate_source_syntax

DEFAULT_SEARCH_IGNORED_DIRS: Set[str] = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
    "traces",
    ".backups",
    ".yok_ai",
}

_MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024  # 2 MB safety ceiling per scanned file
_NESTED_QUANTIFIER_RE = re.compile(r"\([^)]*[+*][^)]*\)\s*[+*{]")


def _atomic_commit_file(
    dest_path: Path,
    content: str,
    *,
    overwrite: bool,
    validator: WorkspacePathValidator,
    raw_path: str,
    create_parents: bool = True,
    encoding: str = "utf-8",
) -> None:
    """Commit text content to dest_path cleanly via exclusive write or temp+fsync+os.replace.

    Concurrency / Atomicity Disclosure:
    - For overwrites, writes to a sibling temp file, calls flush() + os.fsync(), revalidates
      the canonical destination path, and executes os.replace().
    - For new files (overwrite=False), uses exclusive O_CREAT|O_EXCL open('x') + flush/fsync
      so concurrent writers cannot silently overwrite an existing file.
    - On Windows/NTFS, an external process holding an open file handle can still cause
      PermissionError / Sharing Violation (WinError 32) during os.replace(), and external
      processes cannot be locked out across arbitrary user-space TOCTOU intervals.
    """
    if not overwrite:
        if dest_path.exists():
            if dest_path.is_dir():
                raise ToolExecutionError(
                    f"Cannot write to '{raw_path}': target is an existing directory. write_file is for files only; a file cannot be written there. Nothing was changed."
                )
            raise ToolExecutionError(
                f"File '{raw_path}' already exists and overwrite is False. The path exists as a file; nothing was changed. Calling write_file again with overwrite=True replaces the content."
            )
        created_by_us = False
        try:
            with open(dest_path, "x", encoding=encoding, newline="") as f:
                created_by_us = True
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError as err:
            if dest_path.is_dir():
                raise ToolExecutionError(
                    f"Cannot write to '{raw_path}': target is an existing directory. write_file is for files only; a file cannot be written there. Nothing was changed.",
                    cause=err,
                ) from err
            raise ToolExecutionError(
                f"File '{raw_path}' already exists and overwrite is False. The path exists as a file; nothing was changed. Calling write_file again with overwrite=True replaces the content.",
                cause=err,
            ) from err
        except OSError as err:
            if created_by_us:
                try:
                    dest_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise ToolExecutionError(
                f"Failed to write file '{raw_path}': {err}", cause=err
            ) from err
        return

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest_path.parent,
            prefix=".yok_tmp_",
            delete=False,
            mode="w",
            encoding=encoding,
            newline="",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        # Revalidate path boundary and destination type immediately prior to atomic replace
        validator.validate_for_write(raw_path, create_parents=create_parents)
        os.replace(tmp_path, dest_path)
        tmp_path = None
    except OSError as err:
        winerr = getattr(err, "winerror", None)
        if winerr in {5, 32, 33} or isinstance(err, PermissionError):
            raise ToolExecutionError(
                f"Failed to atomically replace '{raw_path}': target file is locked or permission denied ({err}).",
                cause=err,
            ) from err
        raise ToolExecutionError(
            f"Failed to atomically write file '{raw_path}': {err}",
            cause=err,
        ) from err
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ===========================================================================
# 1. ListDirectoryTool
# ===========================================================================

class ListDirectoryArgs(BaseModel):
    """Arguments for listing directory contents."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        default=".",
        description="Path of directory to list, relative to workspace root or within workspace.",
    )
    recursive: bool = Field(
        default=False,
        description="Whether to list subdirectories recursively (capped at max depth 3).",
    )
    include_hidden: bool = Field(
        default=False,
        description="Whether to include hidden files and directories (starting with '.').",
    )


class ListDirectoryTool(BaseTool):
    """Tool for listing directory entries and structures within the workspace."""

    name = "list_directory"
    description = (
        "List files and directories in a workspace directory. Shows entry types "
        "and file sizes. Default path is the workspace root."
    )
    args_schema = ListDirectoryArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )

    def execute(
        self,
        path: str = ".",
        recursive: bool = False,
        include_hidden: bool = False,
    ) -> str:
        """List directory entries within workspace boundaries."""
        clean_path = path.strip() if isinstance(path, str) and path.strip() else "."
        target_dir = self.validator.validate_path(clean_path, must_exist=True, must_be_dir=True)

        entries_output: List[str] = []
        dir_count = 0
        file_count = 0
        max_entries = 500
        truncated = False

        max_depth = 3 if recursive else 1

        def _traverse(current_dir: Path, current_depth: int) -> None:
            nonlocal dir_count, file_count, truncated
            if len(entries_output) >= max_entries:
                truncated = True
                return

            try:
                items = sorted(current_dir.iterdir(), key=lambda p: p.name.lower())
            except OSError as err:
                rel = current_dir.relative_to(self.validator.workspace_root)
                entries_output.append(f"[INACCESSIBLE] {rel} (error: {err})")
                return

            for item in items:
                if len(entries_output) >= max_entries:
                    truncated = True
                    return

                if not include_hidden and item.name.startswith("."):
                    continue

                rel_path = item.relative_to(self.validator.workspace_root)

                # Check symlink destination containment without following external symlinks
                if item.is_symlink():
                    try:
                        resolved_item = item.resolve()
                        if not resolved_item.is_relative_to(self.validator.workspace_root):
                            entries_output.append(f"[EXTERNAL SYMLINK] {rel_path}")
                            continue
                    except (OSError, ValueError):
                        entries_output.append(f"[BROKEN SYMLINK] {rel_path}")
                        continue

                    # Internal symlink: inspect resolved target safely
                    if resolved_item.is_dir():
                        dir_count += 1
                        entries_output.append(f"[DIR]  {rel_path}/")
                        if recursive and current_depth < max_depth:
                            _traverse(resolved_item, current_depth + 1)
                    else:
                        file_count += 1
                        try:
                            size = resolved_item.stat().st_size
                            entries_output.append(f"[FILE] {rel_path} ({size:,} bytes)")
                        except OSError:
                            entries_output.append(f"[FILE] {rel_path} (size unknown)")
                    continue

                if item.is_dir():
                    dir_count += 1
                    entries_output.append(f"[DIR]  {rel_path}/")
                    if recursive and current_depth < max_depth:
                        _traverse(item, current_depth + 1)
                else:
                    file_count += 1
                    try:
                        size = item.stat().st_size
                        entries_output.append(f"[FILE] {rel_path} ({size:,} bytes)")
                    except OSError:
                        entries_output.append(f"[FILE] {rel_path} (size unknown)")

        _traverse(target_dir, 1)

        header = f"Directory listing for: '{target_dir.relative_to(self.validator.workspace_root)}'"
        summary = f"\nTotal: {dir_count} directories, {file_count} files"
        if truncated:
            summary += f"\n... [output truncated: reached maximum entry limit of {max_entries}]"

        if not entries_output:
            return f"{header}\n(Empty directory){summary}"

        return f"{header}\n" + "\n".join(entries_output) + summary


# ===========================================================================
# 2. ReadFileTool
# ===========================================================================

class ReadFileArgs(BaseModel):
    """Arguments for reading a text file."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        ...,
        description="Path to the file to read, relative to workspace root.",
    )
    encoding: str = Field(
        default="utf-8",
        description="Text encoding to read the file (default: 'utf-8').",
    )
    max_bytes: int = Field(
        default=1_048_576,
        ge=1,
        le=10_485_760,
        description="Maximum bytes to read (1 to 10 MB, default: 1 MB).",
    )
    start_line: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional 1-based inclusive starting line number to read.",
    )
    end_line: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional 1-based inclusive ending line number to read.",
    )
    include_line_numbers: bool = Field(
        default=False,
        description="Whether to prefix returned lines with 1-based line numbers.",
    )
    max_output_chars: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional maximum character cap applied to returned text output.",
    )


class ReadFileTool(BaseTool):
    """Tool for reading text file contents safely from the workspace."""

    name = "read_file"
    description = (
        "Read the text content of a file within the workspace. Supports optional "
        "1-based inclusive start_line/end_line slicing, include_line_numbers, and bounded output. "
        "Detects binary files and enforces bounds on file size."
    )
    args_schema = ReadFileArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )

    def execute(
        self,
        path: str,
        encoding: str = "utf-8",
        max_bytes: int = 1_048_576,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        include_line_numbers: bool = False,
        max_output_chars: Optional[int] = None,
    ) -> str:
        """Read and decode file contents safely with optional line-range slicing."""
        if start_line is not None and end_line is not None and end_line < start_line:
            raise ToolArgumentError(
                f"Invalid line range: end_line ({end_line}) cannot be less than start_line ({start_line})."
            )

        # Validate encoding name
        try:
            codecs.lookup(encoding)
        except LookupError as err:
            raise ToolArgumentError(
                f"Unknown or invalid encoding: '{encoding}'."
            ) from err

        target_file = self.validator.validate_path(path, must_exist=True, must_be_file=True)

        try:
            initial_size = target_file.stat().st_size
        except OSError as err:
            raise ToolExecutionError(
                f"Failed to access file '{path}': {err}", cause=err
            ) from err

        if initial_size > max_bytes:
            raise ToolExecutionError(
                f"File '{path}' size ({initial_size:,} bytes) exceeds requested limit of {max_bytes:,} bytes."
            )

        # Bounded read of at most max_bytes + 1 to detect file growth
        try:
            with open(target_file, "rb") as f:
                raw_bytes = f.read(max_bytes + 1)
        except OSError as err:
            raise ToolExecutionError(
                f"Failed to read file '{path}': {err}", cause=err
            ) from err

        if len(raw_bytes) > max_bytes:
            raise ToolExecutionError(
                f"File '{path}' grew beyond requested limit of {max_bytes:,} bytes during read."
            )

        # Bounded binary inspection: check first 1024 bytes for NUL byte
        if b"\x00" in raw_bytes[:1024]:
            raise ToolExecutionError(
                f"File '{path}' appears to be a binary file and cannot be read as text."
            )

        try:
            decoded = raw_bytes.decode(encoding)
        except UnicodeDecodeError as err:
            raise ToolExecutionError(
                f"Failed to decode file '{path}' using encoding '{encoding}': {err}",
                cause=err,
            ) from err

        rel_path = target_file.relative_to(self.validator.workspace_root)
        truncated = False

        # Preserve exact raw decoded text when line-range/line-number options are omitted
        if start_line is None and end_line is None and not include_line_numbers:
            output_text = decoded
            if max_output_chars is not None and len(output_text) > max_output_chars:
                truncated = True
                output_text = (
                    output_text[:max_output_chars]
                    + f"\n... [Output truncated at {max_output_chars} chars of {len(decoded)} total; use start_line/end_line to inspect slices]"
                )
            self._last_outcome_meta = {
                "path": str(rel_path),
                "truncated": truncated,
            }
            return output_text

        lines = decoded.splitlines()
        total_lines = len(lines)
        effective_start = start_line if start_line is not None else 1

        if total_lines == 0:
            if start_line is not None and start_line > 1:
                raise ToolExecutionError(
                    f"Invalid line range for '{path}': start_line ({start_line}) exceeds total line count (0)."
                )
            self._last_outcome_meta = {"path": str(rel_path), "truncated": False}
            return ""

        if effective_start > total_lines:
            raise ToolExecutionError(
                f"Invalid line range for '{path}': start_line ({effective_start}) exceeds total line count ({total_lines})."
            )

        clamped_end = False
        if end_line is None:
            effective_end = total_lines
        elif end_line > total_lines:
            effective_end = total_lines
            clamped_end = True
        else:
            effective_end = end_line

        if include_line_numbers:
            selected_lines = [
                f"{lineno}: {lines[lineno - 1]}"
                for lineno in range(effective_start, effective_end + 1)
            ]
            output_text = "\n".join(selected_lines)
        else:
            keepends_lines = decoded.splitlines(keepends=True)
            output_text = "".join(keepends_lines[effective_start - 1 : effective_end])

        if clamped_end:
            truncated = True
            output_text += f"\n... [End of file reached at line {total_lines}; requested end_line={end_line}]"

        if max_output_chars is not None and len(output_text) > max_output_chars:
            truncated = True
            total_out_len = len(output_text)
            output_text = (
                output_text[:max_output_chars]
                + f"\n... [Output truncated at {max_output_chars} chars of {total_out_len} total]"
            )

        self._last_outcome_meta = {
            "path": str(rel_path),
            "truncated": truncated,
            "start_line": effective_start,
            "end_line": effective_end,
            "total_lines": total_lines,
        }
        return output_text


# ===========================================================================
# 3. WriteFileTool
# ===========================================================================

class WriteFileArgs(BaseModel):
    """Arguments for writing content to a file."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        ...,
        description=(
            "Path of the file to write, relative to workspace root. Must identify a file, "
            "not a directory. write_file is for regular files only; this tool cannot be used to create directories. "
            "When create_parents=True, missing parent directories are created automatically, "
            "but the target path itself is always written as a file."
        ),
    )
    content: str = Field(
        ...,
        max_length=10_485_760,
        description="Text content to write to the file (maximum 10 MB).",
    )
    overwrite: bool = Field(
        default=False,
        description="Whether to overwrite an existing file; calling write_file with overwrite=True replaces the content.",
    )
    create_parents: bool = Field(
        default=True,
        description="Whether to create missing parent directories automatically.",
    )
    validate_syntax: Optional[bool] = Field(
        default=None,
        description=(
            "Optional override for pre-commit syntax validation (.py, .js/.mjs/.cjs). "
            "Defaults to tool configuration (True)."
        ),
    )


class WriteFileTool(BaseTool):
    """Tool for atomically writing or updating files within the workspace."""

    name = "write_file"
    description = (
        "Write text content to a regular file in the workspace (write_file is for files only, "
        "not directories). Enforces configurable pre-commit syntax validation (.py, .js/.mjs/.cjs), "
        "atomic replacement when overwrite=True, and automatic parent directory creation."
    )
    args_schema = WriteFileArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
        enable_syntax_validation: bool = True,
        syntax_validation_timeout: float = 10.0,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )
        self.enable_syntax_validation = bool(enable_syntax_validation)
        self.syntax_validation_timeout = float(syntax_validation_timeout)

    def execute(
        self,
        path: str,
        content: str,
        overwrite: bool = False,
        create_parents: bool = True,
        validate_syntax: Optional[bool] = None,
    ) -> str:
        """Validate syntax, check overwrite rules, and commit content safely."""
        dest_path = self.validator.validate_for_write(path, create_parents=create_parents)

        # Reject existing file before syntax checks/parent dir creation when overwrite is False
        if not overwrite and dest_path.exists():
            if dest_path.is_dir():
                raise ToolExecutionError(
                    f"Cannot write to '{path}': target is an existing directory. write_file is for files only; a file cannot be written there. Nothing was changed."
                )
            raise ToolExecutionError(
                f"File '{path}' already exists and overwrite is False. The path exists as a file; nothing was changed. Calling write_file again with overwrite=True replaces the content."
            )

        # Pre-commit syntax validation before creating parents or mutating disk
        should_validate = (
            self.enable_syntax_validation
            if validate_syntax is None
            else bool(validate_syntax)
        )
        syntax_res = validate_source_syntax(
            dest_path,
            content,
            workspace_root=self.validator.workspace_root,
            enabled=should_validate,
            timeout=self.syntax_validation_timeout,
        )
        if syntax_res.status == SyntaxStatus.INVALID:
            self._last_outcome_meta = {
                "path": str(path),
                "error_category": ToolErrorCategory.SYNTAX_ERROR,
                "syntax_status": syntax_res.status.value,
            }
            raise ToolExecutionError(
                f"Pre-commit syntax validation rejected '{path}': {syntax_res.error_message} "
                "Target file was not modified."
            )

        # Create parent directories if requested
        if create_parents and not dest_path.parent.exists():
            try:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as err:
                raise ToolExecutionError(
                    f"Failed to create parent directories for '{path}': {err}",
                    cause=err,
                ) from err
            # Revalidate destination after creating parents
            dest_path = self.validator.validate_for_write(path, create_parents=create_parents)

        _atomic_commit_file(
            dest_path,
            content,
            overwrite=overwrite,
            validator=self.validator,
            raw_path=path,
            create_parents=create_parents,
            encoding="utf-8",
        )

        rel_path = dest_path.relative_to(self.validator.workspace_root)
        self._last_outcome_meta = {
            "path": str(rel_path),
            "syntax_status": syntax_res.status.value,
        }
        msg = f"Successfully wrote {len(content):,} characters to '{rel_path}'."
        if syntax_res.status == SyntaxStatus.UNAVAILABLE:
            msg += f" Syntax Check: unavailable ({syntax_res.error_message})"
        return msg


# ===========================================================================
# 4. RunCommandTool
# ===========================================================================

class RunCommandArgs(BaseModel):
    """Arguments for executing a shell command."""

    model_config = ConfigDict(extra="forbid")

    command: str = Field(
        ...,
        min_length=1,
        description="Shell command string to execute.",
    )
    cwd: Optional[str] = Field(
        default=None,
        description="Working directory relative to workspace root (must be a directory, never a file path; defaults to workspace root).",
    )
    timeout: Optional[float] = Field(
        default=None,
        gt=0,
        description="Execution timeout in seconds. Cannot exceed configured default timeout.",
    )


_SHELL_META_CHARS: Set[str] = {"|", "&", ";", ">", "<", "`", "$", "\r", "\n", "(", ")"}
_SAFE_DIRECT_EXECUTABLES: Set[str] = {
    "python",
    "python.exe",
    "python3",
    "python3.exe",
    "pytest",
    "pytest.exe",
    "node",
    "node.exe",
    "git",
    "git.exe",
}


def _split_direct_command_tokens(command: str) -> Optional[List[str]]:
    """Split a simple command string into argv tokens without consuming Windows backslashes.

    Returns None if unquoted shell metacharacters, wildcards, or malformed quotes are present,
    indicating the command requires shell interpretation.
    """
    tokens: List[str] = []
    current: List[str] = []
    in_token = False
    quote_char: Optional[str] = None
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        if quote_char is not None:
            if ch == "\\" and quote_char == '"' and i + 1 < n and command[i + 1] == '"':
                current.append('"')
                i += 2
                continue
            if ch == quote_char:
                quote_char = None
                i += 1
                continue
            current.append(ch)
            i += 1
            continue

        if ch in _SHELL_META_CHARS or ch in {"*", "?"}:
            return None
        if ch in {'"', "'"}:
            quote_char = ch
            in_token = True
            i += 1
            continue
        if ch.isspace():
            if in_token:
                tokens.append("".join(current))
                current = []
                in_token = False
            i += 1
            continue

        current.append(ch)
        in_token = True
        i += 1

    if quote_char is not None:
        return None
    if in_token:
        tokens.append("".join(current))
    return tokens if tokens else None


def _try_build_direct_argv(command: str) -> Optional[List[str]]:
    """Return a resolved direct argument vector [exe, ...] when shell interpretation is unnecessary."""
    tokens = _split_direct_command_tokens(command.strip())
    if not tokens:
        return None

    raw_exe = tokens[0]
    exe_name = Path(raw_exe).name.lower()
    if exe_name not in _SAFE_DIRECT_EXECUTABLES:
        return None

    # Only resolve unqualified tool names cleanly (avoid arbitrary unvalidated executable paths)
    if Path(raw_exe).name != raw_exe:
        return None

    resolved_exe: Optional[str] = None
    if exe_name in {"python", "python.exe", "python3", "python3.exe"}:
        resolved_exe = sys.executable
    elif exe_name in {"pytest", "pytest.exe"}:
        if importlib.util.find_spec("pytest") is not None:
            return [sys.executable, "-m", "pytest", *tokens[1:]]
        venv_pytest = Path(sys.executable).with_name(
            "pytest.exe" if os.name == "nt" else "pytest"
        )
        if venv_pytest.is_file():
            resolved_exe = str(venv_pytest)
        else:
            resolved_exe = shutil.which("pytest")
    else:
        resolved_exe = shutil.which(exe_name)

    if not resolved_exe:
        return None
    return [resolved_exe, *tokens[1:]]


def _safe_close_stream(stream: Optional[Any], thread: Optional[threading.Thread]) -> None:
    """Safely close a stream only if its reader thread has finished, avoiding lock deadlocks."""
    if stream is None or getattr(stream, "closed", False):
        return
    if thread is not None and thread.is_alive():
        # Do not perform an unbounded blocking close while another thread may hold the lock
        return
    try:
        stream.close()
    except Exception:
        pass


class _BoundedStreamCollector:
    """Threaded collector that drains a stream without exceeding memory bounds.

    Uses non-blocking availability checks (PeekNamedPipe on Windows, select on Unix)
    when reading from OS pipe handles to ensure that teardown can never block indefinitely
    inside an uninterruptible kernel read.
    """

    def __init__(self, stream: IO[bytes], max_bytes: int = 16384) -> None:
        self.stream = stream
        self.max_bytes = max_bytes
        self.head_capacity = max_bytes // 2
        self.tail_capacity = max_bytes - self.head_capacity
        self.head_buffer = bytearray()
        self.tail_buffer: collections.deque[int] = collections.deque(maxlen=self.tail_capacity)
        self.total_bytes = 0
        self.error: Optional[Exception] = None
        self.closed_by_teardown = False
        self.stop_event = threading.Event()

        # Try to resolve underlying native file descriptor and OS handle
        self._fd: Optional[int] = None
        self._os_handle: Optional[int] = None
        self._is_windows = os.name == "nt"

        try:
            fd_val = stream.fileno()
            if isinstance(fd_val, int) and fd_val >= 0:
                self._fd = fd_val
                if self._is_windows:
                    import msvcrt
                    self._os_handle = msvcrt.get_osfhandle(fd_val)
        except (io.UnsupportedOperation, AttributeError, OSError, ValueError):
            self._fd = None
            self._os_handle = None

    def stop(self) -> None:
        """Signal the stream collector loop to stop reading."""
        self.closed_by_teardown = True
        self.stop_event.set()

    def close_stream(self) -> None:
        """Safely attempt to stop the collector without unbounded blocking close."""
        self.stop()

    def _read_chunk(self) -> Optional[bytes]:
        """Read a single chunk from the stream using non-blocking checks when available.

        Returns:
            bytes: Chunk of bytes read (empty b"" indicates EOF).
            None: No data currently available (caller should continue if not stopped).
        """
        # 1. Native Windows pipe via PeekNamedPipe
        if self._is_windows and self._os_handle is not None and _kernel32 is not None:
            avail = wintypes.DWORD(0)
            ctypes.set_last_error(0)
            if hasattr(_kernel32, "SetLastError"):
                _kernel32.SetLastError(0)
            res = _kernel32.PeekNamedPipe(
                self._os_handle, None, 0, None, ctypes.byref(avail), None
            )
            if not res:
                err_code = ctypes.GetLastError() or ctypes.get_last_error()
                # Expected pipe termination / EOF error codes on Windows:
                # 109: ERROR_BROKEN_PIPE (pipe ended by peer)
                # 232: ERROR_NO_DATA (pipe is being closed)
                # 233: ERROR_PIPE_NOT_CONNECTED (no process on other end)
                # 38:  ERROR_HANDLE_EOF (reached end of file)
                if err_code in (109, 232, 233, 38):
                    return b""
                if self.closed_by_teardown or self.stop_event.is_set():
                    return b""
                raise ctypes.WinError(err_code)
            if avail.value > 0:
                read_size = min(avail.value, 4096)
                assert self._fd is not None
                return os.read(self._fd, read_size)
            else:
                self.stop_event.wait(timeout=0.02)
                return None

        # 2. Native Unix pipe via select
        if not self._is_windows and self._fd is not None:
            import select
            r_ready, _, _ = select.select([self._fd], [], [], 0.02)
            if r_ready:
                chunk = os.read(self._fd, 4096)
                return chunk  # b"" indicates EOF
            else:
                self.stop_event.wait(timeout=0.02)
                return None

        # 3. Fallback for non-file/mock streams without native OS descriptors
        return self.stream.read(4096)

    def collect(self) -> None:
        """Continuously read from stream until EOF or stopped."""
        try:
            while not self.stop_event.is_set():
                chunk = self._read_chunk()
                if chunk is None:
                    continue
                if not chunk:
                    break

                chunk_len = len(chunk)
                self.total_bytes += chunk_len

                # Fill head buffer up to capacity
                if len(self.head_buffer) < self.head_capacity:
                    available = self.head_capacity - len(self.head_buffer)
                    self.head_buffer.extend(chunk[:available])
                    tail_slice = chunk[available:]
                else:
                    tail_slice = chunk

                # Push remaining bytes to sliding tail deque
                if tail_slice:
                    self.tail_buffer.extend(tail_slice)
        except (KeyboardInterrupt, SystemExit):
            raise
        except (ValueError, OSError) as err:
            if not self.closed_by_teardown and not self.stop_event.is_set():
                self.error = err
        except Exception as err:
            if not self.closed_by_teardown and not self.stop_event.is_set():
                self.error = err

    def get_text(self) -> str:
        """Decode and format collected bytes with explicit truncation marker if needed."""
        if self.total_bytes <= self.max_bytes:
            combined = bytes(self.head_buffer) + bytes(self.tail_buffer)
            return combined.decode("utf-8", errors="replace")

        head_text = bytes(self.head_buffer).decode("utf-8", errors="replace")
        tail_text = bytes(self.tail_buffer).decode("utf-8", errors="replace")
        marker = (
            f"\n... [output truncated: total {self.total_bytes:,} bytes, "
            f"showing first {len(self.head_buffer):,} and last {len(self.tail_buffer):,} bytes] ...\n"
        )
        return head_text + marker + tail_text


class _ProcessLifecycleManager:
    """Manages process groups and process trees across Windows and Unix platforms.

    On Windows, uses Job Objects to contain child and descendant processes.

    Process-Assignment Race Consideration:
        On Windows, a newly spawned process begins running immediately upon creation
        via subprocess.Popen before it can be assigned to the Job Object. If the process
        spawns children in the microseconds prior to AssignProcessToJobObject, those
        early descendants will not be contained within the Job Object. While the window
        is extremely narrow, post-spawn assignment is not strictly race-free without
        low-level suspended process creation (CREATE_SUSPENDED). When Job Object assignment
        fails or early descendants escape, the implementation falls back to taskkill /T
        tree termination and bounded stream teardown.
    """

    def __init__(self) -> None:
        self._job: Optional[int] = None
        self._proc: Optional[Any] = None
        self._is_windows = os.name == "nt"
        self.job_created: bool = False
        self.job_configured: bool = False
        self.process_assigned: bool = False
        self.assignment_error: Optional[str] = None

        if self._is_windows and _kernel32 is not None:
            try:
                job = _kernel32.CreateJobObjectW(None, None)
                if job:  # Nonzero return indicates success
                    self.job_created = True
                    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    configured = _kernel32.SetInformationJobObject(
                        job,
                        JobObjectExtendedLimitInformation,
                        ctypes.byref(info),
                        ctypes.sizeof(info),
                    )
                    if configured:  # Nonzero return indicates success
                        self.job_configured = True
                        self._job = job
                    else:
                        _kernel32.CloseHandle(job)
                        self._job = None
            except Exception:
                self._job = None

    def attach(self, proc: Any) -> bool:
        """Attach spawned process to lifecycle manager.

        Returns True if process was successfully assigned to the Job Object (or attached
        on Unix), or False if assignment failed or Job Object is unavailable.
        """
        self._proc = proc
        if not self._is_windows:
            return True

        if self._job is None:
            self.assignment_error = "Job object not available or not configured."
            return False

        try:
            handle = getattr(proc, "_handle", None)
            if handle is None:
                self.assignment_error = "Process does not expose a native OS handle."
                return False

            h_val = int(handle)
            if not h_val:
                self.assignment_error = "Process handle is invalid (0)."
                return False

            success = _kernel32.AssignProcessToJobObject(self._job, h_val)
            if success:  # Nonzero return indicates success
                self.process_assigned = True
                self.assignment_error = None
                return True
            else:
                err_code = ctypes.GetLastError()
                poll_fn = getattr(proc, "poll", None)
                proc_exited = poll_fn() is not None if callable(poll_fn) else False
                if proc_exited:
                    self.assignment_error = (
                        f"Process exited before Job Object assignment (WinError {err_code})."
                    )
                else:
                    self.assignment_error = (
                        f"Failed to assign process to Job Object (WinError {err_code})."
                    )
                return False
        except Exception as err:
            self.assignment_error = f"Exception during Job Object assignment: {err}"
            return False

    def terminate_tree(self) -> bool:
        """Perform a best-effort termination attempt of the process and its descendants.

        Attempts termination via Windows Job Object, taskkill /F /T fallback on Windows,
        or process-group SIGKILL on Unix, followed by a bounded wait on the root process.

        Returns:
            bool: True if no process was attached or if the root process is confirmed
            to have exited (proc.poll() is not None); False if termination could not be
            confirmed or the process remains active.
        """
        if self._proc is None:
            return True

        terminated_via_job = False

        if self._is_windows:
            if self._job is not None and self.process_assigned and _kernel32 is not None:
                try:
                    res = _kernel32.TerminateJobObject(self._job, 0)
                    if res:  # Nonzero return indicates success
                        terminated_via_job = True
                except Exception:
                    terminated_via_job = False

            # If Job Object termination failed or was not available/assigned, attempt fallback
            if not terminated_via_job:
                try:
                    pid = getattr(self._proc, "pid", None)
                    if pid is not None:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5.0,
                            check=False,
                        )
                except Exception:
                    pass

                try:
                    kill_fn = getattr(self._proc, "kill", None)
                    if callable(kill_fn):
                        kill_fn()
                except Exception:
                    pass
        else:
            try:
                pid = getattr(self._proc, "pid", None)
                if pid is not None:
                    os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, OSError, AttributeError):
                try:
                    kill_fn = getattr(self._proc, "kill", None)
                    if callable(kill_fn):
                        kill_fn()
                except Exception:
                    pass

        try:
            wait_fn = getattr(self._proc, "wait", None)
            if callable(wait_fn):
                wait_fn(timeout=2.0)
        except Exception:
            pass

        poll_fn = getattr(self._proc, "poll", None)
        if callable(poll_fn):
            try:
                res = poll_fn()
                return res is not None
            except Exception:
                return False

        return False

    def close(self) -> None:
        """Release underlying system resources (e.g. Job Object handle)."""
        if self._is_windows and self._job is not None and _kernel32 is not None:
            try:
                _kernel32.CloseHandle(self._job)
            except Exception:
                pass
            self._job = None


class RunCommandTool(BaseTool):
    """Tool for executing shell commands within workspace boundaries."""

    name = "run_command"
    description = (
        "Execute a shell command in the workspace. Captures stdout and stderr, "
        "enforces execution timeout, and reports the process exit code."
    )
    args_schema = RunCommandArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        default_timeout: float = 30.0,
        validator: Optional[WorkspacePathValidator] = None,
        policy: Optional[ApprovalPolicy] = None,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )
        if default_timeout <= 0:
            raise ToolArgumentError("default_timeout must be greater than zero.")
        self.default_timeout = default_timeout
        self.policy = policy if policy is not None else ApprovalPolicy()

    def _terminate_process_tree(
        self,
        proc: subprocess.Popen[bytes],
        lifecycle: Optional[_ProcessLifecycleManager] = None,
    ) -> None:
        """Terminate the process and all child processes spawned by it."""
        if lifecycle is not None:
            lifecycle.terminate_tree()
            return

        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass

    def execute(
        self,
        command: str,
        cwd: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Execute command via direct argv (when safe) or shell with bounded capture."""
        if not command or not command.strip():
            raise ToolArgumentError("Command cannot be empty or whitespace-only.")

        # Validate working directory explicitly; never silently fall back on invalid non-empty cwd
        if cwd is not None and str(cwd).strip():
            cwd_str = str(cwd).strip()
            resolved_cwd = self.validator.validate_path(cwd_str, must_exist=True, must_be_dir=False)
            if not resolved_cwd.is_dir():
                try:
                    parent_rel = resolved_cwd.parent.relative_to(self.validator.workspace_root)
                    suggested = "." if str(parent_rel) in {"", "."} else str(parent_rel)
                except ValueError:
                    suggested = "."
                raise ToolExecutionError(
                    f"Path is not a directory: '{cwd}'. "
                    f"Pass a directory path for 'cwd' (e.g. cwd='.' or cwd='{suggested}'), "
                    f"and pass the script/file inside 'command' instead (e.g. 'python {cwd_str}')."
                )
            exec_dir = resolved_cwd
        else:
            exec_dir = self.validator.workspace_root

        # Non-bypassable policy gate prior to process launch
        policy_decision = self.policy.evaluate(
            self.name, {"command": command, "cwd": cwd}
        )
        if policy_decision.decision == ApprovalDecision.DENY:
            self._last_outcome_meta = {
                "error_category": ToolErrorCategory.POLICY_DENIED,
                "approval_decision": ApprovalDecision.DENY.value,
                "rule_id": policy_decision.rule_id,
            }
            raise WorkspaceSecurityError(
                f"Command denied by security policy ({policy_decision.rule_id}): {policy_decision.reason}"
            )

        # Timeout policy enforcement
        if timeout is not None:
            if timeout <= 0:
                raise ToolArgumentError("Timeout must be greater than zero.")
            if timeout > self.default_timeout:
                raise ToolArgumentError(
                    f"Requested timeout ({timeout}s) cannot exceed configured maximum ({self.default_timeout}s)."
                )
            effective_timeout = timeout
        else:
            effective_timeout = self.default_timeout

        # Prefer direct argument-vector execution when shell interpretation is unnecessary
        direct_argv = _try_build_direct_argv(command)
        if direct_argv is not None:
            cmd_args = direct_argv
            execution_mode = "direct_argv"
        elif os.name == "nt":
            powershell = shutil.which("powershell.exe") or "powershell.exe"
            wrapped_cmd = f"{command}\nif ($LASTEXITCODE -ne $null -and $LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}"
            cmd_args = [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                wrapped_cmd,
            ]
            execution_mode = "shell"
        else:
            cmd_args = ["/bin/sh", "-c", command]
            execution_mode = "shell"

        lifecycle = _ProcessLifecycleManager()
        timed_out = False
        cleanup_failed = False
        cleanup_error_msg = ""

        proc: Optional[subprocess.Popen[bytes]] = None
        stdout_collector: Optional[_BoundedStreamCollector] = None
        stderr_collector: Optional[_BoundedStreamCollector] = None
        stdout_thread: Optional[threading.Thread] = None
        stderr_thread: Optional[threading.Thread] = None

        try:
            try:
                proc = subprocess.Popen(
                    cmd_args,
                    cwd=str(exec_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                    start_new_session=True if os.name != "nt" else False,
                )
            except FileNotFoundError as err:
                self._last_outcome_meta = {
                    "error_category": ToolErrorCategory.LAUNCH_FAILURE,
                    "execution_mode": execution_mode,
                }
                raise ToolExecutionError(
                    f"Command executable not found ({cmd_args[0]}): {err}", cause=err
                ) from err
            except OSError as err:
                self._last_outcome_meta = {
                    "error_category": ToolErrorCategory.LAUNCH_FAILURE,
                    "execution_mode": execution_mode,
                }
                raise ToolExecutionError(
                    f"Failed to launch command process: {err}", cause=err
                ) from err

            lifecycle.attach(proc)

            if proc.stdout is None or proc.stderr is None:
                raise ToolExecutionError("Process stdout/stderr pipes could not be initialized.")

            stdout_collector = _BoundedStreamCollector(proc.stdout)
            stderr_collector = _BoundedStreamCollector(proc.stderr)

            stdout_thread = threading.Thread(target=stdout_collector.collect, daemon=True)
            stderr_thread = threading.Thread(target=stderr_collector.collect, daemon=True)

            try:
                stdout_thread.start()
                stderr_thread.start()
            except Exception as err:
                raise ToolExecutionError(
                    f"Failed to start stream reader threads: {err}", cause=err
                ) from err

            try:
                proc.wait(timeout=effective_timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                lifecycle.terminate_tree()
            except (KeyboardInterrupt, SystemExit):
                lifecycle.terminate_tree()
                raise
            except Exception:
                lifecycle.terminate_tree()
                raise
        finally:
            # 1. Ensure the direct parent process has exited
            if proc is not None and proc.poll() is None:
                lifecycle.terminate_tree()

            # 2. Allow collectors a brief window to drain EOF if pipes were not inherited
            if stdout_thread is not None and stdout_thread.is_alive():
                stdout_thread.join(timeout=0.2)
            if stderr_thread is not None and stderr_thread.is_alive():
                stderr_thread.join(timeout=0.2)

            # 3. If collector threads are still alive, signal stop and terminate process tree
            if (stdout_thread is not None and stdout_thread.is_alive()) or (
                stderr_thread is not None and stderr_thread.is_alive()
            ):
                lifecycle.terminate_tree()
                if stdout_collector is not None:
                    stdout_collector.stop()
                if stderr_collector is not None:
                    stderr_collector.stop()

                if stdout_thread is not None and stdout_thread.is_alive():
                    stdout_thread.join(timeout=1.0)
                if stderr_thread is not None and stderr_thread.is_alive():
                    stderr_thread.join(timeout=1.0)

            # 4. Check thread liveness after all teardown attempts
            alive_threads: List[str] = []
            if stdout_thread is not None and stdout_thread.is_alive():
                alive_threads.append("stdout")
            if stderr_thread is not None and stderr_thread.is_alive():
                alive_threads.append("stderr")
            if alive_threads:
                cleanup_failed = True
                cleanup_error_msg = (
                    f"Command execution cleanup failed: reader thread(s) [{', '.join(alive_threads)}] "
                    "could not be terminated."
                )

            # 5. Safely close stream handles ONLY if the respective reader thread is not running
            if proc is not None:
                _safe_close_stream(proc.stdout, stdout_thread)
                _safe_close_stream(proc.stderr, stderr_thread)

            # 6. Release Job Object handle / lifecycle resources
            lifecycle.close()

            # 7. Preserve original execution exception if cleanup also fails
            if cleanup_failed:
                active_exc = sys.exc_info()[1]
                if active_exc is None:
                    raise ToolExecutionError(cleanup_error_msg)

        if cleanup_failed:
            raise ToolExecutionError(cleanup_error_msg)

        # Check for collector read errors
        if stdout_collector is not None and stdout_collector.error is not None:
            raise ToolExecutionError(
                f"Failed to read stdout stream: {stdout_collector.error}",
                cause=stdout_collector.error,
            ) from stdout_collector.error

        if stderr_collector is not None and stderr_collector.error is not None:
            raise ToolExecutionError(
                f"Failed to read stderr stream: {stderr_collector.error}",
                cause=stderr_collector.error,
            ) from stderr_collector.error

        if timed_out:
            self._last_outcome_meta = {
                "error_category": ToolErrorCategory.TIMEOUT,
                "execution_mode": execution_mode,
            }
            raise ToolExecutionError(
                f"Command timed out after {effective_timeout:.1f} seconds. Process was terminated."
            )

        # Only read collector buffers after verifying all threads have terminated
        stdout_text = stdout_collector.get_text().strip() if stdout_collector is not None else ""
        stderr_text = stderr_collector.get_text().strip() if stderr_collector is not None else ""

        stdout_truncated = (
            stdout_collector is not None and stdout_collector.total_bytes > stdout_collector.max_bytes
        )
        stderr_truncated = (
            stderr_collector is not None and stderr_collector.total_bytes > stderr_collector.max_bytes
        )

        returncode = proc.returncode if proc is not None else -1
        self._last_outcome_meta = {
            "exit_code": returncode,
            "truncated": bool(stdout_truncated or stderr_truncated),
            "execution_mode": execution_mode,
            "approval_decision": policy_decision.decision.value,
        }
        outcome = "Command Succeeded" if returncode == 0 else "Command Failed"
        result_parts = [f"Exit Code: {returncode} ({outcome})"]
        if stdout_text:
            result_parts.append(f"--- STDOUT ---\n{stdout_text}")
        else:
            result_parts.append("--- STDOUT ---\n(no output)")

        if stderr_text:
            result_parts.append(f"--- STDERR ---\n{stderr_text}")

        return "\n\n".join(result_parts)


# ===========================================================================
# 5. CreateDirectoryTool
# ===========================================================================

class CreateDirectoryArgs(BaseModel):
    """Arguments for creating a directory in the workspace."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        ...,
        description=(
            "Path of the directory/folder to create, relative to workspace root or within workspace. "
            "Use this tool only when the requested target is a directory or folder. "
            "Do not pass regular file paths such as README.md, main.py, config.json, or requirements.txt. "
            "Use write_file to create regular files. A file can be created directly inside a directory "
            "using write_file, which creates parent directories automatically when create_parents=True."
        ),
    )
    parents: bool = Field(
        default=True,
        description="Whether to create missing parent directories automatically (default: True).",
    )
    exist_ok: bool = Field(
        default=False,
        description="Whether an existing directory is accepted without error (default: False).",
    )


class CreateDirectoryTool(BaseTool):
    """Tool for creating directory structures within the workspace."""

    name = "create_directory"
    description = (
        "Create a directory or folder structure in the workspace. This tool creates directories, not files. "
        "Never use this tool for requested files (such as README.md, main.py, config.json, or requirements.txt). "
        "Use write_file for creating regular files inside existing or missing parent directories. "
        "Supports automatic parent directory creation (parents=True) and accepting pre-existing directories (exist_ok=True)."
    )
    args_schema = CreateDirectoryArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )

    def execute(
        self,
        path: str,
        parents: bool = True,
        exist_ok: bool = False,
    ) -> str:
        """Create a directory with parent support and existence handling."""
        resolved = self.validator.validate_path(path, must_exist=False)

        if resolved.exists():
            if not resolved.is_dir():
                raise ToolExecutionError(
                    f"Cannot create directory '{path}': target exists and is a file."
                )
            if not exist_ok:
                raise ToolExecutionError(
                    f"Directory '{path}' already exists and exist_ok is False. To accept an existing directory without error, call create_directory with exist_ok=True."
                )
            rel_path = resolved.relative_to(self.validator.workspace_root)
            return f"Directory '{rel_path}' already exists."

        # Check if any existing ancestor between workspace_root and target is a regular file
        curr = resolved.parent
        while curr != self.validator.workspace_root and curr != curr.parent:
            if curr.exists() and not curr.is_dir():
                rel_ancestor = curr.relative_to(self.validator.workspace_root)
                raise ToolExecutionError(
                    f"Cannot create directory '{path}': ancestor path '{rel_ancestor}' exists and is a regular file, not a directory."
                )
            curr = curr.parent

        if not parents and not resolved.parent.exists():
            raise ToolExecutionError(
                f"Cannot create directory '{path}': parent directory does not exist and parents is False."
            )

        try:
            resolved.mkdir(parents=parents, exist_ok=exist_ok)
        except FileExistsError as err:
            if resolved.is_file():
                raise ToolExecutionError(
                    f"Cannot create directory '{path}': target exists and is a file.",
                    cause=err,
                ) from err
            raise ToolExecutionError(
                f"Directory '{path}' already exists and exist_ok is False.",
                cause=err,
            ) from err
        except FileNotFoundError as err:
            raise ToolExecutionError(
                f"Cannot create directory '{path}': parent directory does not exist.",
                cause=err,
            ) from err
        except OSError as err:
            raise ToolExecutionError(
                f"Failed to create directory '{path}': {err}",
                cause=err,
            ) from err

        if not resolved.is_dir():
            raise ToolExecutionError(
                f"Failed to create directory '{path}': directory was not created."
            )

        rel_path = resolved.relative_to(self.validator.workspace_root)
        return f"Successfully created directory '{rel_path}'."


# ===========================================================================
# 6. EditFileTool & SearchFilesTool
# ===========================================================================

class EditFileArgs(BaseModel):
    """Arguments for deterministic exact-match text edits in an existing file."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        ...,
        description="Relative path to the existing file in the workspace to edit.",
    )
    old_text: str = Field(
        ...,
        min_length=1,
        description="Exact existing text block to replace (must be non-empty).",
    )
    new_text: str = Field(
        ...,
        description="Replacement text content.",
    )
    replace_all: bool = Field(
        default=False,
        description="Replace every matching occurrence instead of requiring a unique match (default: False).",
    )
    start_line: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional 1-based inclusive start line bounding where old_text is matched.",
    )
    end_line: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional 1-based inclusive end line bounding where old_text is matched.",
    )
    validate_syntax: Optional[bool] = Field(
        default=None,
        description="Optional override for pre-commit syntax validation (.py, .js/.mjs/.cjs).",
    )


class EditFileTool(BaseTool):
    """Tool for applying deterministic, syntax-validated, atomic text edits to existing files."""

    name = "edit_file"
    description = (
        "Edit an existing file in the workspace via deterministic exact-match text replacement "
        "(old_text -> new_text). Rejects missing targets, identical replacements, and ambiguous "
        "multi-matches unless replace_all=True or bounded by start_line/end_line. Enforces pre-commit "
        "syntax validation and atomic file replacement."
    )
    args_schema = EditFileArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
        enable_syntax_validation: bool = True,
        syntax_validation_timeout: float = 10.0,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )
        self.enable_syntax_validation = bool(enable_syntax_validation)
        self.syntax_validation_timeout = float(syntax_validation_timeout)

    def execute(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        validate_syntax: Optional[bool] = None,
    ) -> str:
        """Locate exact target text cleanly, validate syntax, and atomically commit update."""
        if start_line is not None and end_line is not None and end_line < start_line:
            raise ToolArgumentError(
                f"Invalid line range: end_line ({end_line}) cannot be less than start_line ({start_line})."
            )
        if not old_text:
            raise ToolArgumentError("Argument 'old_text' cannot be empty.")

        target_path = self.validator.validate_path(path, must_exist=False)
        if not target_path.exists():
            self._last_outcome_meta = {
                "path": str(path),
                "error_category": ToolErrorCategory.NOT_FOUND,
            }
            raise ToolExecutionError(
                f"Cannot edit '{path}': file does not exist in workspace. Use write_file to create new files."
            )
        if target_path.is_dir():
            raise ToolExecutionError(
                f"Cannot edit '{path}': target is a directory, not a regular file."
            )

        if old_text == new_text:
            raise ToolExecutionError(
                f"No changes applied to '{path}': 'old_text' and 'new_text' are identical."
            )

        try:
            raw_bytes = target_path.read_bytes()
        except OSError as err:
            raise ToolExecutionError(
                f"Failed to read '{path}': {err}", cause=err
            ) from err

        if b"\x00" in raw_bytes[:1024]:
            raise ToolExecutionError(
                f"File '{path}' appears to be a binary file and cannot be edited as text."
            )

        encoding = "utf-8-sig" if raw_bytes.startswith(b"\xef\xbb\xbf") else "utf-8"
        try:
            content = raw_bytes.decode(encoding)
        except UnicodeDecodeError as err:
            raise ToolExecutionError(
                f"Failed to decode '{path}' as {encoding}: {err}", cause=err
            ) from err

        eff_start = start_line if start_line is not None else 1
        if start_line is None and end_line is None:
            prefix = ""
            region = content
            suffix = ""
        else:
            lines = content.splitlines(keepends=True)
            total_lines = len(lines)
            eff_end = end_line if end_line is not None else total_lines
            if eff_start > total_lines:
                raise ToolExecutionError(
                    f"Invalid line range for '{path}': start_line ({eff_start}) exceeds total line count ({total_lines})."
                )
            if eff_end > total_lines:
                raise ToolExecutionError(
                    f"Invalid line range for '{path}': end_line ({eff_end}) exceeds total line count ({total_lines})."
                )
            prefix = "".join(lines[: eff_start - 1])
            region = "".join(lines[eff_start - 1 : eff_end])
            suffix = "".join(lines[eff_end:])

        def _find_match_lines(haystack: str, needle: str, base_line: int = 1) -> List[int]:
            found: List[int] = []
            pos = haystack.find(needle)
            while pos != -1 and len(found) < 10:
                found.append(base_line + haystack[:pos].count("\n"))
                pos = haystack.find(needle, pos + len(needle))
            return found

        eff_old = old_text
        eff_new = new_text
        occurrences = region.count(eff_old)
        if (
            occurrences == 0
            and "\r\n" in region
            and "\r\n" not in eff_old
            and "\n" in eff_old
        ):
            crlf_old = eff_old.replace("\n", "\r\n")
            crlf_cnt = region.count(crlf_old)
            if crlf_cnt > 0:
                eff_old = crlf_old
                eff_new = eff_new.replace("\n", "\r\n")
                occurrences = crlf_cnt

        if occurrences == 0:
            self._last_outcome_meta = {
                "path": str(path),
                "error_category": ToolErrorCategory.NOT_FOUND,
            }
            detail_hint = ""
            if start_line is not None or end_line is not None:
                outside_lines = _find_match_lines(content, eff_old, base_line=1)
                if outside_lines:
                    detail_hint = (
                        f" Note: matching text was found outside lines {eff_start}..{eff_end} "
                        f"at line(s): {outside_lines}."
                    )
                else:
                    region_lines = region.splitlines()
                    preview_lines = [
                        f"{eff_start + i}: {ln[:120]}"
                        for i, ln in enumerate(region_lines[:5])
                    ]
                    if preview_lines:
                        detail_hint = (
                            f" Searched lines {eff_start}..{eff_end}: "
                            + " | ".join(preview_lines)
                        )
            raise ToolExecutionError(
                f"Edit failed in '{path}': exact target 'old_text' was not found."
                f"{detail_hint} Inspect current file lines with read_file(include_line_numbers=True) before retrying."
            )

        if occurrences > 1 and not replace_all:
            match_lines = _find_match_lines(region, eff_old, base_line=eff_start)
            raise ToolExecutionError(
                f"Ambiguous edit target in '{path}': 'old_text' matches {occurrences} occurrences "
                f"(at line(s): {match_lines}). "
                "Include unique surrounding context, bound with start_line/end_line, or set replace_all=True."
            )

        if replace_all:
            new_region = region.replace(eff_old, eff_new)
            replaced = occurrences
        else:
            new_region = region.replace(eff_old, eff_new, 1)
            replaced = 1

        new_content = prefix + new_region + suffix

        should_validate = (
            self.enable_syntax_validation
            if validate_syntax is None
            else bool(validate_syntax)
        )
        syntax_res = validate_source_syntax(
            target_path,
            new_content,
            workspace_root=self.validator.workspace_root,
            enabled=should_validate,
            timeout=self.syntax_validation_timeout,
        )
        if syntax_res.status == SyntaxStatus.INVALID:
            self._last_outcome_meta = {
                "path": str(path),
                "error_category": ToolErrorCategory.SYNTAX_ERROR,
                "syntax_status": syntax_res.status.value,
            }
            raise ToolExecutionError(
                f"Pre-commit syntax validation rejected edit to '{path}': {syntax_res.error_message} "
                "Target file was not modified."
            )

        _atomic_commit_file(
            target_path,
            new_content,
            overwrite=True,
            validator=self.validator,
            raw_path=path,
            create_parents=False,
            encoding=encoding,
        )

        rel_path = target_path.relative_to(self.validator.workspace_root)
        self._last_outcome_meta = {
            "path": str(rel_path),
            "syntax_status": syntax_res.status.value,
            "replacements": replaced,
        }
        msg = f"Successfully edited '{rel_path}': replaced {replaced} occurrence(s)."
        if syntax_res.status == SyntaxStatus.UNAVAILABLE:
            msg += f" Syntax Check: unavailable ({syntax_res.error_message})"
        return msg


class SearchFilesArgs(BaseModel):
    """Arguments for bounded workspace text and regex search."""

    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(
        ...,
        min_length=1,
        description="Search string or regular expression pattern.",
    )
    path: str = Field(
        default=".",
        description="Relative file or directory path within the workspace to search (default: '.').",
    )
    file_glob: Optional[str] = Field(
        default=None,
        description="Optional filename or relative glob filter (e.g. '*.py', 'src/*.py').",
    )
    regex: bool = Field(
        default=False,
        description="Interpret pattern as a regular expression when True (default: False).",
    )
    case_sensitive: bool = Field(
        default=False,
        description="Match case sensitively when True (default: False).",
    )
    max_results: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum matching lines to return (1 to 500, default: 50).",
    )


class SearchFilesTool(BaseTool):
    """Read-only bounded search across workspace text files with traversal and symlink safety."""

    name = "search_files"
    description = (
        "Search text files in the workspace for a literal substring or bounded regular expression. "
        "Supports relative scope path, file_glob filtering, case sensitivity, and max_results caps "
        "while automatically skipping binaries, unsafe symlinks/junctions, and ignored directories "
        "(.venv, .git, node_modules, traces, .backups, .yok_ai)."
    )
    args_schema = SearchFilesArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
        default_max_results: int = 50,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )
        self.default_max_results = default_max_results

    @staticmethod
    def _validate_glob_filter(file_glob: str) -> str:
        """Ensure file_glob filter cannot reference parent escapes, drives, or root paths."""
        cleaned = file_glob.strip()
        if not cleaned:
            raise ToolArgumentError("Argument 'file_glob' cannot be empty or whitespace-only.")
        if "\x00" in cleaned or ":" in cleaned:
            raise WorkspaceSecurityError(
                f"Invalid characters in file_glob filter: '{file_glob}'"
            )
        normalized = cleaned.replace("\\", "/")
        if normalized.startswith("/") or normalized.startswith("//"):
            raise WorkspaceSecurityError(
                f"Absolute or UNC file_glob patterns are forbidden: '{file_glob}'"
            )
        if ".." in normalized.split("/"):
            raise WorkspaceSecurityError(
                f"Parent-directory traversal in file_glob is forbidden: '{file_glob}'"
            )
        return normalized

    @staticmethod
    def _compile_pattern(pattern: str, *, regex: bool, case_sensitive: bool) -> re.Pattern[str]:
        """Compile literal or bounded regex search pattern safely."""
        if not pattern:
            raise ToolArgumentError("Search pattern cannot be empty.")
        flags = 0 if case_sensitive else re.IGNORECASE
        if not regex:
            return re.compile(re.escape(pattern), flags=flags)

        if len(pattern) > 500:
            raise ToolArgumentError(
                "Regular expression pattern exceeds maximum length of 500 characters."
            )
        if _NESTED_QUANTIFIER_RE.search(pattern):
            raise ToolArgumentError(
                "Potentially unsafe nested quantifier in regular expression; simplify pattern or set regex=False."
            )
        try:
            return re.compile(pattern, flags=flags)
        except re.error as err:
            raise ToolArgumentError(f"Invalid regular expression '{pattern}': {err}") from err

    @staticmethod
    def _matches_glob(rel_path: Path, filename: str, glob_pattern: Optional[str]) -> bool:
        """Check whether candidate file matches normalized glob against filename or workspace-relative path."""
        if not glob_pattern:
            return True
        rel_posix = rel_path.as_posix()
        return (
            fnmatch.fnmatch(filename, glob_pattern)
            or fnmatch.fnmatch(rel_posix, glob_pattern)
            or (
                glob_pattern.startswith("**/")
                and fnmatch.fnmatch(filename, glob_pattern[3:])
            )
        )

    def execute(
        self,
        pattern: str,
        path: str = ".",
        file_glob: Optional[str] = None,
        regex: bool = False,
        case_sensitive: bool = False,
        max_results: Optional[int] = None,
    ) -> str:
        """Search workspace files cleanly within configured match, size, and traversal bounds."""
        effective_max = (
            max_results if max_results is not None else self.default_max_results
        )
        glob_clean = self._validate_glob_filter(file_glob) if file_glob is not None else None
        compiled = self._compile_pattern(
            pattern, regex=regex, case_sensitive=case_sensitive
        )

        search_target = self.validator.validate_path(path, must_exist=True)
        rel_scope = search_target.relative_to(self.validator.workspace_root)

        candidate_files: List[Path] = []
        skipped_links = 0
        skipped_unreadable = 0

        if search_target.is_file():
            if not is_reparse_point(search_target):
                candidate_files.append(search_target)
        else:
            for dirpath, dirnames, filenames in os.walk(search_target, followlinks=False):
                current_dir = Path(dirpath)
                kept_dirs: List[str] = []
                for d in sorted(dirnames):
                    if d in DEFAULT_SEARCH_IGNORED_DIRS:
                        continue
                    sub_dir = current_dir / d
                    try:
                        if is_reparse_point(sub_dir):
                            skipped_links += 1
                            continue
                    except WorkspaceSecurityError:
                        skipped_unreadable += 1
                        continue
                    kept_dirs.append(d)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    fpath = current_dir / fname
                    try:
                        if is_reparse_point(fpath):
                            skipped_links += 1
                            continue
                        resolved_file = fpath.resolve()
                        if not self.validator._is_contained(resolved_file):
                            skipped_links += 1
                            continue
                        rel_file = resolved_file.relative_to(self.validator.workspace_root)
                    except (OSError, WorkspaceSecurityError):
                        skipped_unreadable += 1
                        continue

                    if self._matches_glob(rel_file, fname, glob_clean):
                        candidate_files.append(resolved_file)

        matches: List[str] = []
        truncated = False
        files_scanned = 0

        for fpath in candidate_files:
            try:
                if fpath.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    skipped_unreadable += 1
                    continue
                with open(fpath, "rb") as f:
                    raw = f.read(_MAX_SEARCH_FILE_BYTES + 1)
                if len(raw) > _MAX_SEARCH_FILE_BYTES:
                    skipped_unreadable += 1
                    continue
                if b"\x00" in raw[:1024]:
                    continue
                text = raw.decode("utf-8-sig")
            except (UnicodeDecodeError, PermissionError, OSError):
                skipped_unreadable += 1
                continue

            files_scanned += 1
            rel_file = fpath.relative_to(self.validator.workspace_root).as_posix()
            for line_no, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    snippet = line.strip()
                    if len(snippet) > 160:
                        snippet = snippet[:157] + "..."
                    matches.append(f"{rel_file}:{line_no}: {snippet}")
                    if len(matches) >= effective_max:
                        truncated = True
                        break
            if truncated:
                break

        self._last_outcome_meta = {
            "path": rel_scope.as_posix() if str(rel_scope) != "." else ".",
            "truncated": truncated,
            "matches_count": len(matches),
            "files_scanned": files_scanned,
            "skipped_links": skipped_links,
            "skipped_unreadable": skipped_unreadable,
        }

        if not matches:
            return (
                f"No matches found for pattern '{pattern}' in '{path}' "
                f"(scanned {files_scanned} file(s))."
            )

        lines_out = [
            f"Search results for '{pattern}' in '{path}' ({len(matches)} match(es), {files_scanned} file(s) scanned):"
        ]
        lines_out.extend(matches)
        if truncated:
            lines_out.append(
                f"... [Output truncated after reaching max_results={effective_max}; narrow path or file_glob to see more]"
            )
        return "\n".join(lines_out)


# ===========================================================================
# 7. Project Validation Tool
# ===========================================================================

class ValidateProjectArgs(BaseModel):
    """Input arguments for the validate_project tool."""

    model_config = ConfigDict(extra="forbid")

    path: Optional[str] = Field(
        default=".",
        description="Relative path to project directory or file to validate (defaults to workspace root)",
    )


class ValidateProjectTool(BaseTool):
    """Tool for validating project structure, Python syntax, and test import consistency."""

    name = "validate_project"
    description = (
        "Validate a Python project's directory structure, syntax, and test import consistency before running tests. "
        "Checks that source and test files exist, have valid Python syntax, use imports matching the project layout "
        "(flat vs packaged), contain no missing __init__.py files, and avoid test antipatterns "
        "(like __del__ calls, contradictory status assertions, or unrequested exception assumptions). "
        "Returns diagnostic findings and the recommended pytest working directory."
    )
    args_schema = ValidateProjectArgs

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        validator: Optional[WorkspacePathValidator] = None,
    ) -> None:
        super().__init__()
        self.validator = (
            validator if validator is not None else WorkspacePathValidator(workspace_root)
        )

    def execute(self, path: Optional[str] = ".") -> str:
        """Run project validation and return formatted diagnostic summary."""
        from yok_ai.validator import validate_project

        target = path if path else "."
        report = validate_project(
            workspace_root=self.validator.workspace_root,
            project_path=target,
        )
        return report.to_summary()


# ===========================================================================
# 8. Registration Helper
# ===========================================================================

def register_workspace_tools(
    registry: ToolRegistry,
    workspace_root: Optional[Union[str, Path]] = None,
    shell_timeout: float = 30.0,
    include_validator: bool = False,
    enable_syntax_validation: bool = True,
    syntax_validation_timeout: float = 10.0,
    max_search_results: int = 50,
    policy: Optional[ApprovalPolicy] = None,
) -> None:
    """Instantiate and register workspace tools in registration order.

    Args:
        registry: Target ToolRegistry instance.
        workspace_root: Canonical workspace root directory.
        shell_timeout: Default execution timeout for run_command.
        include_validator: Whether to register the validate_project tool.
        enable_syntax_validation: Enable pre-commit syntax checks in write_file/edit_file.
        syntax_validation_timeout: Timeout in seconds for external syntax validation checks.
        max_search_results: Default match limit for search_files.
        policy: Optional ApprovalPolicy passed to RunCommandTool.
    """
    validator = WorkspacePathValidator(workspace_root=workspace_root)
    tools: List[BaseTool] = [
        ListDirectoryTool(validator=validator),
        ReadFileTool(validator=validator),
        WriteFileTool(
            validator=validator,
            enable_syntax_validation=enable_syntax_validation,
            syntax_validation_timeout=syntax_validation_timeout,
        ),
        EditFileTool(
            validator=validator,
            enable_syntax_validation=enable_syntax_validation,
            syntax_validation_timeout=syntax_validation_timeout,
        ),
        SearchFilesTool(
            validator=validator,
            default_max_results=max_search_results,
        ),
        RunCommandTool(
            validator=validator,
            default_timeout=shell_timeout,
            policy=policy,
        ),
        CreateDirectoryTool(validator=validator),
    ]
    if include_validator:
        tools.append(ValidateProjectTool(validator=validator))

    for tool in tools:
        registry.register(tool)

