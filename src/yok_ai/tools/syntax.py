"""Configurable pre-commit syntax validation for generated source files.

Supports:
- Python (.py): In-process AST parsing via `ast.parse()` with exact line/column diagnostics.
- JavaScript (.js, .mjs, .cjs): Subprocess verification via `node --check` without code
  execution, respecting `.mjs`/`.cjs` extensions and nearest `package.json` `"type"` field,
  minimal sanitized environment, and bounded timeout. When Node is unavailable, reports
  `SyntaxStatus.UNAVAILABLE` honestly rather than claiming validation succeeded.
"""

import ast
from enum import Enum
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class SyntaxStatus(str, Enum):
    """Explicit outcome of pre-commit source syntax validation."""

    VALID = "valid"
    INVALID = "invalid"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


class SyntaxValidationResult(BaseModel):
    """Structured result returned by pre-commit syntax validators."""

    model_config = ConfigDict(extra="forbid")

    status: SyntaxStatus = Field(..., description="Validation outcome status")
    language: str = Field(..., description="Language or validator category checked")
    error_message: Optional[str] = Field(
        default=None,
        description="Diagnostic message when syntax is invalid or validation unavailable",
    )
    line: Optional[int] = Field(default=None, description="1-based line number of syntax error")
    column: Optional[int] = Field(default=None, description="1-based column offset of syntax error")
    module_type: Optional[str] = Field(
        default=None,
        description="Resolved JavaScript module type ('module' or 'commonjs') if applicable",
    )


def _resolve_js_module_type(
    target_path: Path,
    workspace_root: Optional[Path] = None,
) -> str:
    """Determine JavaScript input type ('module' or 'commonjs') from extension and package.json."""
    suffix = target_path.suffix.lower()
    if suffix == ".mjs":
        return "module"
    if suffix == ".cjs":
        return "commonjs"

    # For .js, inspect nearest package.json walking upward, stopping cleanly at workspace_root
    boundary = workspace_root.resolve() if workspace_root is not None else None
    try:
        curr = target_path.parent
        # Avoid calling .resolve() on missing files; normalize parent string safely
        curr_norm = os.path.normcase(os.path.abspath(str(curr)))
        root_norm = os.path.normcase(str(boundary)) if boundary is not None else None
    except OSError:
        return "commonjs"

    visited = 0
    while visited < 64:
        visited += 1
        pkg_file = curr / "package.json"
        if pkg_file.is_file():
            try:
                raw = pkg_file.read_text(encoding="utf-8-sig")
                data = json.loads(raw)
                if isinstance(data, dict):
                    pkg_type = data.get("type")
                    if pkg_type == "module":
                        return "module"
                    if pkg_type == "commonjs":
                        return "commonjs"
            except (OSError, ValueError):
                pass
            return "commonjs"

        if root_norm is not None and curr_norm == root_norm:
            break
        parent = curr.parent
        if parent == curr:
            break
        parent_norm = os.path.normcase(os.path.abspath(str(parent)))
        if root_norm is not None:
            try:
                if os.path.commonpath([root_norm, parent_norm]) != root_norm:
                    break
            except ValueError:
                break
        curr = parent
        curr_norm = parent_norm

    return "commonjs"


def validate_python_syntax(path: Union[str, Path], source: str) -> SyntaxValidationResult:
    """Validate Python source code cleanly via ast.parse without executing it."""
    try:
        ast.parse(source, filename=str(path))
        return SyntaxValidationResult(status=SyntaxStatus.VALID, language="python")
    except SyntaxError as err:
        line_no = err.lineno
        col_no = err.offset
        msg = err.msg or str(err)
        location_bits = []
        if line_no is not None:
            location_bits.append(f"line {line_no}")
        if col_no is not None:
            location_bits.append(f"column {col_no}")
        loc_str = ", ".join(location_bits) if location_bits else "unknown location"
        snippet = f" ({err.text.strip()})" if getattr(err, "text", None) else ""
        return SyntaxValidationResult(
            status=SyntaxStatus.INVALID,
            language="python",
            error_message=(
                f"Python syntax error in '{path}' at {loc_str}: {msg}{snippet}"
            ),
            line=line_no,
            column=col_no,
        )


def validate_javascript_syntax(
    path: Union[str, Path],
    source: str,
    workspace_root: Optional[Path] = None,
    *,
    timeout: float = 10.0,
) -> SyntaxValidationResult:
    """Validate JS/MJS/CJS syntax via `node --check` without executing script contents."""
    target = Path(path)
    module_type = _resolve_js_module_type(target, workspace_root=workspace_root)
    node_exe = shutil.which("node")
    if not node_exe:
        return SyntaxValidationResult(
            status=SyntaxStatus.UNAVAILABLE,
            language="javascript",
            module_type=module_type,
            error_message="JavaScript syntax verification unavailable: 'node' executable not found on PATH.",
        )

    # Minimal environment: omit NODE_OPTIONS / NODE_PATH so node --check cannot preload code
    safe_env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH"}
    }

    try:
        with tempfile.TemporaryDirectory() as clean_cwd:
            proc = subprocess.run(
                [node_exe, "--check", f"--input-type={module_type}", "-"],
                input=source.encode("utf-8"),
                capture_output=True,
                cwd=clean_cwd,
                env=safe_env,
                timeout=max(1.0, float(timeout)),
            )
    except subprocess.TimeoutExpired:
        return SyntaxValidationResult(
            status=SyntaxStatus.UNAVAILABLE,
            language="javascript",
            module_type=module_type,
            error_message=f"JavaScript syntax verification timed out after {timeout:.1f} seconds.",
        )
    except OSError as err:
        return SyntaxValidationResult(
            status=SyntaxStatus.UNAVAILABLE,
            language="javascript",
            module_type=module_type,
            error_message=f"JavaScript syntax verification unavailable: failed to launch node ({err}).",
        )

    if proc.returncode != 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        lines = [line for line in stderr_text.splitlines() if line.strip()]
        line_no: Optional[int] = None
        for line in lines:
            if line.startswith("[stdin]:"):
                tail = line.split(":", 1)[1].strip()
                digits = ""
                for ch in tail:
                    if ch.isdigit():
                        digits += ch
                    else:
                        break
                if digits:
                    line_no = int(digits)
                break
        summary_lines = [
            line
            for line in lines
            if line.startswith(("[stdin]:", "SyntaxError:", "ReferenceError:"))
        ]
        summary = " | ".join(summary_lines)[:400] if summary_lines else stderr_text[:400]
        return SyntaxValidationResult(
            status=SyntaxStatus.INVALID,
            language="javascript",
            module_type=module_type,
            error_message=(
                f"JavaScript syntax error in '{path}' (module_type={module_type}): {summary}"
            ),
            line=line_no,
        )

    return SyntaxValidationResult(
        status=SyntaxStatus.VALID,
        language="javascript",
        module_type=module_type,
    )


def validate_source_syntax(
    path: Union[str, Path],
    source: str,
    workspace_root: Optional[Path] = None,
    *,
    enabled: bool = True,
    timeout: float = 10.0,
) -> SyntaxValidationResult:
    """Validate supported source file syntax prior to disk commit.

    Supports `.py` via `ast.parse()` and `.js`/`.mjs`/`.cjs` via `node --check`.
    """
    if not enabled:
        return SyntaxValidationResult(status=SyntaxStatus.SKIPPED, language="disabled")

    suffix = Path(path).suffix.lower()
    if suffix == ".py":
        return validate_python_syntax(path, source)
    if suffix in {".js", ".mjs", ".cjs"}:
        return validate_javascript_syntax(
            path, source, workspace_root=workspace_root, timeout=timeout
        )
    return SyntaxValidationResult(status=SyntaxStatus.SKIPPED, language="unsupported_extension")
