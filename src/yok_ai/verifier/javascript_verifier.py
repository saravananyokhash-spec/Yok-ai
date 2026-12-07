"""JavaScript and Node.js verification helpers reusing pre-commit node --check."""

import json
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

from yok_ai.tools.security import WorkspacePathValidator, is_reparse_point
from yok_ai.tools.syntax import SyntaxStatus, validate_javascript_syntax
from yok_ai.verifier.types import CheckStatus

_NPM_DEFAULT_NO_TEST_RE = re.compile(
    r"no\s+test\s+specified[\"']?\s*&&\s*exit\s+1",
    re.IGNORECASE,
)


def is_node_available() -> Tuple[bool, str]:
    """Return whether Node.js is installed on PATH."""
    node_exe = shutil.which("node")
    if node_exe:
        return True, f"Node.js available at '{node_exe}'."
    return False, "Node.js executable ('node') not found on PATH."


def inspect_package_json(
    pkg_path: Path,
) -> Tuple[Optional[Dict[str, Any]], List[str], List[str]]:
    """Parse package.json safely without executing scripts.

    Returns:
        (parsed_dict_or_None, errors, warnings)
    """
    if not pkg_path.is_file():
        return None, [f"Manifest '{pkg_path.name}' does not exist."], []
    if is_reparse_point(pkg_path):
        return None, [f"Manifest '{pkg_path.name}' is an unsafe symlink/reparse point."], []
    try:
        data = json.loads(pkg_path.read_text(encoding="utf-8-sig"))
    except Exception as err:
        return None, [f"Invalid JSON in '{pkg_path.name}': {err}"], []

    if not isinstance(data, dict):
        return None, [f"Manifest '{pkg_path.name}' root must be a JSON object."], []

    warnings: List[str] = []
    scripts = data.get("scripts")
    if scripts is not None and not isinstance(scripts, dict):
        return data, [f"'{pkg_path.name}' field 'scripts' must be an object."], warnings

    if isinstance(scripts, dict):
        test_cmd = scripts.get("test")
        if isinstance(test_cmd, str) and _NPM_DEFAULT_NO_TEST_RE.search(test_cmd):
            warnings.append("package.json declares default npm placeholder 'no test specified'.")
    return data, [], warnings


def extract_runnable_node_test_script(pkg_data: Optional[Dict[str, Any]]) -> Optional[str]:
    """Return the package.json `scripts.test` command if meaningful (non-placeholder)."""
    if not isinstance(pkg_data, dict):
        return None
    scripts = pkg_data.get("scripts")
    if not isinstance(scripts, dict):
        return None
    raw_test = scripts.get("test")
    if not isinstance(raw_test, str):
        return None
    cleaned = raw_test.strip()
    if not cleaned or _NPM_DEFAULT_NO_TEST_RE.search(cleaned):
        return None
    return cleaned


def run_javascript_syntax_verification(
    workspace_root: Path,
    js_rel_paths: List[str],
    *,
    timeout: float = 10.0,
) -> Tuple[CheckStatus, str, Dict[str, Any]]:
    """Validate syntax of .js/.mjs/.cjs files via Node without executing script code.

    Distinguishes missing Node runtime (UNAVAILABLE) from syntax failures (FAILED).
    """
    if not js_rel_paths:
        return (
            CheckStatus.SKIPPED,
            "No JavaScript files present to verify.",
            {"checked_files": [], "module_types": {}, "errors": [], "unavailable_files": []},
        )

    validator = WorkspacePathValidator(workspace_root)
    root = validator.workspace_root
    errors: List[str] = []
    unavailable_files: List[str] = []
    checked_files: List[str] = []
    module_types: Dict[str, Optional[str]] = {}

    for rel_path in sorted(set(js_rel_paths)):
        try:
            target = validator.validate_path(rel_path, must_exist=True, must_be_file=True)
            content = target.read_text(encoding="utf-8")
        except Exception as err:
            errors.append(f"{rel_path}: {err}")
            continue

        checked_files.append(rel_path)
        syn = validate_javascript_syntax(
            target,
            content,
            workspace_root=root,
            timeout=timeout,
        )
        module_types[rel_path] = syn.module_type
        if syn.status == SyntaxStatus.INVALID:
            errors.append(syn.error_message or f"Syntax error in '{rel_path}'")
        elif syn.status == SyntaxStatus.UNAVAILABLE:
            unavailable_files.append(rel_path)
            if syn.error_message and syn.error_message not in errors:
                # Track availability diagnostic separately from syntax errors
                pass

    meta: Dict[str, Any] = {
        "checked_files": checked_files,
        "module_types": module_types,
        "errors": errors,
        "unavailable_files": unavailable_files,
    }

    if errors:
        return (
            CheckStatus.FAILED,
            f"JavaScript syntax verification failed ({len(errors)} error(s)): "
            + " | ".join(errors[:5]),
            meta,
        )

    if unavailable_files:
        return (
            CheckStatus.UNAVAILABLE,
            "JavaScript syntax verification unavailable: 'node' executable is missing or failed to launch "
            f"(affected files: {', '.join(unavailable_files[:5])}).",
            meta,
        )

    return (
        CheckStatus.PASSED,
        f"JavaScript syntax verified via 'node --check' across {len(checked_files)} file(s).",
        meta,
    )
