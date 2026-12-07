"""Python-specific verification helpers reusing yok_ai.validator."""

import importlib.util
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

import yok_ai.validator as _validator_mod
from yok_ai.verifier.types import CheckStatus

_PYTEST_COLLECTED_ZERO_RE = re.compile(
    r"(?:collected\s+0\s+items|no\s+tests\s+ran)",
    re.IGNORECASE,
)


def is_pytest_available(python_executable: Optional[str] = None) -> Tuple[bool, str]:
    """Check whether pytest is available in the configured Python runtime or PATH."""
    if python_executable is None or Path(python_executable) == Path(sys.executable):
        if importlib.util.find_spec("pytest") is not None:
            return True, "pytest module available in active Python interpreter."
    exe = shutil.which("pytest")
    if exe:
        return True, f"pytest executable available at '{exe}'."
    return False, "pytest is not installed in the active Python environment or PATH."


def run_python_structure_validation(
    workspace_root: Path,
    *,
    project_dirs: Optional[List[str]] = None,
) -> Tuple[CheckStatus, str, Dict[str, Any]]:
    """Run existing ProjectValidator checks across workspace root or specified Python project dirs."""
    ws_root = Path(workspace_root).resolve()
    targets: List[Optional[str]] = []
    if project_dirs:
        seen: set[str] = set()
        for raw in project_dirs:
            norm = str(raw).replace("\\", "/").strip("/") or "."
            if norm not in seen:
                seen.add(norm)
                targets.append(None if norm == "." else norm)
    else:
        targets = [None]

    errors: List[str] = []
    warnings: List[str] = []
    checked_sources: List[str] = []
    checked_tests: List[str] = []
    recommended_cwd: Optional[str] = None
    recommended_cmd: Optional[str] = None
    structure_types: List[str] = []

    for proj_arg in targets:
        try:
            report = _validator_mod.validate_project(workspace_root=ws_root, project_path=proj_arg)
        except (IOError, OSError) as fs_err:
            target_label = proj_arg or ws_root.name
            msg = (
                f"Pre-execution project validation failed due to a filesystem error in '{target_label}': {fs_err}. "
                "Please inspect workspace paths and file permissions."
            )
            return CheckStatus.FAILED, msg, {"errors": [msg], "warnings": []}
        except Exception as err:
            target_label = proj_arg or ws_root.name
            msg = (
                f"Pre-execution project validation encountered an unexpected error while inspecting '{target_label}': {err}. "
                "Please check the project structure and ensure valid file formats."
            )
            return CheckStatus.FAILED, msg, {"errors": [msg], "warnings": []}

        structure_types.append(report.structure_type)
        for src in report.source_files:
            try:
                checked_sources.append(src.relative_to(ws_root).as_posix())
            except ValueError:
                checked_sources.append(src.name)
        for tst in report.test_files:
            try:
                checked_tests.append(tst.relative_to(ws_root).as_posix())
            except ValueError:
                checked_tests.append(tst.name)
        if report.recommended_pytest_cwd and recommended_cwd is None:
            try:
                rel_cwd = report.recommended_pytest_cwd.relative_to(ws_root).as_posix()
                recommended_cwd = "." if rel_cwd in ("", ".") else rel_cwd
            except ValueError:
                recommended_cwd = "."
        if report.recommended_pytest_cmd and recommended_cmd is None:
            recommended_cmd = report.recommended_pytest_cmd

        for issue in report.errors:
            errors.append(str(issue))
        for warn in report.warnings:
            warnings.append(str(warn))

    meta: Dict[str, Any] = {
        "structure_types": structure_types,
        "source_files": sorted(set(checked_sources)),
        "test_files": sorted(set(checked_tests)),
        "recommended_pytest_cwd": recommended_cwd,
        "recommended_pytest_cmd": recommended_cmd,
        "errors": errors,
        "warnings": warnings,
    }

    if errors:
        return (
            CheckStatus.FAILED,
            "Pre-execution project validation failed with the following issues:\n"
            + "\n".join(f"- {e}" for e in errors[:5])
            + "\nPlease fix these project structure/syntax/import errors before completing the task.",
            meta,
        )

    if not checked_sources and not checked_tests:
        return (
            CheckStatus.SKIPPED,
            "No Python source or test files found in scope.",
            meta,
        )

    summary = (
        f"Python validation passed ({len(set(checked_sources))} source file(s), "
        f"{len(set(checked_tests))} test file(s); layout={', '.join(sorted(set(structure_types)))})."
    )
    if warnings:
        summary += f" Advisories: {len(warnings)}."
    return CheckStatus.PASSED, summary, meta


def classify_pytest_outcome(
    exit_code: Optional[int],
    output: str,
) -> Tuple[CheckStatus, str, str]:
    """Classify pytest exit codes (0..5) and collected-test indicators truthfully.

    Never reports exit code 5 (no tests collected) or missing pytest as passed verification.
    """
    text = output or ""
    low = text.lower()

    if (
        "no module named pytest" in low
        or "executable not found" in low
        or "'pytest' is not recognized" in low
        or "pytest: command not found" in low
    ):
        return (
            CheckStatus.UNAVAILABLE,
            "pytest_unavailable",
            "pytest runtime is unavailable in the environment.",
        )

    if exit_code == 5 or _PYTEST_COLLECTED_ZERO_RE.search(text):
        return (
            CheckStatus.FAILED,
            "no_tests_collected",
            "Pytest collected 0 tests (exit code 5 / no tests ran); missing tests are not passing test verification.",
        )

    if exit_code == 0:
        return (
            CheckStatus.PASSED,
            "pytest_passed",
            "Pytest test suite executed and passed (exit code 0).",
        )
    if exit_code == 1:
        return (
            CheckStatus.FAILED,
            "tests_failed",
            "Pytest reported failing tests (exit code 1).",
        )
    if exit_code == 2:
        return (
            CheckStatus.FAILED,
            "collection_or_interrupt_error",
            "Pytest execution was interrupted or failed test collection (exit code 2).",
        )
    if exit_code == 3:
        return (
            CheckStatus.FAILED,
            "internal_pytest_error",
            "Pytest encountered an internal error (exit code 3).",
        )
    if exit_code == 4:
        return (
            CheckStatus.FAILED,
            "usage_error",
            "Pytest failed with a CLI usage error (exit code 4).",
        )
    if exit_code is None:
        return (
            CheckStatus.UNAVAILABLE,
            "unknown_exit_code",
            "Pytest exit code was unavailable or unknown.",
        )
    return (
        CheckStatus.FAILED,
        f"pytest_exit_{exit_code}",
        f"Pytest exited with non-zero code {exit_code}.",
    )
