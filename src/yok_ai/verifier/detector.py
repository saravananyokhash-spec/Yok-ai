"""Bounded, path-safe project technology classification engine."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from yok_ai.tools.security import WorkspacePathValidator, is_reparse_point
from yok_ai.validator import _is_test_file
from yok_ai.verifier.freshness import is_excluded_rel_path
from yok_ai.verifier.types import (
    DetectionEvidence,
    ProjectTechnology,
    TechnologyDetectionResult,
)

_MAX_MANIFEST_READ_BYTES = 256 * 1024


def _is_js_test_file(rel_posix: str) -> bool:
    """Return True if a relative JS/MJS/CJS path matches standard test conventions."""
    p = Path(rel_posix)
    low_name = p.name.lower()
    if any(
        low_name.endswith(suffix)
        for suffix in (
            ".test.js",
            ".spec.js",
            ".test.mjs",
            ".spec.mjs",
            ".test.cjs",
            ".spec.cjs",
        )
    ):
        return True
    parts = [seg.lower() for seg in p.parts[:-1]]
    return any(seg in {"__tests__", "test", "tests"} for seg in parts)


def _read_bounded_json(path: Path) -> Optional[Dict[str, Any]]:
    """Read small JSON manifest cleanly without executing code or throwing."""
    try:
        if not path.is_file() or is_reparse_point(path):
            return None
        if path.stat().st_size > _MAX_MANIFEST_READ_BYTES:
            return None
        parsed = json.loads(path.read_text(encoding="utf-8-sig"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _check_pyproject_for_pytest(path: Path) -> bool:
    """Check whether pyproject.toml contains pytest configuration or dependency cues."""
    try:
        if not path.is_file() or is_reparse_point(path) or tomllib is None:
            return False
        if path.stat().st_size > _MAX_MANIFEST_READ_BYTES:
            return False
        parsed = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        tool_sec = parsed.get("tool")
        if isinstance(tool_sec, dict) and "pytest" in tool_sec:
            return True
    except Exception:
        pass
    return False


def _package_json_indicates_node_runtime(pkg_data: Optional[Dict[str, Any]]) -> bool:
    """Return True when package.json declares Node scripts, module metadata, or packages."""
    if not pkg_data:
        return True
    for key in ("main", "module", "exports", "type", "bin", "engines"):
        if key in pkg_data:
            return True
    for key in ("scripts", "dependencies", "devDependencies", "peerDependencies"):
        val = pkg_data.get(key)
        if isinstance(val, dict) and len(val) > 0:
            return True
    return True


def detect_project_technology(
    workspace_root: Optional[Path],
    *,
    max_files: int = 2000,
) -> TechnologyDetectionResult:
    """Inspect workspace artifacts safely to classify the dominant project technology."""
    if workspace_root is None:
        return TechnologyDetectionResult(
            workspace_root="",
            technology=ProjectTechnology.EMPTY,
            detected_technologies=[],
            evidence=DetectionEvidence(notes=["No workspace root configured."]),
            is_complete_scan=True,
        )

    validator = WorkspacePathValidator(workspace_root)
    root = validator.workspace_root
    evidence = DetectionEvidence()
    total_seen = 0
    is_complete = True

    has_pyproject = False
    has_requirements = False
    has_pytest_config = False
    has_package_json = False
    pkg_data: Optional[Dict[str, Any]] = None

    stack: List[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                sorted_entries = sorted(entries, key=lambda e: e.name.lower())
        except OSError as err:
            is_complete = False
            evidence.notes.append(f"Directory read warning at '{current}': {err}")
            continue

        for entry in sorted_entries:
            entry_path = Path(entry.path)
            try:
                rel = entry_path.relative_to(root)
            except ValueError:
                continue

            if is_excluded_rel_path(rel.parts):
                evidence.excluded_paths_count += 1
                continue

            if is_reparse_point(entry_path):
                evidence.reparse_skipped.append(rel.as_posix())
                continue

            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except OSError:
                is_complete = False
                continue

            if is_dir:
                stack.append(entry_path)
                continue
            if not is_file:
                continue

            total_seen += 1
            if total_seen > max_files:
                evidence.scan_truncated = True
                is_complete = False
                evidence.notes.append(
                    f"Workspace scan reached bounded cap of {max_files} files."
                )
                break

            rel_posix = rel.as_posix()
            name_lower = rel.name.lower()
            ext = rel.suffix.lower()

            if ext == ".py":
                if _is_test_file(rel):
                    evidence.python_test_files.append(rel_posix)
                else:
                    evidence.python_files.append(rel_posix)
                if name_lower == "conftest.py":
                    has_pytest_config = True
            elif ext in {".js", ".mjs", ".cjs"}:
                if _is_js_test_file(rel_posix):
                    evidence.js_test_files.append(rel_posix)
                else:
                    evidence.js_files.append(rel_posix)
            elif ext in {".html", ".htm"}:
                evidence.html_files.append(rel_posix)
            elif ext in {".css", ".scss"}:
                evidence.css_files.append(rel_posix)
            elif name_lower in {"pyproject.toml", "setup.py", "setup.cfg", "pytest.ini", "tox.ini"} or (
                name_lower.startswith("requirements") and ext == ".txt"
            ):
                evidence.manifest_files.append(rel_posix)
                if name_lower == "pyproject.toml":
                    has_pyproject = True
                    if _check_pyproject_for_pytest(entry_path):
                        has_pytest_config = True
                elif name_lower == "pytest.ini":
                    has_pytest_config = True
                elif name_lower.startswith("requirements"):
                    has_requirements = True
            elif name_lower == "package.json":
                evidence.manifest_files.append(rel_posix)
                if rel_posix == "package.json" or not has_package_json:
                    has_package_json = True
                    pkg_data = _read_bounded_json(entry_path)
            else:
                evidence.other_files.append(rel_posix)

        if evidence.scan_truncated:
            break

    # Deterministic sorted lists
    evidence.python_files.sort()
    evidence.python_test_files.sort()
    evidence.js_files.sort()
    evidence.js_test_files.sort()
    evidence.html_files.sort()
    evidence.css_files.sort()
    evidence.manifest_files.sort()
    evidence.other_files.sort()

    has_python = bool(
        evidence.python_files
        or evidence.python_test_files
        or has_pyproject
        or has_requirements
        or has_pytest_config
    )
    has_js_files = bool(evidence.js_files or evidence.js_test_files)
    has_html = bool(evidence.html_files)
    has_css = bool(evidence.css_files)

    detected: List[ProjectTechnology] = []
    if has_python:
        detected.append(ProjectTechnology.PYTHON)

    if has_html or (has_css and not has_package_json and not has_js_files):
        detected.append(ProjectTechnology.WEB_STATIC)
        if has_package_json and _package_json_indicates_node_runtime(pkg_data):
            detected.append(ProjectTechnology.NODE)
    elif has_package_json:
        detected.append(ProjectTechnology.NODE)
    elif has_js_files:
        detected.append(ProjectTechnology.JAVASCRIPT)

    if not detected:
        if (
            not evidence.other_files
            and not evidence.manifest_files
        ):
            primary = ProjectTechnology.EMPTY
        else:
            primary = ProjectTechnology.UNKNOWN
    elif len(detected) > 1:
        primary = ProjectTechnology.MIXED
    else:
        primary = detected[0]

    return TechnologyDetectionResult(
        workspace_root=str(root),
        technology=primary,
        detected_technologies=detected,
        evidence=evidence,
        has_pyproject=has_pyproject,
        has_requirements=has_requirements,
        has_pytest_config=has_pytest_config,
        has_package_json=has_package_json,
        package_json_data=pkg_data,
        is_complete_scan=is_complete,
    )
