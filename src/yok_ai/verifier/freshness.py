"""Bounded deterministic SHA-256 freshness fingerprinting for verification evidence."""

import hashlib
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from yok_ai.tools.security import WorkspacePathValidator, is_reparse_point
from yok_ai.verifier.types import (
    EvidenceFreshness,
    ProjectTechnology,
    VerificationEvidenceRecord,
)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "traces",
        ".backups",
        ".yok_ai",
        ".gemini",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "coverage",
    }
)

RELEVANT_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".json",
        ".toml",
        ".ini",
        ".cfg",
    }
)

RELEVANT_FILENAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "pytest.ini",
        "tox.ini",
        "package.json",
        "package-lock.json",
    }
)


def is_excluded_rel_path(rel_parts: Sequence[str]) -> bool:
    """Return True if any path segment belongs to excluded cache/dependency/metadata directories."""
    for part in rel_parts:
        low = part.lower()
        if low in EXCLUDED_DIRS or low.endswith(".egg-info"):
            return True
    return False


def is_relevant_project_file(
    rel_path: str,
    technology: Optional[ProjectTechnology] = None,
) -> bool:
    """Determine whether a workspace-relative file affects project verification freshness."""
    norm = rel_path.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts or is_excluded_rel_path(parts):
        return False

    name_lower = parts[-1].lower()
    if name_lower in RELEVANT_FILENAMES or (
        name_lower.startswith("requirements") and name_lower.endswith(".txt")
    ):
        return True

    ext = Path(name_lower).suffix
    if technology == ProjectTechnology.PYTHON:
        return ext in {".py", ".toml", ".ini", ".cfg"} or name_lower.startswith("requirements")
    if technology in (ProjectTechnology.JAVASCRIPT, ProjectTechnology.NODE):
        return ext in {".js", ".mjs", ".cjs", ".json"}
    if technology == ProjectTechnology.WEB_STATIC:
        return ext in {".html", ".htm", ".css", ".scss", ".js", ".mjs", ".cjs", ".json"}
    return ext in RELEVANT_SOURCE_EXTENSIONS


def collect_scoped_fingerprints(
    workspace_root: Optional[Path],
    *,
    scoped_paths: Optional[Iterable[str]] = None,
    technology: Optional[ProjectTechnology] = None,
    max_files: int = 500,
    max_file_bytes: int = 2 * 1024 * 1024,
) -> Tuple[Dict[str, str], bool, List[str]]:
    """Compute bounded SHA-256 content hashes for relevant project files inside workspace_root.

    Returns:
        Tuple of (fingerprints_map, is_complete, skipped_notes).
        If total files exceed max_files or any file exceeds max_file_bytes or fails safe
        containment inspection, is_complete is False so callers never falsely claim fresh pass.
    """
    if workspace_root is None:
        return {}, True, []

    validator = WorkspacePathValidator(workspace_root)
    root = validator.workspace_root
    fingerprints: Dict[str, str] = {}
    is_complete = True
    notes: List[str] = []

    def _hash_regular_file(file_path: Path, rel_key: str) -> None:
        nonlocal is_complete
        if len(fingerprints) >= max_files:
            is_complete = False
            return
        try:
            if is_reparse_point(file_path):
                notes.append(f"Skipped reparse point '{rel_key}'.")
                return
            validated = validator.validate_path(file_path, must_exist=False)
            if not validated.is_file():
                return
            st = validated.stat()
            if st.st_size > max_file_bytes:
                is_complete = False
                notes.append(
                    f"File '{rel_key}' exceeds bounded fingerprint limit ({st.st_size} > {max_file_bytes} bytes)."
                )
                return
            digest = hashlib.sha256(validated.read_bytes()).hexdigest()
            fingerprints[rel_key] = digest
        except Exception as err:
            is_complete = False
            notes.append(f"Could not fingerprint '{rel_key}': {err}")

    if scoped_paths is not None:
        seen_keys: set[str] = set()
        for raw in sorted(set(scoped_paths)):
            norm = str(raw).replace("\\", "/").lstrip("./")
            if not norm or norm in seen_keys:
                continue
            seen_keys.add(norm)
            try:
                cand = (root / norm)
                if cand.is_file():
                    _hash_regular_file(cand, norm)
            except Exception as err:
                is_complete = False
                notes.append(f"Invalid scoped path '{norm}': {err}")
        return fingerprints, is_complete, notes

    # Safe bounded directory traversal rejecting symlinks and junctions
    stack: List[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                sorted_entries = sorted(entries, key=lambda e: e.name.lower())
        except OSError as err:
            is_complete = False
            notes.append(f"Directory scan error at '{current}': {err}")
            continue

        for entry in sorted_entries:
            entry_path = Path(entry.path)
            try:
                rel = entry_path.relative_to(root)
            except ValueError:
                continue
            rel_parts = rel.parts
            if is_excluded_rel_path(rel_parts):
                continue

            if is_reparse_point(entry_path):
                notes.append(f"Excluded reparse/symlink '{rel.as_posix()}'.")
                continue

            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except OSError:
                is_complete = False
                continue

            if is_dir:
                stack.append(entry_path)
            elif is_file:
                rel_posix = rel.as_posix()
                if is_relevant_project_file(rel_posix, technology=technology):
                    _hash_regular_file(entry_path, rel_posix)
                    if not is_complete and len(fingerprints) >= max_files:
                        notes.append(
                            f"Bounded fingerprint scan hit max_files={max_files}; scope incomplete."
                        )
                        return fingerprints, False, notes

    return fingerprints, is_complete, notes


def diff_fingerprints(
    recorded: Dict[str, str],
    current: Dict[str, str],
) -> Tuple[bool, List[str]]:
    """Compare recorded vs current SHA-256 fingerprint maps cleanly.

    Detects content modifications, additions, deletions, and renames without
    false positives from file modification timestamps.
    """
    reasons: List[str] = []
    rec_keys = set(recorded.keys())
    cur_keys = set(current.keys())

    added = sorted(cur_keys - rec_keys)
    removed = sorted(rec_keys - cur_keys)
    common = sorted(rec_keys & cur_keys)
    modified = [k for k in common if recorded[k] != current[k]]

    if modified:
        reasons.append(f"Modified file(s): {', '.join(modified[:5])}")
    if added:
        reasons.append(f"Added file(s): {', '.join(added[:5])}")
    if removed:
        reasons.append(f"Removed/renamed file(s): {', '.join(removed[:5])}")

    return bool(reasons), reasons


def evaluate_evidence_freshness(
    record: VerificationEvidenceRecord,
    current_fingerprints: Dict[str, str],
    current_complete: bool,
) -> Tuple[EvidenceFreshness, Optional[str]]:
    """Evaluate whether an existing VerificationEvidenceRecord remains fresh."""
    if not record.fingerprint_complete or not current_complete:
        return (
            EvidenceFreshness.INCOMPLETE_SCOPE,
            "Workspace verification scope exceeded bounded fingerprint limits or could not be completely hashed.",
        )

    if not record.workspace_fingerprint and not current_fingerprints:
        return EvidenceFreshness.FRESH, None

    changed, reasons = diff_fingerprints(record.workspace_fingerprint, current_fingerprints)
    if changed:
        return EvidenceFreshness.STALE, "; ".join(reasons)
    return EvidenceFreshness.FRESH, None
