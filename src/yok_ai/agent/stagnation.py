"""Generic bounded stagnation detection and measurable progress tracking for YOK AI.

Detects repeated failed actions, no-op file mutations, alternating/periodic loops,
repeated read-only inspections without new information, unchanged verification failures,
and repeated finish_task rejections — without expensive full-workspace hashing or unsafe
symlink/junction traversal.
"""

from enum import Enum
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.tools.security import is_reparse_point


class StagnationType(str, Enum):
    """Typed stagnation failure patterns detected over sliding execution history."""

    DUPLICATE_ACTION = "duplicate_action"
    REPEATED_FAILURE = "repeated_failure"
    NOOP_EDIT = "noop_edit"
    CIRCULAR_LOOP = "circular_loop"
    READ_WITHOUT_PROGRESS = "read_without_progress"
    UNCHANGED_VERIFICATION_FAILURE = "unchanged_verification_failure"
    REPEATED_FINISH_REJECTION = "repeated_finish_rejection"


READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"read_file", "list_directory", "search_files", "validate_project"}
)
MUTATING_TOOLS: frozenset[str] = frozenset(
    {"write_file", "edit_file", "create_directory"}
)
_MAX_FINGERPRINT_FILE_BYTES = 2 * 1024 * 1024


class FileFingerprint(BaseModel):
    """Bounded snapshot of a single workspace path without traversing external links."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., description="Normalized workspace-relative path key")
    exists: bool = Field(..., description="Whether path exists cleanly as regular file or dir")
    kind: str = Field(default="missing", description="'file', 'dir', 'reparse', or 'missing'")
    size: Optional[int] = Field(default=None, description="File size in bytes when regular file")
    sha256: Optional[str] = Field(default=None, description="Content SHA-256 hex digest when regular file")


class ActionSignatureRecord(BaseModel):
    """Normalized execution record tracked inside StagnationDetector's sliding window."""

    model_config = ConfigDict(extra="forbid")

    step: int = Field(..., ge=1)
    tool_name: str
    canonical_args_sig: str
    action_signature: str
    target_path: str = ""
    success: bool
    is_read_only: bool = False
    is_verification: bool = False
    error_category: Optional[str] = None
    exit_code: Optional[int] = None
    output_hash: str = ""
    before_fingerprint: Optional[FileFingerprint] = None
    after_fingerprint: Optional[FileFingerprint] = None
    file_changed: bool = False
    discovered_new_info: bool = False
    progress_made: bool = False
    progress_reason: str = ""


class StagnationReport(BaseModel):
    """Diagnosis returned after evaluating an action against sliding history."""

    model_config = ConfigDict(extra="forbid")

    is_stagnant: bool = False
    stagnation_type: Optional[StagnationType] = None
    description: str = ""
    repeated_count: int = 0
    recommended_action: str = ""
    action_signature: str = ""
    progress_made: bool = False
    progress_reason: str = ""


def canonicalize_arguments(arguments: Optional[Dict[str, Any]]) -> str:
    """Produce a deterministic canonical JSON string preserving semantic differences."""
    if not arguments:
        return "{}"
    try:
        return json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    except Exception:
        return repr(sorted((str(k), repr(v)) for k, v in arguments.items()))


def compute_action_signature(
    tool_name: str,
    arguments: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    """Return (canonical_args_sig, compact_action_signature) independent of volatile IDs/timestamps."""
    canon = canonicalize_arguments(arguments)
    digest = hashlib.sha256(f"{tool_name}:{canon}".encode("utf-8")).hexdigest()[:16]
    return canon, f"{tool_name}#{digest}"


def compute_bounded_fingerprint(
    workspace_root: Optional[Path],
    raw_path: Optional[str],
) -> Optional[FileFingerprint]:
    """Safely fingerprint a single target path inside workspace without hashing the whole workspace
    and without following symlinks or Windows junctions/reparse points.
    """
    if workspace_root is None or not raw_path or not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip()
    if not cleaned or "\x00" in cleaned:
        return None

    try:
        root_resolved = workspace_root.resolve()
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            candidate = root_resolved / candidate
        # Normalize without following terminal reparse links first
        norm_root = os.path.normcase(os.path.abspath(str(root_resolved)))
        norm_cand = os.path.normcase(os.path.abspath(str(candidate)))
        if os.path.commonpath([norm_root, norm_cand]) != norm_root:
            return None
    except (ValueError, OSError):
        return None

    try:
        rel_key = os.path.relpath(norm_cand, norm_root).replace("\\", "/")
    except (ValueError, OSError):
        rel_key = cleaned.replace("\\", "/")

    try:
        if is_reparse_point(candidate):
            return FileFingerprint(path=rel_key, exists=True, kind="reparse")
    except Exception:
        return FileFingerprint(path=rel_key, exists=True, kind="reparse")

    try:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root_resolved):
            return None
        if not resolved.exists():
            return FileFingerprint(path=rel_key, exists=False, kind="missing")
        if resolved.is_dir():
            return FileFingerprint(path=rel_key, exists=True, kind="dir")
        st = resolved.stat()
        if st.st_size > _MAX_FINGERPRINT_FILE_BYTES:
            return FileFingerprint(
                path=rel_key, exists=True, kind="file", size=st.st_size, sha256=None
            )
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        return FileFingerprint(
            path=rel_key, exists=True, kind="file", size=st.st_size, sha256=digest
        )
    except OSError:
        return None


class StagnationDetector:
    """Sliding-window loop, no-op mutation, and progress detector."""

    def __init__(
        self,
        *,
        window_size: int = 12,
        max_duplicate_actions: int = 2,
        max_noop_edits: int = 2,
        max_readonly_stagnation_calls: int = 3,
        max_unchanged_verification_failures: int = 2,
        workspace_root: Optional[Path] = None,
    ) -> None:
        self.window_size = max(4, int(window_size))
        self.max_duplicate_actions = max(2, int(max_duplicate_actions))
        self.max_noop_edits = max(2, int(max_noop_edits))
        self.max_readonly_stagnation_calls = max(2, int(max_readonly_stagnation_calls))
        self.max_unchanged_verification_failures = max(2, int(max_unchanged_verification_failures))
        self.workspace_root = workspace_root

        self.history: List[ActionSignatureRecord] = []
        self._seen_file_hashes: Dict[str, Optional[str]] = {}
        self._seen_read_scopes: set[str] = set()
        self._mutated_epoch: int = 0
        self._last_failed_verification_sig: Optional[str] = None
        self._last_failed_verification_epoch: int = -1
        self._failed_verification_streak: int = 0
        self._finish_rejection_streak: int = 0
        self._finish_rejection_epoch: int = -1
        self.last_meaningful_action: Optional[str] = None
        self.last_failed_action: Optional[str] = None
        self.modified_files: List[str] = []

    def fingerprint_target(self, target_path: Optional[str]) -> Optional[FileFingerprint]:
        """Compute bounded single-path fingerprint if workspace_root and target_path are valid."""
        return compute_bounded_fingerprint(self.workspace_root, target_path)

    def _reset_local_streaks(self) -> None:
        """Reset local failure/verification stagnation streaks when genuine progress happens."""
        self._failed_verification_streak = 0
        self._last_failed_verification_sig = None
        self._finish_rejection_streak = 0

    def _track_modified_file(self, path_str: str) -> None:
        norm = path_str.replace("\\", "/")
        if norm and norm not in self.modified_files:
            self.modified_files.append(norm)

    def observe(
        self,
        *,
        step: int,
        tool_name: str,
        arguments: Dict[str, Any],
        success: bool,
        output: str,
        error_category: Optional[str] = None,
        exit_code: Optional[int] = None,
        is_verification: bool = False,
        before_fingerprint: Optional[FileFingerprint] = None,
        after_fingerprint: Optional[FileFingerprint] = None,
    ) -> StagnationReport:
        """Record a single tool execution outcome and evaluate stagnation patterns."""
        canon_args, action_sig = compute_action_signature(tool_name, arguments)
        out_hash = hashlib.sha256((output or "").encode("utf-8")).hexdigest()[:16]
        is_read_only = tool_name in READ_ONLY_TOOLS

        raw_target = ""
        if isinstance(arguments, dict):
            raw_target = str(
                arguments.get("path")
                or arguments.get("file_glob")
                or arguments.get("command")
                or ""
            ).strip()

        file_changed = False
        if before_fingerprint is not None and after_fingerprint is not None:
            file_changed = (
                before_fingerprint.exists != after_fingerprint.exists
                or before_fingerprint.kind != after_fingerprint.kind
                or before_fingerprint.sha256 != after_fingerprint.sha256
                or before_fingerprint.size != after_fingerprint.size
            )

        # Evaluate whether this action yielded genuine forward progress
        progress_made = False
        progress_reason = ""
        discovered_new_info = False

        if tool_name in MUTATING_TOOLS and success:
            if before_fingerprint is None or after_fingerprint is None:
                # Virtual/mocked filesystem in tests without disk path -> rely cleanly on success
                file_changed = tool_name != "edit_file" or (
                    arguments.get("old_text") != arguments.get("new_text")
                )
            if file_changed:
                progress_made = True
                self._mutated_epoch += 1
                target_label = (
                    after_fingerprint.path if after_fingerprint is not None else raw_target
                )
                self._track_modified_file(target_label)
                if after_fingerprint is not None and after_fingerprint.sha256 is not None:
                    self._seen_file_hashes[after_fingerprint.path] = after_fingerprint.sha256
                progress_reason = f"Mutating tool '{tool_name}' modified '{target_label}'."
                self._reset_local_streaks()

        elif is_read_only and success:
            fp_hash = after_fingerprint.sha256 if after_fingerprint is not None else None
            scope_key = f"{action_sig}@hash={fp_hash}"
            if scope_key not in self._seen_read_scopes:
                self._seen_read_scopes.add(scope_key)
                discovered_new_info = True
                # Inspecting new files/ranges counts as informational progress (especially after a failure),
                # though consecutive inspection without ever mutating is still bounded by READ_WITHOUT_PROGRESS.
                progress_made = True
                progress_reason = f"Inspection '{tool_name}' revealed new scope/content."

        elif tool_name == "run_command" and success and (exit_code == 0 or exit_code is None):
            prev_failed_cmd = any(
                r.tool_name == "run_command" and ((not r.success) or (r.exit_code not in (None, 0)))
                for r in self.history
            )
            if prev_failed_cmd or is_verification:
                progress_made = True
                progress_reason = f"Command execution '{raw_target}' succeeded with exit_code={exit_code}."
                self._reset_local_streaks()

        elif tool_name == "finish_task" and success:
            progress_made = True
            progress_reason = "Task completion accepted via finish_task."
            self._reset_local_streaks()

        if not success or (tool_name == "run_command" and exit_code not in (None, 0)):
            self.last_failed_action = f"{tool_name}({canon_args})"
        elif progress_made:
            self.last_meaningful_action = f"{tool_name}({canon_args})"

        record = ActionSignatureRecord(
            step=step,
            tool_name=tool_name,
            canonical_args_sig=canon_args,
            action_signature=action_sig,
            target_path=raw_target,
            success=success and not (tool_name == "run_command" and exit_code not in (None, 0)),
            is_read_only=is_read_only,
            is_verification=is_verification,
            error_category=error_category,
            exit_code=exit_code,
            output_hash=out_hash,
            before_fingerprint=before_fingerprint,
            after_fingerprint=after_fingerprint,
            file_changed=file_changed,
            discovered_new_info=discovered_new_info,
            progress_made=progress_made,
            progress_reason=progress_reason,
        )
        self.history.append(record)
        if len(self.history) > self.window_size:
            self.history.pop(0)

        # ------------------------------------------------------------------
        # 1. Repeated finish_task rejection without intervening real progress
        # ------------------------------------------------------------------
        if tool_name == "finish_task" and not record.success:
            if self._finish_rejection_epoch == self._mutated_epoch:
                self._finish_rejection_streak += 1
            else:
                self._finish_rejection_epoch = self._mutated_epoch
                self._finish_rejection_streak = 1

            if self._finish_rejection_streak >= self.max_duplicate_actions:
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type=StagnationType.REPEATED_FINISH_REJECTION,
                    description=(
                        f"'finish_task' was rejected {self._finish_rejection_streak} times without "
                        "intervening workspace mutations or passing verification."
                    ),
                    repeated_count=self._finish_rejection_streak,
                    recommended_action=(
                        "Stop calling finish_task prematurely. Resolve the cited missing verification "
                        "or project structure issues first, verify with exit code 0, then retry finish_task."
                    ),
                    action_signature=action_sig,
                    progress_made=progress_made,
                    progress_reason=progress_reason,
                )

        # ------------------------------------------------------------------
        # 2. Repeated unchanged verification failure (same command/failure without file change)
        # ------------------------------------------------------------------
        if is_verification and not record.success:
            ver_sig = f"{action_sig}:{exit_code}:{out_hash}"
            if (
                self._last_failed_verification_sig == ver_sig
                and self._last_failed_verification_epoch == self._mutated_epoch
            ):
                self._failed_verification_streak += 1
            else:
                self._last_failed_verification_sig = ver_sig
                self._last_failed_verification_epoch = self._mutated_epoch
                self._failed_verification_streak = 1

            if self._failed_verification_streak >= self.max_unchanged_verification_failures:
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type=StagnationType.UNCHANGED_VERIFICATION_FAILURE,
                    description=(
                        f"Verification command '{raw_target}' failed {self._failed_verification_streak} "
                        "times with the exact same error and no workspace file changes in between."
                    ),
                    repeated_count=self._failed_verification_streak,
                    recommended_action=(
                        "Do not rerun the failing verification command blindly on unchanged files. "
                        "Read the failing source/test lines, apply an actual edit fixing the root cause, "
                        "and only then re-verify."
                    ),
                    action_signature=action_sig,
                    progress_made=progress_made,
                    progress_reason=progress_reason,
                )

        # ------------------------------------------------------------------
        # 3. Repeated NOOP edit/write (write_file/edit_file succeeds with unchanged file content)
        # ------------------------------------------------------------------
        if (
            tool_name in ("write_file", "edit_file")
            and record.success
            and before_fingerprint is not None
            and after_fingerprint is not None
            and not file_changed
        ):
            noop_count = 0
            for prev in reversed(self.history):
                if (
                    prev.tool_name in ("write_file", "edit_file")
                    and prev.success
                    and prev.target_path == raw_target
                    and not prev.file_changed
                ):
                    noop_count += 1
                else:
                    break
            if noop_count >= self.max_noop_edits:
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type=StagnationType.NOOP_EDIT,
                    description=(
                        f"'{tool_name}' on '{raw_target}' left file contents identical "
                        f"{noop_count} consecutive times."
                    ),
                    repeated_count=noop_count,
                    recommended_action=(
                        f"Read '{raw_target}' using read_file(include_line_numbers=True) and change "
                        "actual target content rather than rewriting identical file bytes."
                    ),
                    action_signature=action_sig,
                    progress_made=progress_made,
                    progress_reason=progress_reason,
                )

        # ------------------------------------------------------------------
        # 4. Repeated identical failed action (allowing unchanged read-only steps in between!)
        # ------------------------------------------------------------------
        if not record.success:
            identical_fail_count = 1
            same_category = True
            for prev in reversed(self.history[:-1]):
                if prev.file_changed:
                    break
                if prev.is_read_only and not prev.file_changed:
                    # Intervening inspection reads without file mutation do not mask identical edit/cmd loop
                    if (
                        prev.tool_name == tool_name
                        and prev.action_signature == action_sig
                        and not prev.success
                    ):
                        identical_fail_count += 1
                        if prev.error_category != error_category:
                            same_category = False
                    continue
                if (
                    prev.tool_name == tool_name
                    and prev.action_signature == action_sig
                    and not prev.success
                ):
                    identical_fail_count += 1
                    if prev.error_category != error_category:
                        same_category = False
                else:
                    break

            if identical_fail_count >= self.max_duplicate_actions:
                stagn_type = (
                    StagnationType.DUPLICATE_ACTION
                    if (identical_fail_count == 2 and same_category)
                    else StagnationType.REPEATED_FAILURE
                )
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type=stagn_type,
                    description=(
                        f"Identical failing call '{tool_name}' repeated {identical_fail_count} times "
                        f"with identical arguments ({canon_args[:120]}) and no intervening file changes."
                    ),
                    repeated_count=identical_fail_count,
                    recommended_action=(
                        f"Change approach or inspect actual target files cleanly instead of repeating "
                        f"identical failing '{tool_name}' arguments."
                    ),
                    action_signature=action_sig,
                    progress_made=progress_made,
                    progress_reason=progress_reason,
                )

        # ------------------------------------------------------------------
        # 5. Repeated read-only operations without discovering new information
        # ------------------------------------------------------------------
        if is_read_only and not record.file_changed:
            identical_readonly_count = 0
            for prev in reversed(self.history):
                if (
                    prev.is_read_only
                    and prev.action_signature == action_sig
                    and prev.output_hash == out_hash
                    and not prev.file_changed
                ):
                    identical_readonly_count += 1
                else:
                    break
            if identical_readonly_count >= self.max_readonly_stagnation_calls:
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type=StagnationType.READ_WITHOUT_PROGRESS,
                    description=(
                        f"Repeated identical read-only call '{tool_name}' {identical_readonly_count} "
                        "times with identical output and no intervening changes."
                    ),
                    repeated_count=identical_readonly_count,
                    recommended_action=(
                        "Stop repeating the same inspection call. Act on the inspected information, "
                        "read a different file/line range, or complete verification."
                    ),
                    action_signature=action_sig,
                    progress_made=progress_made,
                    progress_reason=progress_reason,
                )

        if len(self.history) >= self.max_readonly_stagnation_calls:
            ro_tail = self.history[-self.max_readonly_stagnation_calls :]
            if all(r.is_read_only and not r.discovered_new_info for r in ro_tail):
                return StagnationReport(
                    is_stagnant=True,
                    stagnation_type=StagnationType.READ_WITHOUT_PROGRESS,
                    description=(
                        f"Executed {len(ro_tail)} consecutive read-only inspections without "
                        "discovering new files, line ranges, or modified content."
                    ),
                    repeated_count=len(ro_tail),
                    recommended_action=(
                        "Stop repeating identical workspace inspections. Apply a concrete implementation "
                        "change, inspect an unread file/line range, or complete verification."
                    ),
                    action_signature=action_sig,
                    progress_made=progress_made,
                    progress_reason=progress_reason,
                )

        # ------------------------------------------------------------------
        # 6. Circular alternating (A -> B -> A -> B) or 3-step periodic (A -> B -> C -> A -> B -> C) loops
        # ------------------------------------------------------------------
        for period in (2, 3):
            needed = period * 2
            if len(self.history) >= needed:
                block_a = self.history[-needed : -period]
                block_b = self.history[-period:]
                sigs_a = [r.action_signature for r in block_a]
                sigs_b = [r.action_signature for r in block_b]
                # Require non-trivial cycle (>= 2 distinct signatures) with zero workspace file changes
                no_mutations = not any(r.file_changed for r in (block_a + block_b))
                distinct_actions = len(set(sigs_a)) >= 2
                outcomes_repeat = all(
                    a.success == b.success and a.output_hash == b.output_hash
                    for a, b in zip(block_a, block_b)
                )
                if no_mutations and distinct_actions and sigs_a == sigs_b and outcomes_repeat:
                    cycle_desc = " -> ".join(r.tool_name for r in block_a)
                    return StagnationReport(
                        is_stagnant=True,
                        stagnation_type=StagnationType.CIRCULAR_LOOP,
                        description=(
                            f"Detected {period}-step circular loop ({cycle_desc}) repeating "
                            "with identical outcomes and zero file modifications."
                        ),
                        repeated_count=2,
                        recommended_action=(
                            "Break the repeating action cycle immediately. Select a genuinely different "
                            "action, narrow the edit target, or complete task verification."
                        ),
                        action_signature=action_sig,
                        progress_made=progress_made,
                        progress_reason=progress_reason,
                    )

        return StagnationReport(
            is_stagnant=False,
            action_signature=action_sig,
            progress_made=progress_made,
            progress_reason=progress_reason,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize StagnationDetector sliding window and streak state cleanly."""
        return {
            "window_size": self.window_size,
            "max_duplicate_actions": self.max_duplicate_actions,
            "max_noop_edits": self.max_noop_edits,
            "max_readonly_stagnation_calls": self.max_readonly_stagnation_calls,
            "max_unchanged_verification_failures": self.max_unchanged_verification_failures,
            "history": [rec.model_dump(mode="json") for rec in self.history],
            "seen_file_hashes": dict(self._seen_file_hashes),
            "seen_read_scopes": sorted(self._seen_read_scopes),
            "mutated_epoch": self._mutated_epoch,
            "last_failed_verification_sig": self._last_failed_verification_sig,
            "last_failed_verification_epoch": self._last_failed_verification_epoch,
            "failed_verification_streak": self._failed_verification_streak,
            "finish_rejection_streak": self._finish_rejection_streak,
            "finish_rejection_epoch": self._finish_rejection_epoch,
            "last_meaningful_action": self.last_meaningful_action,
            "last_failed_action": self.last_failed_action,
            "modified_files": list(self.modified_files),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        workspace_root: Optional[Path] = None,
    ) -> "StagnationDetector":
        """Reconstruct a validated StagnationDetector instance from checkpoint state."""
        if not isinstance(data, dict):
            raise ValueError("Serialized StagnationDetector must be a dict.")
        detector = cls(
            window_size=int(data.get("window_size", 12)),
            max_duplicate_actions=int(data.get("max_duplicate_actions", 2)),
            max_noop_edits=int(data.get("max_noop_edits", 2)),
            max_readonly_stagnation_calls=int(data.get("max_readonly_stagnation_calls", 3)),
            max_unchanged_verification_failures=int(
                data.get("max_unchanged_verification_failures", 2)
            ),
            workspace_root=workspace_root,
        )
        raw_history = data.get("history", [])
        if not isinstance(raw_history, list):
            raise ValueError("Serialized StagnationDetector.history must be a list.")
        detector.history = [
            ActionSignatureRecord.model_validate(item) for item in raw_history[-detector.window_size :]
        ]
        seen_hashes = data.get("seen_file_hashes") or {}
        if isinstance(seen_hashes, dict):
            detector._seen_file_hashes = {
                str(k): (str(v) if v is not None else None) for k, v in seen_hashes.items()
            }
        seen_scopes = data.get("seen_read_scopes") or []
        if isinstance(seen_scopes, list):
            detector._seen_read_scopes = {str(s) for s in seen_scopes}
        detector._mutated_epoch = int(data.get("mutated_epoch", 0))
        detector._last_failed_verification_sig = data.get("last_failed_verification_sig")
        detector._last_failed_verification_epoch = int(
            data.get("last_failed_verification_epoch", -1)
        )
        detector._failed_verification_streak = int(data.get("failed_verification_streak", 0))
        detector._finish_rejection_streak = int(data.get("finish_rejection_streak", 0))
        detector._finish_rejection_epoch = int(data.get("finish_rejection_epoch", -1))
        detector.last_meaningful_action = data.get("last_meaningful_action")
        detector.last_failed_action = data.get("last_failed_action")
        mod_files = data.get("modified_files") or []
        if isinstance(mod_files, list):
            detector.modified_files = [str(f) for f in mod_files]
        return detector
