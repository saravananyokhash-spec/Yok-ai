"""Path security and containment validation for workspace tools.

Ensures that all file operations remain strictly contained within the canonical
workspace root directory, preventing directory traversal attacks, symlink escapes,
cross-drive access, and Windows reserved device name exploitation.

Residual Security Limitations (TOCTOU Disclosure):
While this validator resolves canonical paths and verifies containment prior to
filesystem operations, standard user-space filesystem operations are inherently
subject to Time-Of-Check to Time-Of-Use (TOCTOU) race conditions if external processes
concurrently mutate directory junctions or symbolic links.
"""

import os
from pathlib import Path
import re
import stat
from typing import Optional, Set, Union

from yok_ai.exceptions import (
    ToolArgumentError,
    ToolExecutionError,
    WorkspaceSecurityError,
)

# Windows FILE_ATTRIBUTE_REPARSE_POINT bitmask (covers symlinks, NTFS junctions, mount points)
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

# Drive-relative pattern such as 'C:foo.txt' (drive colon NOT followed by slash/backslash)
_DRIVE_RELATIVE_RE = re.compile(r"^[A-Za-z]:(?![\\/])")
# Device namespace prefix such as \\.\ or \\?\ (or forward-slash equivalents)
_DEVICE_NAMESPACE_RE = re.compile(r"^(?:\\\\|//)[.?](?:[\\/]|$)")
# UNC network path prefix such as \\server\share or //server/share
_UNC_PREFIX_RE = re.compile(r"^(?:\\\\|//)")

# Reserved MS-DOS device names on Windows that must be rejected to prevent OS hangs
_RESERVED_DEVICE_NAMES: Set[str] = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
}

# Invalid characters in Windows filename components
_INVALID_FILENAME_CHARS: Set[str] = {'<', '>', '"', '|', '?', '*'}


def is_reparse_point(path: Path) -> bool:
    """Return True if path is a POSIX/Windows symlink or a Windows NTFS junction/reparse point.

    Never follows the target link (uses os.lstat / st_file_attributes).
    """
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True

    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except PermissionError as err:
        raise WorkspaceSecurityError(
            f"Permission denied while inspecting path component '{path}': {err}"
        ) from err
    except OSError:
        return False

    if stat.S_ISLNK(st.st_mode):
        return True

    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _FILE_ATTRIBUTE_REPARSE_POINT)


class WorkspacePathValidator:
    """Validates and canonicalizes filesystem paths against a workspace boundary."""

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        """Initialize the validator with a canonical workspace root.

        Args:
            workspace_root: Directory path serving as the containment boundary.
                If None, resolves Path.cwd().resolve().
        """
        if workspace_root is None:
            self._workspace_root = Path.cwd().resolve()
        else:
            self._workspace_root = Path(workspace_root).resolve()

        if not self._workspace_root.exists():
            raise WorkspaceSecurityError(
                f"Workspace root directory does not exist: '{self._workspace_root}'"
            )
        if not self._workspace_root.is_dir():
            raise WorkspaceSecurityError(
                f"Workspace root must be a directory: '{self._workspace_root}'"
            )

        self._normalized_root = os.path.normcase(os.path.abspath(str(self._workspace_root)))

    @property
    def workspace_root(self) -> Path:
        """Return the canonical, resolved workspace root path."""
        return self._workspace_root

    def _check_windows_special_paths(self, path_str: str) -> None:
        """Reject Windows device namespaces, UNC network paths, and drive-relative paths."""
        if _DEVICE_NAMESPACE_RE.match(path_str):
            raise WorkspaceSecurityError(
                f"Security Violation: Windows device or extended-length namespace path is forbidden: '{path_str}'"
            )
        if _UNC_PREFIX_RE.match(path_str):
            raise WorkspaceSecurityError(
                f"Security Violation: UNC network share paths are forbidden: '{path_str}'"
            )
        if _DRIVE_RELATIVE_RE.match(path_str):
            raise WorkspaceSecurityError(
                f"Security Violation: Drive-relative paths (e.g. 'C:file.txt') are forbidden: '{path_str}'"
            )

    def _check_forbidden_syntax(self, raw_path: Path) -> None:
        """Reject reserved device names, ADS colons, and illegal characters."""
        parts = raw_path.parts
        if not parts:
            return

        # Check for alternate data streams (ADS) or colons past the drive specification
        for idx, part in enumerate(parts):
            # On Windows, absolute drive anchors (e.g. 'C:\\' or 'D:/') appear in parts[0]
            if idx == 0 and re.match(r"^[A-Za-z]:[\\/]+$", part):
                continue
            if idx == 0 and len(part) >= 2 and part[1] == ":" and part[0].isalpha():
                remainder = part[2:].lstrip("\\/")
                if ":" in remainder:
                    raise WorkspaceSecurityError(
                        f"Alternate Data Stream (colon) syntax is forbidden: '{part}'"
                    )
            else:
                if ":" in part:
                    raise WorkspaceSecurityError(
                        f"Alternate Data Stream (colon) syntax is forbidden: '{part}'"
                    )

            # Check invalid characters
            for char in part:
                if char in _INVALID_FILENAME_CHARS or ord(char) < 32:
                    raise WorkspaceSecurityError(
                        f"Invalid character {char!r} in path component: '{part}'"
                    )

            # Check reserved device names (e.g. 'CON', 'nul.txt', 'com1.dat')
            stem = part.split(".")[0].strip().upper()
            if stem in _RESERVED_DEVICE_NAMES:
                raise WorkspaceSecurityError(
                    f"Path contains reserved Windows device name: '{part}'"
                )

    def _is_contained(self, candidate: Path) -> bool:
        """Check if a path is inside or identical to the workspace root using OS-appropriate case folding."""
        try:
            if candidate.is_relative_to(self._workspace_root):
                return True
        except ValueError:
            return False

        # Secondary Windows case-insensitive comparison on normalized paths
        try:
            norm_cand = os.path.normcase(os.path.abspath(str(candidate)))
            common = os.path.commonpath([self._normalized_root, norm_cand])
            return common == self._normalized_root
        except (ValueError, OSError):
            return False

    def _check_intermediate_reparse_points(
        self, candidate: Path, raw_input: str
    ) -> None:
        """Verify no existing intermediate or terminal reparse point/junction/symlink escapes the workspace."""
        # Normalize lexical parts without following symlinks so we walk every component below workspace_root
        try:
            lexical = Path(os.path.abspath(str(candidate)))
            norm_lex = os.path.normcase(str(lexical))
            root_parts = Path(self._normalized_root).parts
            lex_parts = Path(norm_lex).parts
        except (ValueError, OSError):
            return

        # Only walk intermediate components strictly under workspace_root when lexically rooted there
        if len(lex_parts) <= len(root_parts) or lex_parts[: len(root_parts)] != root_parts:
            return

        rel_count = len(lex_parts) - len(root_parts)
        rel_parts = lexical.parts[-rel_count:]
        curr = self._workspace_root
        for component in rel_parts:
            curr = curr / component
            if not curr.exists() and not is_reparse_point(curr):
                break
            if is_reparse_point(curr):
                try:
                    resolved_comp = curr.resolve(strict=True)
                except OSError as err:
                    raise WorkspaceSecurityError(
                        f"Security Violation: Broken or unreadable symlink/junction in '{raw_input}': {err}"
                    ) from err
                if not self._is_contained(resolved_comp):
                    raise WorkspaceSecurityError(
                        f"Security Violation: Symlink or Windows junction component in '{raw_input}' "
                        f"resolves outside workspace root '{self._workspace_root}'."
                    )
                # Continue walking from resolved in-workspace target
                curr = resolved_comp

    def validate_path(
        self,
        path: Union[str, Path],
        must_exist: bool = False,
        must_be_dir: bool = False,
        must_be_file: bool = False,
    ) -> Path:
        """Validate, resolve, and enforce containment for a given path.

        Args:
            path: String or Path to validate.
            must_exist: If True, raises ToolExecutionError if path does not exist.
            must_be_dir: If True, asserts target exists and is a directory.
            must_be_file: If True, asserts target exists and is a regular file.

        Returns:
            Resolved canonical Path inside the workspace root.

        Raises:
            ToolArgumentError: If path value or type is invalid.
            WorkspaceSecurityError: If path attempts to escape workspace boundaries.
            ToolExecutionError: If existence or type constraints are violated.
        """
        if path is None:
            raise ToolArgumentError("Path cannot be None.")
        if not isinstance(path, (str, Path)):
            raise ToolArgumentError(
                f"Path must be a string or Path, got {type(path).__name__}."
            )

        path_str = str(path).strip()
        if not path_str:
            raise ToolArgumentError("Path cannot be empty or whitespace-only.")
        if "\x00" in path_str:
            raise WorkspaceSecurityError("Path cannot contain null bytes.")

        self._check_windows_special_paths(path_str)
        raw_path = Path(path_str)

        self._check_forbidden_syntax(raw_path)

        # Anchor relative paths to the immutable workspace root
        if not raw_path.is_absolute():
            candidate = self._workspace_root / raw_path
        else:
            candidate = raw_path

        # Inspect intermediate reparse points / junctions / symlinks before resolution
        self._check_intermediate_reparse_points(candidate, path_str)

        # Validate deepest existing parent first to catch symlink/junction escapes
        try:
            curr = candidate
            while not curr.exists() and curr != curr.parent:
                curr = curr.parent

            resolved_ancestor = curr.resolve()
        except PermissionError as err:
            raise WorkspaceSecurityError(
                f"Permission denied while validating path '{path}': {err}"
            ) from err
        except OSError as err:
            raise WorkspaceSecurityError(
                f"Failed to resolve ancestor path for '{path}': {err}"
            ) from err

        if not self._is_contained(resolved_ancestor):
            raise WorkspaceSecurityError(
                f"Path '{path}' resolves outside workspace boundary '{self._workspace_root}'"
            )

        # Canonicalize the candidate
        try:
            resolved = candidate.resolve()
        except PermissionError as err:
            raise WorkspaceSecurityError(
                f"Permission denied while resolving path '{path}': {err}"
            ) from err
        except OSError as err:
            raise WorkspaceSecurityError(
                f"Failed to resolve path '{path}': {err}"
            ) from err

        if not self._is_contained(resolved):
            raise WorkspaceSecurityError(
                f"Path '{path}' resolves outside workspace boundary '{self._workspace_root}'"
            )

        # Secondary OS realpath verification for Windows junctions / mount points
        try:
            real_resolved = Path(os.path.realpath(resolved))
            if not self._is_contained(real_resolved):
                raise WorkspaceSecurityError(
                    f"Path '{path}' resolves outside workspace boundary '{self._workspace_root}'"
                )
        except WorkspaceSecurityError:
            raise
        except OSError as err:
            raise WorkspaceSecurityError(
                f"Failed to verify real path for '{path}': {err}"
            ) from err

        # Type and existence checks
        if must_exist and not resolved.exists():
            raise ToolExecutionError(f"Path does not exist: '{path}'")

        if must_be_dir:
            if not resolved.exists():
                raise ToolExecutionError(f"Directory does not exist: '{path}'")
            if not resolved.is_dir():
                raise ToolExecutionError(f"Path is not a directory: '{path}'")

        if must_be_file:
            if not resolved.exists():
                raise ToolExecutionError(f"File does not exist: '{path}'")
            if not resolved.is_file():
                raise ToolExecutionError(f"Path is not a regular file: '{path}'")

        return resolved

    def validate_for_write(
        self,
        path: Union[str, Path],
        create_parents: bool = True,
    ) -> Path:
        """Validate destination path intended for file creation or overwrite.

        Args:
            path: Destination file path.
            create_parents: Whether missing parent directories are allowed.

        Returns:
            Resolved destination Path inside the workspace root.

        Raises:
            ToolArgumentError: If path value or type is invalid.
            WorkspaceSecurityError: If path attempts to escape workspace boundaries.
            ToolExecutionError: If destination is an existing directory or parents missing.
        """
        resolved = self.validate_path(path, must_exist=False)

        # Reject writing to an existing directory
        if resolved.exists() and resolved.is_dir():
            raise ToolExecutionError(
                f"Cannot write to '{path}': target is an existing directory. write_file is for files only; a file cannot be written there. Nothing was changed."
            )

        # Check if any existing ancestor between workspace_root and destination is a regular file
        curr = resolved.parent
        while curr != self._workspace_root and curr != curr.parent:
            if curr.exists() and not curr.is_dir():
                rel_ancestor = curr.relative_to(self._workspace_root)
                raise ToolExecutionError(
                    f"Cannot write to '{path}': ancestor path '{rel_ancestor}' exists and is a regular file, not a directory."
                )
            curr = curr.parent

        # Check parent directory constraints
        parent = resolved.parent
        if not create_parents and not parent.exists():
            raise ToolExecutionError(
                f"Parent directory does not exist for '{path}' and create_parents is False. Call write_file with create_parents=True to create parent directories automatically, or use create_directory first."
            )

        return resolved

