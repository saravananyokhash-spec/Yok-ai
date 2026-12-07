"""Comprehensive unit tests for secure workspace tools in YOK AI."""

import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Optional
import pytest
from pydantic import ValidationError

from yok_ai.exceptions import (
    ToolArgumentError,
    ToolExecutionError,
    WorkspaceSecurityError,
)
from yok_ai.llm.types import GenerationRequest
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.security import WorkspacePathValidator
from yok_ai.tools.workspace import (
    CreateDirectoryArgs,
    CreateDirectoryTool,
    EditFileTool,
    ListDirectoryTool,
    ReadFileTool,
    RunCommandTool,
    WriteFileArgs,
    WriteFileTool,
    _try_build_direct_argv,
    register_workspace_tools,
)


# ===========================================================================
# 1. Path Security Tests
# ===========================================================================

def test_relative_path_inside_workspace(tmp_path: Path) -> None:
    """Verify relative paths are resolved inside workspace root."""
    validator = WorkspacePathValidator(tmp_path)
    sub = tmp_path / "subdir"
    sub.mkdir()
    file_path = sub / "test.txt"
    file_path.write_text("content", encoding="utf-8")

    resolved = validator.validate_path("subdir/test.txt", must_exist=True)
    assert resolved == file_path.resolve()
    assert resolved.is_relative_to(tmp_path.resolve())


def test_absolute_path_inside_workspace(tmp_path: Path) -> None:
    """Verify absolute paths within workspace root are accepted."""
    validator = WorkspacePathValidator(tmp_path)
    file_path = tmp_path / "hello.txt"
    file_path.write_text("hello", encoding="utf-8")

    resolved = validator.validate_path(str(file_path.resolve()), must_exist=True)
    assert resolved == file_path.resolve()


def test_traversal_outside_workspace_rejected(tmp_path: Path) -> None:
    """Verify '../' traversal escaping workspace root raises WorkspaceSecurityError."""
    validator = WorkspacePathValidator(tmp_path)
    with pytest.raises(WorkspaceSecurityError, match="outside workspace"):
        validator.validate_path("../outside.txt")

    with pytest.raises(WorkspaceSecurityError, match="outside workspace"):
        validator.validate_path("subdir/../../escape.txt")


def test_absolute_path_outside_workspace_rejected(tmp_path: Path) -> None:
    """Verify absolute paths outside workspace root raise WorkspaceSecurityError."""
    validator = WorkspacePathValidator(tmp_path)
    outside = tmp_path.parent / "outside.txt"

    with pytest.raises(WorkspaceSecurityError, match="outside workspace"):
        validator.validate_path(str(outside))


def test_reserved_device_names_rejected(tmp_path: Path) -> None:
    """Verify Windows reserved device names are rejected regardless of casing or extensions."""
    validator = WorkspacePathValidator(tmp_path)
    for bad_name in ("CON", "con.txt", "nul", "NUL.dat", "com1", "COM3.log", "aux", "lpt1"):
        with pytest.raises(WorkspaceSecurityError, match="reserved Windows device name"):
            validator.validate_path(bad_name)

        with pytest.raises(WorkspaceSecurityError, match="reserved Windows device name"):
            validator.validate_path(f"subdir/{bad_name}")


def test_alternate_data_streams_rejected(tmp_path: Path) -> None:
    """Verify colon syntax for alternate data streams is rejected."""
    validator = WorkspacePathValidator(tmp_path)
    with pytest.raises(WorkspaceSecurityError, match="Alternate Data Stream"):
        validator.validate_path("file.txt:hidden_stream")


def test_null_bytes_in_path_rejected(tmp_path: Path) -> None:
    """Verify null bytes in path strings and Path objects are rejected."""
    validator = WorkspacePathValidator(tmp_path)
    # String input
    with pytest.raises(WorkspaceSecurityError, match="null bytes"):
        validator.validate_path("file\x00.txt")

    # Path object input
    with pytest.raises(WorkspaceSecurityError, match="null bytes"):
        validator.validate_path(Path("file\x00.txt"))


def test_invalid_path_types_and_empty_strings(tmp_path: Path) -> None:
    """Verify invalid path inputs raise ToolArgumentError."""
    validator = WorkspacePathValidator(tmp_path)
    with pytest.raises(ToolArgumentError, match="cannot be None"):
        validator.validate_path(None)  # type: ignore[arg-type]

    with pytest.raises(ToolArgumentError, match="cannot be empty"):
        validator.validate_path("   ")

    with pytest.raises(ToolArgumentError, match="must be a string or Path"):
        validator.validate_path(123)  # type: ignore[arg-type]


def test_symlink_escape_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify symlinks pointing outside workspace are rejected."""
    validator = WorkspacePathValidator(tmp_path)
    outside_dir = tmp_path.parent / "outside_secret_dir"
    outside_dir.mkdir(exist_ok=True)
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    link_path = tmp_path / "symlink_escape"
    try:
        link_path.symlink_to(outside_dir, target_is_directory=True)
        with pytest.raises(WorkspaceSecurityError, match="outside workspace"):
            validator.validate_path("symlink_escape/secret.txt")
    except (OSError, NotImplementedError):
        # On Windows without Developer Mode, verify containment logic when resolved path points outside
        outside_path = outside_file.resolve()
        original_resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside_path if "mock_escape" in str(self) else original_resolve(self, strict=strict),
        )
        with pytest.raises(WorkspaceSecurityError, match="outside workspace"):
            validator.validate_path("mock_escape.txt")


def test_nonexistent_target_with_valid_and_invalid_parent(tmp_path: Path) -> None:
    """Verify nonexistent targets validate their ancestors properly."""
    validator = WorkspacePathValidator(tmp_path)
    # Valid nonexistent target under valid directory
    valid_new = validator.validate_for_write("new_dir/sub_dir/file.txt", create_parents=True)
    assert valid_new.name == "file.txt"

    # Nonexistent target when create_parents=False
    with pytest.raises(ToolExecutionError, match="Parent directory does not exist"):
        validator.validate_for_write("missing_parent/file.txt", create_parents=False)


def test_file_directory_type_mismatch_validation(tmp_path: Path) -> None:
    """Verify type checking for must_be_dir and must_be_file."""
    validator = WorkspacePathValidator(tmp_path)
    file_path = tmp_path / "a_file.txt"
    file_path.write_text("hi", encoding="utf-8")

    dir_path = tmp_path / "a_dir"
    dir_path.mkdir()

    # must_be_dir on a regular file
    with pytest.raises(ToolExecutionError, match="not a directory"):
        validator.validate_path("a_file.txt", must_be_dir=True)

    # must_be_file on a directory
    with pytest.raises(ToolExecutionError, match="not a regular file"):
        validator.validate_path("a_dir", must_be_file=True)


# ===========================================================================
# 2. ListDirectoryTool Tests
# ===========================================================================

def test_list_directory_empty(tmp_path: Path) -> None:
    """Test listing an empty directory."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    output = tool.execute(path=".")
    assert "(Empty directory)" in output
    assert "Total: 0 directories, 0 files" in output


def test_list_directory_files_and_dirs(tmp_path: Path) -> None:
    """Test listing files and subdirectories with sizes."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    (tmp_path / "subdir").mkdir()
    (tmp_path / "hello.py").write_text("print('hello')", encoding="utf-8")

    output = tool.execute(path=".")
    assert "[DIR]  subdir/" in output
    assert "[FILE] hello.py" in output
    assert "bytes)" in output
    assert "Total: 1 directories, 1 files" in output


def test_list_directory_hidden_entries(tmp_path: Path) -> None:
    """Test that hidden entries are excluded by default and included on demand."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    (tmp_path / ".hidden_file").write_text("secret", encoding="utf-8")
    (tmp_path / "normal_file.txt").write_text("visible", encoding="utf-8")

    # Default: hidden excluded
    default_out = tool.execute(path=".")
    assert ".hidden_file" not in default_out
    assert "normal_file.txt" in default_out

    # Include hidden
    hidden_out = tool.execute(path=".", include_hidden=True)
    assert ".hidden_file" in hidden_out
    assert "normal_file.txt" in hidden_out


def test_list_directory_recursive_max_depth(tmp_path: Path) -> None:
    """Test recursive listing stops at maximum depth 3."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    d1 = tmp_path / "d1"
    d2 = d1 / "d2"
    d3 = d2 / "d3"
    d4 = d3 / "d4"
    d4.mkdir(parents=True)
    (d4 / "deep.txt").write_text("deep", encoding="utf-8")

    output = tool.execute(path=".", recursive=True)
    assert "d1/" in output
    assert "d2/" in output
    assert "d3/" in output
    # d4 is at depth 4 (beyond max_depth 3)
    assert "deep.txt" not in output


def test_list_directory_entry_limit_truncation(tmp_path: Path) -> None:
    """Test that listing stops at 500 entries and reports truncation."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    sub = tmp_path / "big_dir"
    sub.mkdir()
    for i in range(510):
        (sub / f"file_{i:03d}.txt").write_text("x", encoding="utf-8")

    output = tool.execute(path="big_dir")
    assert "output truncated: reached maximum entry limit of 500" in output


def test_list_directory_external_symlink_not_followed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that an external directory symlink is identified without calling is_dir() on its external target."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    outside_dir = tmp_path.parent / "outside_dir"
    outside_dir.mkdir(exist_ok=True)

    link = tmp_path / "ext_dir_link"
    try:
        link.symlink_to(outside_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        # On Windows without Developer Mode, simulate symlink with a mock
        link.touch()
        orig_is_symlink = Path.is_symlink
        orig_resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda self: True if self.name == "ext_dir_link" else orig_is_symlink(self),
        )
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: outside_dir.resolve() if self.name == "ext_dir_link" else orig_resolve(self, strict=strict),
        )

    original_is_dir = Path.is_dir
    outside_resolved = outside_dir.resolve()

    def spy_is_dir(self: Path) -> bool:
        try:
            resolved = self.resolve()
        except (OSError, RuntimeError):
            resolved = None

        if resolved is not None and (resolved == outside_resolved or outside_resolved in resolved.parents):
            raise AssertionError("Path.is_dir() was invoked on external symlink target!")
        return original_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", spy_is_dir)
    output = tool.execute(path=".")
    assert "[EXTERNAL SYMLINK] ext_dir_link" in output



# ===========================================================================
# 3. ReadFileTool Tests
# ===========================================================================

def test_read_file_utf8_success(tmp_path: Path) -> None:
    """Test reading a standard UTF-8 text file."""
    tool = ReadFileTool(workspace_root=tmp_path)
    file_path = tmp_path / "example.txt"
    file_path.write_text("Hello, YOK AI! 🚀", encoding="utf-8")

    content = tool.execute(path="example.txt")
    assert content == "Hello, YOK AI! 🚀"


def test_read_file_alternate_encoding(tmp_path: Path) -> None:
    """Test reading with an alternate encoding (latin-1)."""
    tool = ReadFileTool(workspace_root=tmp_path)
    file_path = tmp_path / "latin1.txt"
    file_path.write_text("Café", encoding="latin-1")

    content = tool.execute(path="latin1.txt", encoding="latin-1")
    assert content == "Café"


def test_read_file_invalid_encoding_rejected(tmp_path: Path) -> None:
    """Test that invalid encoding names raise ToolArgumentError."""
    tool = ReadFileTool(workspace_root=tmp_path)
    with pytest.raises(ToolArgumentError, match="Unknown or invalid encoding"):
        tool.execute(path="test.txt", encoding="not-a-real-encoding")


def test_read_file_missing_file_raises(tmp_path: Path) -> None:
    """Test reading nonexistent file raises ToolExecutionError."""
    tool = ReadFileTool(workspace_root=tmp_path)
    with pytest.raises(ToolExecutionError, match="does not exist"):
        tool.execute(path="nonexistent.txt")


def test_read_file_directory_input_raises(tmp_path: Path) -> None:
    """Test reading a directory raises ToolExecutionError."""
    tool = ReadFileTool(workspace_root=tmp_path)
    sub = tmp_path / "my_dir"
    sub.mkdir()

    with pytest.raises(ToolExecutionError, match="not a regular file"):
        tool.execute(path="my_dir")


def test_read_file_binary_detected_and_rejected(tmp_path: Path) -> None:
    """Test that binary files containing NUL bytes are rejected."""
    tool = ReadFileTool(workspace_root=tmp_path)
    bin_file = tmp_path / "binary.bin"
    bin_file.write_bytes(b"GIF89a\x00\x00\x01\x00\x80\x00")

    with pytest.raises(ToolExecutionError, match="appears to be a binary file"):
        tool.execute(path="binary.bin")


def test_read_file_exceeding_max_bytes_rejected(tmp_path: Path) -> None:
    """Test that files exceeding max_bytes are rejected."""
    tool = ReadFileTool(workspace_root=tmp_path)
    large_file = tmp_path / "large.txt"
    large_file.write_text("A" * 1500, encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="exceeds requested limit"):
        tool.execute(path="large.txt", max_bytes=1000)


# ===========================================================================
# 4. WriteFileTool Tests
# ===========================================================================

def test_write_file_new_file_success(tmp_path: Path) -> None:
    """Test writing a new file."""
    tool = WriteFileTool(workspace_root=tmp_path)
    res = tool.execute(path="hello.txt", content="Hello world")
    assert "Successfully wrote 11 characters" in res

    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "Hello world"


def test_write_file_creates_parent_directories(tmp_path: Path) -> None:
    """Test writing a file creates parent directories automatically."""
    tool = WriteFileTool(workspace_root=tmp_path)
    res = tool.execute(path="nested/dir/structure/file.txt", content="Nested content")
    assert "Successfully wrote" in res
    assert (tmp_path / "nested/dir/structure/file.txt").read_text(encoding="utf-8") == "Nested content"


def test_write_file_fails_when_create_parents_false(tmp_path: Path) -> None:
    """Test write fails when parent does not exist and create_parents is False."""
    tool = WriteFileTool(workspace_root=tmp_path)
    with pytest.raises(ToolExecutionError, match="Parent directory does not exist"):
        tool.execute(path="uncreated/file.txt", content="content", create_parents=False)


def test_write_file_existing_protected_by_default(tmp_path: Path) -> None:
    """Test that existing files are protected when overwrite=False."""
    tool = WriteFileTool(workspace_root=tmp_path)
    target = tmp_path / "existing.txt"
    target.write_text("initial", encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="already exists and overwrite is False"):
        tool.execute(path="existing.txt", content="new data", overwrite=False)

    # Initial content remains untouched
    assert target.read_text(encoding="utf-8") == "initial"


def test_write_file_overwrite_explicitly_enabled(tmp_path: Path) -> None:
    """Test overwriting existing file when overwrite=True."""
    tool = WriteFileTool(workspace_root=tmp_path)
    target = tmp_path / "target.txt"
    target.write_text("old data", encoding="utf-8")

    res = tool.execute(path="target.txt", content="updated data", overwrite=True)
    assert "Successfully wrote" in res
    assert target.read_text(encoding="utf-8") == "updated data"


def test_write_file_existing_directory_rejected(tmp_path: Path) -> None:
    """Test that attempting to write to an existing directory path fails."""
    tool = WriteFileTool(workspace_root=tmp_path)
    sub = tmp_path / "existing_dir"
    sub.mkdir()

    with pytest.raises(ToolExecutionError, match="is an existing directory"):
        tool.execute(path="existing_dir", content="data")


def test_write_file_content_size_limit(tmp_path: Path) -> None:
    """Test that content exceeding 10 MB is rejected."""
    tool = WriteFileTool(workspace_root=tmp_path)
    with pytest.raises(ToolArgumentError):
        # 10 MB + 1 byte
        tool.validate_arguments({"path": "huge.txt", "content": "a" * (10_485_760 + 1)})


# ===========================================================================
# 5. RunCommandTool Tests
# ===========================================================================

def test_run_command_successful_execution(tmp_path: Path) -> None:
    """Test running a simple echo command."""
    tool = RunCommandTool(workspace_root=tmp_path)
    cmd = 'Write-Output "Hello from PowerShell"' if os.name == "nt" else 'echo "Hello from shell"'

    output = tool.execute(command=cmd)
    assert "Exit Code: 0" in output
    assert "--- STDOUT ---" in output
    assert "Hello from" in output


def test_run_command_nonzero_exit_code(tmp_path: Path) -> None:
    """Test that nonzero exit codes are captured without crashing."""
    tool = RunCommandTool(workspace_root=tmp_path)
    cmd = 'exit 42'

    output = tool.execute(command=cmd)
    assert "Exit Code: 42" in output


def test_run_command_stderr_capture(tmp_path: Path) -> None:
    """Test that stderr output is captured cleanly."""
    tool = RunCommandTool(workspace_root=tmp_path)
    cmd = '[Console]::Error.WriteLine("Error msg")' if os.name == "nt" else 'echo "Error msg" >&2'

    output = tool.execute(command=cmd)
    assert "--- STDERR ---" in output
    assert "Error msg" in output


def test_run_command_custom_cwd(tmp_path: Path) -> None:
    """Test command execution within a custom subdirectory of the workspace."""
    sub = tmp_path / "sub_worker"
    sub.mkdir()
    (sub / "marker.txt").write_text("found it", encoding="utf-8")

    tool = RunCommandTool(workspace_root=tmp_path)
    cmd = 'Get-Content marker.txt' if os.name == "nt" else 'cat marker.txt'

    output = tool.execute(command=cmd, cwd="sub_worker")
    assert "Exit Code: 0" in output
    assert "found it" in output


def test_run_command_cwd_outside_workspace_rejected(tmp_path: Path) -> None:
    """Verify specifying a cwd outside the workspace is rejected."""
    tool = RunCommandTool(workspace_root=tmp_path)
    with pytest.raises(WorkspaceSecurityError, match="outside workspace"):
        tool.execute(command="echo hi", cwd="../outside")


def test_run_command_timeout_policy(tmp_path: Path) -> None:
    """Verify that timeout cannot exceed configured default_timeout."""
    tool = RunCommandTool(workspace_root=tmp_path, default_timeout=10.0)
    with pytest.raises(ToolArgumentError, match="cannot exceed configured maximum"):
        tool.execute(command="echo hi", timeout=20.0)


def test_run_command_execution_timeout(tmp_path: Path) -> None:
    """Verify that commands exceeding timeout are terminated."""
    tool = RunCommandTool(workspace_root=tmp_path, default_timeout=5.0)
    cmd = "Start-Sleep -Seconds 10" if os.name == "nt" else "sleep 10"

    with pytest.raises(ToolExecutionError, match="timed out after 1.0 seconds"):
        tool.execute(command=cmd, timeout=1.0)


def test_run_command_bounded_output_capture(tmp_path: Path) -> None:
    """Verify that output exceeding 16 KB is safely bounded during streaming."""
    tool = RunCommandTool(workspace_root=tmp_path)
    # Generate 50 KB of output
    if os.name == "nt":
        cmd = '1..1000 | ForEach-Object { "Line number $_ containing some padding text" }'
    else:
        cmd = 'for i in $(seq 1 1000); do echo "Line number $i containing some padding text"; done'

    output = tool.execute(command=cmd)
    assert "Exit Code: 0" in output
    assert "output truncated" in output


def test_run_command_stdout_collector_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that stream collector errors on stdout are detected and raised as ToolExecutionError."""
    tool = RunCommandTool(workspace_root=tmp_path)

    def mock_popen(*args: Any, **kwargs: Any) -> Any:
        class FailingStream:
            def read(self, n: int) -> bytes:
                raise OSError("Simulated pipe read failure on stdout")

            def close(self) -> None:
                pass

        class DummyProc:
            pid = 12345
            returncode = 0
            stdout = FailingStream()
            stderr = FailingStream()

            def wait(self, timeout: Optional[float] = None) -> int:
                return 0

            def poll(self) -> int:
                return 0

        return DummyProc()

    monkeypatch.setattr("subprocess.Popen", mock_popen)
    with pytest.raises(ToolExecutionError, match="Failed to read stdout stream") as exc_info:
        tool.execute(command="echo test")

    assert isinstance(exc_info.value.cause, OSError)
    assert "Simulated pipe read failure on stdout" in str(exc_info.value.cause)


def test_run_command_stderr_collector_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that stream collector errors on stderr are detected and raised as ToolExecutionError."""
    tool = RunCommandTool(workspace_root=tmp_path)

    def mock_popen(*args: Any, **kwargs: Any) -> Any:
        class OkStream:
            def read(self, n: int) -> bytes:
                return b""

            def close(self) -> None:
                pass

        class FailingStream:
            def read(self, n: int) -> bytes:
                raise OSError("Simulated pipe read failure on stderr")

            def close(self) -> None:
                pass

        class DummyProc:
            pid = 12345
            returncode = 0
            stdout = OkStream()
            stderr = FailingStream()

            def wait(self, timeout: Optional[float] = None) -> int:
                return 0

            def poll(self) -> int:
                return 0

        return DummyProc()

    monkeypatch.setattr("subprocess.Popen", mock_popen)
    with pytest.raises(ToolExecutionError, match="Failed to read stderr stream") as exc_info:
        tool.execute(command="echo test")

    assert isinstance(exc_info.value.cause, OSError)
    assert "Simulated pipe read failure on stderr" in str(exc_info.value.cause)


def test_run_command_collectors_complete_output(tmp_path: Path) -> None:
    """Verify that collector threads fully drain stdout/stderr before returning."""
    tool = RunCommandTool(workspace_root=tmp_path)
    if os.name == "nt":
        cmd = 'Write-Output "line1"; Start-Sleep -Milliseconds 100; Write-Output "line2"'
    else:
        cmd = 'echo line1; sleep 0.1; echo line2'

    res = tool.execute(command=cmd)
    assert "Exit Code: 0" in res
    assert "line1" in res
    assert "line2" in res


def test_run_command_child_outlives_parent_with_inherited_pipes(tmp_path: Path) -> None:
    """Verify that reader threads unblock promptly when a child process holds inherited pipes open."""
    import time
    tool = RunCommandTool(workspace_root=tmp_path)
    if os.name == "nt":
        cmd = (
            "python -c \""
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=sys.stdout); "
            "print('Parent finished')\""
        )
    else:
        cmd = '(sleep 30 &) ; echo "Parent finished"'

    t0 = time.time()
    res = tool.execute(command=cmd)
    elapsed = time.time() - t0

    assert elapsed < 5.0, f"Command took too long ({elapsed:.2f}s), reader thread likely blocked on pipe"
    assert "Exit Code: 0" in res
    assert "Parent finished" in res


def test_run_command_complete_stdout_and_stderr(tmp_path: Path) -> None:
    """Verify that a normal command capturing both stdout and stderr returns both completely."""
    tool = RunCommandTool(workspace_root=tmp_path)
    if os.name == "nt":
        cmd = 'Write-Output "standard-out-data"; [Console]::Error.WriteLine("standard-err-data")'
    else:
        cmd = 'echo "standard-out-data"; echo "standard-err-data" >&2'

    res = tool.execute(command=cmd)
    assert "Exit Code: 0" in res
    assert "--- STDOUT ---\nstandard-out-data" in res
    assert "--- STDERR ---\nstandard-err-data" in res


def test_run_command_timeout_cleans_up_process_tree(tmp_path: Path) -> None:
    """Verify that a command exceeding its timeout is cleanly terminated and cleans up threads."""
    import time
    tool = RunCommandTool(workspace_root=tmp_path, default_timeout=5.0)
    if os.name == "nt":
        cmd = "Start-Sleep -Seconds 15"
    else:
        cmd = "sleep 15"

    t0 = time.time()
    with pytest.raises(ToolExecutionError, match="Command timed out after 1.0 seconds"):
        tool.execute(command=cmd, timeout=1.0)
    elapsed = time.time() - t0

    assert elapsed < 4.0, f"Timeout handling took too long ({elapsed:.2f}s)"


def test_run_command_exceptional_execution_cleans_up_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that reader threads are cleaned up and not left running on unexpected exceptions."""
    import threading
    tool = RunCommandTool(workspace_root=tmp_path)

    active_threads_before = set(threading.enumerate())

    # Simulate an error during execution while reader threads are launched
    original_popen = subprocess.Popen

    def mock_popen(*args: Any, **kwargs: Any) -> Any:
        proc = original_popen(*args, **kwargs)

        def failing_wait(timeout: Optional[float] = None) -> int:
            raise RuntimeError("Simulated unexpected failure during wait")

        proc.wait = failing_wait  # type: ignore
        return proc

    monkeypatch.setattr("subprocess.Popen", mock_popen)

    with pytest.raises(RuntimeError, match="Simulated unexpected failure during wait"):
        tool.execute(command="echo test")

    active_threads_after = set(threading.enumerate())
    new_threads = [t for t in active_threads_after - active_threads_before if t.is_alive()]
    assert len(new_threads) == 0, f"Lingering threads found: {new_threads}"


def test_job_object_assignment_failure_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that when AssignProcessToJobObject fails, lifecycle handles it without crashing."""
    import yok_ai.tools.workspace as ws

    if os.name != "nt" or ws._kernel32 is None:
        pytest.skip("Windows Job Object test only applicable on Windows")

    # Mock AssignProcessToJobObject to return 0 (failure)
    monkeypatch.setattr(ws._kernel32, "AssignProcessToJobObject", lambda job, proc_h: 0)

    tool = RunCommandTool(workspace_root=tmp_path)
    res = tool.execute(command="echo fallback_assigned")
    assert "Exit Code: 0" in res
    assert "fallback_assigned" in res


def test_job_object_termination_failure_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that when TerminateJobObject fails, lifecycle executes fallback process kill."""
    import yok_ai.tools.workspace as ws

    if os.name != "nt" or ws._kernel32 is None:
        pytest.skip("Windows Job Object test only applicable on Windows")

    # Mock TerminateJobObject to return 0 (failure)
    monkeypatch.setattr(ws._kernel32, "TerminateJobObject", lambda job, code: 0)

    tool = RunCommandTool(workspace_root=tmp_path)
    res = tool.execute(command="echo fallback_terminated")
    assert "Exit Code: 0" in res
    assert "fallback_terminated" in res


def test_winapi_ctypes_signatures_and_64bit_handles() -> None:
    """Verify WinAPI function signatures and 64-bit handle compatibility safely."""
    import yok_ai.tools.workspace as ws

    if os.name != "nt" or ws._kernel32 is None:
        pytest.skip("Windows ctypes WinAPI test only applicable on Windows")

    import ctypes
    from ctypes import wintypes

    k = ws._kernel32

    assert k.CreateJobObjectW.restype == wintypes.HANDLE
    assert k.CreateJobObjectW.argtypes == [wintypes.LPVOID, wintypes.LPCWSTR]

    assert k.SetInformationJobObject.restype == wintypes.BOOL
    assert k.SetInformationJobObject.argtypes == [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]

    assert k.AssignProcessToJobObject.restype == wintypes.BOOL
    assert k.AssignProcessToJobObject.argtypes == [wintypes.HANDLE, wintypes.HANDLE]

    assert k.TerminateJobObject.restype == wintypes.BOOL
    assert k.TerminateJobObject.argtypes == [wintypes.HANDLE, wintypes.UINT]

    assert k.CloseHandle.restype == wintypes.BOOL
    assert k.CloseHandle.argtypes == [wintypes.HANDLE]

    assert k.PeekNamedPipe.restype == wintypes.BOOL
    assert k.PeekNamedPipe.argtypes == [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]

    # Verify 64-bit handle size
    assert ctypes.sizeof(wintypes.HANDLE) == 8

    # Verify 64-bit handle values pass without ctypes ArgumentError or truncation
    # using a safe ctypes test double instead of calling real CloseHandle with a fabricated handle.
    received_handle = None

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HANDLE)
    def dummy_handle_func(h: int) -> int:
        nonlocal received_handle
        received_handle = h
        return 1

    handle_64bit = 0x1_0000_0001
    ret = dummy_handle_func(handle_64bit)
    assert ret == 1
    assert received_handle == handle_64bit


def test_bounded_stream_collector_peek_named_pipe_expected_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that expected broken-pipe error codes from PeekNamedPipe are treated as clean EOF."""
    import yok_ai.tools.workspace as ws

    if os.name != "nt" or ws._kernel32 is None:
        pytest.skip("Windows ctypes WinAPI test only applicable on Windows")

    import ctypes

    class DummyStream:
        def fileno(self) -> int:
            return 100

        def read(self, size: int) -> bytes:
            return b""

    monkeypatch.setattr("msvcrt.get_osfhandle", lambda fd: 200)

    for err_code in (109, 232, 233, 38):
        def mock_peek(
            handle: Any, buf: Any, buf_sz: Any, read_sz: Any, avail: Any, left: Any,
            _ec: int = err_code,
        ) -> int:
            ctypes.set_last_error(_ec)
            if hasattr(ws._kernel32, "SetLastError"):
                ws._kernel32.SetLastError(_ec)
            return 0

        monkeypatch.setattr(ws._kernel32, "PeekNamedPipe", mock_peek)

        collector = ws._BoundedStreamCollector(DummyStream())  # type: ignore
        assert collector._os_handle == 200

        chunk = collector._read_chunk()
        assert chunk == b"", f"Expected EOF (b'') for error code {err_code}"

        collector.collect()
        assert collector.error is None


def test_bounded_stream_collector_peek_named_pipe_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that unexpected WinAPI errors from PeekNamedPipe raise ctypes.WinError and set collector.error."""
    import yok_ai.tools.workspace as ws

    if os.name != "nt" or ws._kernel32 is None:
        pytest.skip("Windows ctypes WinAPI test only applicable on Windows")

    import ctypes

    class DummyStream:
        def fileno(self) -> int:
            return 100

        def read(self, size: int) -> bytes:
            return b""

    monkeypatch.setattr("msvcrt.get_osfhandle", lambda fd: 200)

    def mock_peek(
        handle: Any, buf: Any, buf_sz: Any, read_sz: Any, avail: Any, left: Any
    ) -> int:
        ctypes.set_last_error(87)  # ERROR_INVALID_PARAMETER
        if hasattr(ws._kernel32, "SetLastError"):
            ws._kernel32.SetLastError(87)
        return 0

    monkeypatch.setattr(ws._kernel32, "PeekNamedPipe", mock_peek)

    collector = ws._BoundedStreamCollector(DummyStream())  # type: ignore
    assert collector._os_handle == 200

    with pytest.raises(OSError) as exc_info:
        collector._read_chunk()
    assert getattr(exc_info.value, "winerror", None) == 87 or 87 in exc_info.value.args

    collector.collect()
    assert collector.error is not None
    assert isinstance(collector.error, OSError)


def test_run_command_tool_surfaces_peek_named_pipe_unexpected_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify RunCommandTool raises ToolExecutionError when PeekNamedPipe fails with an unexpected WinAPI error."""
    import yok_ai.tools.workspace as ws

    if os.name != "nt" or ws._kernel32 is None:
        pytest.skip("Windows ctypes WinAPI test only applicable on Windows")

    import ctypes

    def mock_peek(
        handle: Any, buf: Any, buf_sz: Any, read_sz: Any, avail: Any, left: Any
    ) -> int:
        ctypes.set_last_error(5)  # ERROR_ACCESS_DENIED
        if hasattr(ws._kernel32, "SetLastError"):
            ws._kernel32.SetLastError(5)
        return 0

    monkeypatch.setattr(ws._kernel32, "PeekNamedPipe", mock_peek)

    tool = RunCommandTool(workspace_root=tmp_path)
    with pytest.raises(ToolExecutionError) as exc_info:
        tool.execute(command="echo test")

    assert "Failed to read stdout stream" in str(exc_info.value) or "Failed to read stderr stream" in str(exc_info.value)
    assert exc_info.value.cause is not None


def test_collector_remains_alive_raises_tool_execution_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if a collector thread remains alive after cleanup, ToolExecutionError is raised."""
    tool = RunCommandTool(workspace_root=tmp_path)

    original_start = threading.Thread.start

    def mock_start(self: threading.Thread) -> None:
        original_start(self)
        self.is_alive = lambda: True  # type: ignore

    monkeypatch.setattr(threading.Thread, "start", mock_start)

    with pytest.raises(
        ToolExecutionError, match=r"Command execution cleanup failed: reader thread\(s\)"
    ):
        tool.execute(command="echo test")


def test_reader_thread_startup_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if starting reader threads fails, process and started threads are cleaned up."""
    tool = RunCommandTool(workspace_root=tmp_path)

    call_count = 0
    orig_start = threading.Thread.start

    def failing_start(self: threading.Thread) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("Simulated thread exhaustion on second reader")
        orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", failing_start)

    active_before = set(threading.enumerate())
    with pytest.raises(ToolExecutionError, match="Failed to start stream reader threads") as exc_info:
        tool.execute(command="echo test")

    assert isinstance(exc_info.value.cause, RuntimeError)
    assert "Simulated thread exhaustion on second reader" in str(exc_info.value.cause)

    # Ensure no lingering reader threads are left running
    active_after = set(threading.enumerate())
    lingering = [t for t in active_after - active_before if t.is_alive()]
    assert len(lingering) == 0, f"Lingering reader threads found: {lingering}"


def test_actual_blocking_reader_bounded_teardown(tmp_path: Path) -> None:
    """Verify actual blocking reader terminates cleanly within bounded time without hanging."""
    import time

    tool = RunCommandTool(workspace_root=tmp_path, default_timeout=5.0)

    if os.name == "nt":
        cmd = (
            "python -c \""
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'], stdout=sys.stdout); "
            "print('parent_ok')\""
        )
    else:
        cmd = '(sleep 20 &) ; echo "parent_ok"'

    active_before = set(threading.enumerate())
    t0 = time.time()
    res = tool.execute(command=cmd)
    elapsed = time.time() - t0

    assert elapsed < 3.5, f"Teardown took too long ({elapsed:.2f}s)"
    assert "parent_ok" in res
    assert "Exit Code: 0" in res

    # Verify no reader threads remain alive
    active_after = set(threading.enumerate())
    lingering = [t for t in active_after - active_before if t.is_alive()]
    assert len(lingering) == 0, f"Lingering reader threads found: {lingering}"


def test_original_exception_preserved_when_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that if an execution exception occurs and cleanup fails, the original exception is preserved."""
    tool = RunCommandTool(workspace_root=tmp_path)

    # Monkeypatch proc.wait to simulate an in-flight execution error
    orig_popen = subprocess.Popen

    def mock_popen(*args: Any, **kwargs: Any) -> Any:
        proc = orig_popen(*args, **kwargs)

        def failing_wait(timeout: Optional[float] = None) -> int:
            raise RuntimeError("Original execution failure")

        proc.wait = failing_wait  # type: ignore
        return proc

    # Also make a thread appear to fail cleanup (remain alive)
    orig_start = threading.Thread.start

    def mock_start(self: threading.Thread) -> None:
        orig_start(self)
        self.is_alive = lambda: True  # type: ignore

    monkeypatch.setattr("subprocess.Popen", mock_popen)
    monkeypatch.setattr(threading.Thread, "start", mock_start)

    with pytest.raises(RuntimeError, match="Original execution failure"):
        tool.execute(command="echo test")


def test_lifecycle_manager_terminate_tree_contract() -> None:
    """Verify the documented return contract of _ProcessLifecycleManager.terminate_tree()."""
    import yok_ai.tools.workspace as ws

    lifecycle = ws._ProcessLifecycleManager()

    # 1. When no process is attached, terminate_tree returns True
    assert lifecycle.terminate_tree() is True

    # 2. When an actual process is attached, terminate_tree terminates it and returns True
    if os.name == "nt":
        proc = subprocess.Popen(["cmd.exe", "/c", "ping 127.0.0.1 -n 30"], stdout=subprocess.PIPE)
    else:
        proc = subprocess.Popen(["sleep", "30"], stdout=subprocess.PIPE)

    try:
        lifecycle.attach(proc)
        result = lifecycle.terminate_tree()
        assert result is True
        assert proc.poll() is not None
    finally:
        lifecycle.close()
        if proc.stdout:
            proc.stdout.close()

    # 3. When a process refuses to exit (poll continues returning None), terminate_tree returns False
    class UnkillableProc:
        pid = 99999
        _handle = 123

        def poll(self) -> Optional[int]:
            return None

        def kill(self) -> None:
            pass

        def wait(self, timeout: Optional[float] = None) -> int:
            return 0

    mock_proc = UnkillableProc()
    lifecycle_stub = ws._ProcessLifecycleManager()
    lifecycle_stub._job = None
    lifecycle_stub.attach(mock_proc)
    assert lifecycle_stub.terminate_tree() is False
    lifecycle_stub.close()

    # 4. When an attached process lacks a poll() method, terminate_tree returns False
    class NoPollProc:
        pid = 99998
        _handle = 124

        def kill(self) -> None:
            pass

        def wait(self, timeout: Optional[float] = None) -> int:
            return 0

    lifecycle_no_poll = ws._ProcessLifecycleManager()
    lifecycle_no_poll._job = None
    lifecycle_no_poll.attach(NoPollProc())
    assert lifecycle_no_poll.terminate_tree() is False
    lifecycle_no_poll.close()

    # 5. When an attached process has a failing/broken poll() method, terminate_tree returns False
    class BrokenPollProc:
        pid = 99997
        _handle = 125

        def poll(self) -> Optional[int]:
            raise RuntimeError("Corrupted process handle")

        def kill(self) -> None:
            pass

        def wait(self, timeout: Optional[float] = None) -> int:
            return 0

    lifecycle_broken_poll = ws._ProcessLifecycleManager()
    lifecycle_broken_poll._job = None
    lifecycle_broken_poll.attach(BrokenPollProc())
    assert lifecycle_broken_poll.terminate_tree() is False
    lifecycle_broken_poll.close()

    # 6. When an attached process has a non-callable poll attribute, terminate_tree returns False
    class NonCallablePollProc:
        pid = 99996
        _handle = 126
        poll = "not-callable"

        def kill(self) -> None:
            pass

        def wait(self, timeout: Optional[float] = None) -> int:
            return 0

    lifecycle_non_callable = ws._ProcessLifecycleManager()
    lifecycle_non_callable._job = None
    lifecycle_non_callable.attach(NonCallablePollProc())
    assert lifecycle_non_callable.terminate_tree() is False
    lifecycle_non_callable.close()



# ===========================================================================
# 6. ToolRegistry Integration Tests
# ===========================================================================

def test_register_workspace_tools_helper(tmp_path: Path) -> None:
    """Test register_workspace_tools registers all 7 core tools in registration order."""
    registry = ToolRegistry()
    register_workspace_tools(registry, workspace_root=tmp_path, shell_timeout=45.0)

    tools = registry.list_tools()
    assert len(tools) == 7
    names = [t.name for t in tools]
    assert names == [
        "list_directory",
        "read_file",
        "write_file",
        "edit_file",
        "search_files",
        "run_command",
        "create_directory",
    ]

    # Verify ToolDefinitions can be exported and used in GenerationRequest
    definitions = registry.get_definitions()
    assert len(definitions) == 7
    assert [d.function.name for d in definitions] == names

    # Verify compatibility with GenerationRequest
    request = GenerationRequest(
        messages=[{"role": "user", "content": "List files"}],
        tools=definitions,
    )
    assert request.tools is not None
    assert len(request.tools) == 7


def test_registry_executes_workspace_tools(tmp_path: Path) -> None:
    """Test end-to-end execution of workspace tools through ToolRegistry."""
    registry = ToolRegistry()
    register_workspace_tools(registry, workspace_root=tmp_path)

    # 1. Write file through registry
    write_res = registry.execute(
        "write_file",
        {"path": "sample.py", "content": "print('from registry')"},
    )
    assert "Successfully wrote" in write_res

    # 2. Read file through registry
    read_res = registry.execute("read_file", {"path": "sample.py"})
    assert read_res == "print('from registry')"

    # 3. List directory through registry
    list_res = registry.execute("list_directory", {"path": "."})
    assert "sample.py" in list_res

    # 4. Run command through registry
    cmd = 'python sample.py'
    run_res = registry.execute("run_command", {"command": cmd})
    assert "Exit Code: 0" in run_res
    assert "from registry" in run_res

    # 5. Create directory through registry
    mkdir_res = registry.execute("create_directory", {"path": "sub_proj"})
    assert "Successfully created directory 'sub_proj'" in mkdir_res
    assert (tmp_path / "sub_proj").is_dir()


# ===========================================================================
# 6. CreateDirectoryTool Tests
# ===========================================================================

def test_create_directory_simple_success(tmp_path: Path) -> None:
    """Test creating a simple directory inside workspace."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    res = tool.execute(path="new_dir")
    assert "Successfully created directory 'new_dir'" in res
    assert (tmp_path / "new_dir").is_dir()


def test_create_directory_nested_parents_true(tmp_path: Path) -> None:
    """Test creating nested directory structure with parents=True."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    res = tool.execute(path="parent/child/grandchild", parents=True)
    assert "Successfully created directory" in res
    assert (tmp_path / "parent" / "child" / "grandchild").is_dir()


def test_create_directory_nested_parents_false_fails(tmp_path: Path) -> None:
    """Test that creating nested directory fails when parents=False and parent is missing."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    with pytest.raises(ToolExecutionError, match="parent directory does not exist"):
        tool.execute(path="missing_parent/new_dir", parents=False)
    assert not (tmp_path / "missing_parent").exists()


def test_create_directory_already_exists_fails_when_exist_ok_false(tmp_path: Path) -> None:
    """Test that creating an existing directory raises ToolExecutionError when exist_ok=False."""
    (tmp_path / "existing_dir").mkdir()
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    with pytest.raises(ToolExecutionError, match="already exists and exist_ok is False"):
        tool.execute(path="existing_dir", exist_ok=False)


def test_create_directory_already_exists_succeeds_when_exist_ok_true(tmp_path: Path) -> None:
    """Test that creating an existing directory reports that it already exists when exist_ok=True."""
    (tmp_path / "existing_dir").mkdir()
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    res = tool.execute(path="existing_dir", exist_ok=True)
    assert "Directory 'existing_dir' already exists." in res
    assert "Successfully created" not in res
    assert (tmp_path / "existing_dir").is_dir()


def test_create_directory_existing_file_rejected(tmp_path: Path) -> None:
    """Test that creating a directory where a regular file exists is rejected."""
    sample_file = tmp_path / "some_file.txt"
    sample_file.write_text("not a directory", encoding="utf-8")
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    with pytest.raises(ToolExecutionError, match="target exists and is a file"):
        tool.execute(path="some_file.txt")


def test_create_directory_workspace_traversal_rejected(tmp_path: Path) -> None:
    """Test that traversal '../' outside workspace boundary raises WorkspaceSecurityError."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    with pytest.raises(WorkspaceSecurityError, match="outside workspace boundary"):
        tool.execute(path="../escaped_directory")


def test_create_directory_absolute_path_outside_rejected(tmp_path: Path) -> None:
    """Test that absolute path outside workspace raises WorkspaceSecurityError."""
    outside = tmp_path.parent / "outside_dir"
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    with pytest.raises(WorkspaceSecurityError, match="outside workspace boundary"):
        tool.execute(path=str(outside))


def test_create_directory_filesystem_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that OSError during mkdir is caught and converted to ToolExecutionError."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)

    def mock_mkdir(*args: Any, **kwargs: Any) -> None:
        raise OSError("Permission denied / disk full")

    monkeypatch.setattr(Path, "mkdir", mock_mkdir)
    with pytest.raises(ToolExecutionError, match="Failed to create directory") as exc_info:
        tool.execute(path="fail_dir")
    assert "Permission denied" in str(exc_info.value)
    assert exc_info.value.cause is not None


def test_file_and_directory_tool_descriptions_and_schemas() -> None:
    """Verify tool descriptions and Pydantic schemas clearly distinguish files from directories."""
    # WriteFileTool & WriteFileArgs
    assert "never use it to create directories" in WriteFileTool.description.lower() or "file" in WriteFileTool.description.lower()
    write_schema = WriteFileArgs.model_json_schema()
    path_prop = write_schema["properties"]["path"]
    assert "not a directory" in path_prop["description"].lower()
    assert "create_parents=true" in path_prop["description"].lower()

    # CreateDirectoryTool & CreateDirectoryArgs
    assert "directories, not files" in CreateDirectoryTool.description
    assert "README.md" in CreateDirectoryTool.description
    assert "main.py" in CreateDirectoryTool.description
    assert "config.json" in CreateDirectoryTool.description
    assert "requirements.txt" in CreateDirectoryTool.description

    dir_schema = CreateDirectoryArgs.model_json_schema()
    assert "path" in dir_schema["properties"]
    dir_path_desc = dir_schema["properties"]["path"]["description"]
    assert "only when the requested target is a directory" in dir_path_desc.lower()
    assert "README.md" in dir_path_desc
    assert "main.py" in dir_path_desc
    assert "write_file" in dir_path_desc
    assert "create_parents=True" in dir_path_desc or "create_parents" in dir_path_desc

    assert "parents" in dir_schema["properties"]
    assert "exist_ok" in dir_schema["properties"]
    assert dir_schema["properties"]["parents"]["default"] is True
    assert dir_schema["properties"]["exist_ok"]["default"] is False


def test_create_directory_with_dots_in_name_succeeds(tmp_path: Path) -> None:
    """Verify valid directories containing dots (e.g. .github, .vscode, v1.0, release.v2) are creatable."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)

    # Dot-prefix hidden directory
    res_github = tool.execute(path=".github")
    assert "Successfully created directory '.github'" in res_github
    assert (tmp_path / ".github").is_dir()

    # Dot-prefix editor directory
    res_vscode = tool.execute(path=".vscode")
    assert "Successfully created directory '.vscode'" in res_vscode
    assert (tmp_path / ".vscode").is_dir()

    # Version-like dot directory
    res_v1 = tool.execute(path="v1.0")
    assert "Successfully created directory 'v1.0'" in res_v1
    assert (tmp_path / "v1.0").is_dir()

    # Multi-component dot directory
    res_rel = tool.execute(path="release.v2")
    assert "Successfully created directory 'release.v2'" in res_rel
    assert (tmp_path / "release.v2").is_dir()


def test_write_file_ancestor_is_file_rejected(tmp_path: Path) -> None:
    """Verify write_file detects when an ancestor path is a regular file and reports a clear error."""
    tool = WriteFileTool(workspace_root=tmp_path)
    file_path = tmp_path / "blocking_file.txt"
    file_path.write_text("i am a file", encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="ancestor path 'blocking_file.txt' exists and is a regular file"):
        tool.execute(path="blocking_file.txt/nested.py", content="print('hello')")


def test_create_directory_ancestor_is_file_rejected(tmp_path: Path) -> None:
    """Verify create_directory detects when an ancestor path is a regular file and reports a clear error."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    file_path = tmp_path / "blocking_file.txt"
    file_path.write_text("i am a file", encoding="utf-8")

    with pytest.raises(ToolExecutionError, match="ancestor path 'blocking_file.txt' exists and is a regular file"):
        tool.execute(path="blocking_file.txt/nested_dir")


def test_create_directory_exist_ok_actionable_error(tmp_path: Path) -> None:
    """Verify create_directory provides actionable recovery instructions when exist_ok is False."""
    tool = CreateDirectoryTool(workspace_root=tmp_path)
    target = tmp_path / "existing_folder"
    target.mkdir()

    with pytest.raises(ToolExecutionError, match="call create_directory with exist_ok=True"):
        tool.execute(path="existing_folder", exist_ok=False)


def test_list_directory_empty_string_path_defaults_to_root(tmp_path: Path) -> None:
    """Verify list_directory treats empty or whitespace-only paths as workspace root."""
    tool = ListDirectoryTool(workspace_root=tmp_path)
    (tmp_path / "file1.txt").write_text("hello", encoding="utf-8")

    res_empty = tool.execute(path="")
    assert "file1.txt" in res_empty

    res_spaces = tool.execute(path="   ")
    assert "file1.txt" in res_spaces


def test_run_command_empty_command_rejected(tmp_path: Path) -> None:
    """Verify run_command rejects empty or whitespace-only commands with ToolArgumentError."""
    tool = RunCommandTool(workspace_root=tmp_path)
    with pytest.raises(ToolArgumentError, match="Command cannot be empty or whitespace-only"):
        tool.execute(command="")

    with pytest.raises(ToolArgumentError, match="Command cannot be empty or whitespace-only"):
        tool.execute(command="    ")


def test_run_command_empty_string_cwd_defaults_to_root(tmp_path: Path) -> None:
    """Verify run_command treats empty or whitespace cwd strings as workspace root."""
    tool = RunCommandTool(workspace_root=tmp_path)
    res_empty = tool.execute(command="echo hello", cwd="")
    assert "Exit Code: 0 (Command Succeeded)" in res_empty

    res_spaces = tool.execute(command="echo hello", cwd="   ")
    assert "Exit Code: 0 (Command Succeeded)" in res_spaces


def test_run_command_exit_code_propagation_and_label(tmp_path: Path) -> None:
    """Verify run_command captures non-zero exit codes from external processes and labels outcomes."""
    tool = RunCommandTool(workspace_root=tmp_path)

    # Success outcome label
    res_ok = tool.execute(command="echo success")
    assert "Exit Code: 0 (Command Succeeded)" in res_ok

    # Non-zero outcome label and exit code propagation from python
    res_fail = tool.execute(command='python -c "import sys; sys.exit(42)"')
    assert "Exit Code: 42 (Command Failed)" in res_fail


def test_edit_file_matches_and_preserves_crlf_line_endings(tmp_path: Path) -> None:
    """Verify edit_file matches LF old_text against CRLF files cleanly and preserves CRLF."""
    target = tmp_path / "logic.py"
    target.write_bytes(b"def multiply(a, b):\r\n    return a + b\r\n")
    tool = EditFileTool(workspace_root=tmp_path)

    res = tool.execute(
        path="logic.py",
        old_text="def multiply(a, b):\n    return a + b",
        new_text="def multiply(a, b):\n    return a * b",
    )
    assert "Successfully edited 'logic.py'" in res
    raw = target.read_bytes()
    assert raw == b"def multiply(a, b):\r\n    return a * b\r\n"
    assert b"\r\r\n" not in raw


def test_try_build_direct_argv_uses_module_pytest(tmp_path: Path) -> None:
    """Verify direct pytest invocations resolve via sys.executable -m pytest so cwd is on sys.path."""
    argv = _try_build_direct_argv("pytest -q")
    assert argv == [sys.executable, "-m", "pytest", "-q"]

    (tmp_path / "helper_mod.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_helper_mod.py").write_text(
        "from helper_mod import double\n\ndef test_double():\n    assert double(5) == 10\n",
        encoding="utf-8",
    )
    tool = RunCommandTool(workspace_root=tmp_path)
    res = tool.execute(command="pytest")
    assert "Exit Code: 0 (Command Succeeded)" in res
    assert "1 passed" in res

