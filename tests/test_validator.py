"""Regression tests for Phase 3A & Phase 3A.2: Project Structure and Test Generation Reliability.

Covers:
1. Flat project import consistency (valid 'from main import ...' vs invalid 'from <pkg> import ...').
2. Package project import consistency (valid 'from <pkg>.main import ...' with __init__.py).
3. Missing package initializer when required.
4. Test files importing nonexistent modules.
5. Non-blocking fixture cleanup references (__del__() calls as advisory warnings).
6. Non-blocking status assertions (custom status assertions as advisory warnings).
7. Non-blocking unrequested behavior heuristics (ValueError on completed task as advisory).
8. Correct working directory for pytest execution (flat project runs with cwd=project_dir).
9. ValidateProjectTool execution through registry.
10. Controller rejection when finish_task is attempted on a project with validation defects.
11. Phase 3A.2 External imports: requests, numpy, fastapi, unavailable packages, stdlib.
12. Phase 3A.2 src-layout projects: package resolution, nested packages, test imports.
13. Phase 3A.2 Controller path resolution: relative paths, absolute Windows paths, containment, multi-dir.
14. Phase 3A.2 Controller exception handling: surfaced as actionable errors, verification enforced.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch
import pytest

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus, ToolExecutionRecord
from yok_ai.config import Settings
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.types import (
    FinishReason,
    FunctionCall,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    ToolCall,
)
from yok_ai.tools.finish import FinishTaskTool
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.workspace import (
    RunCommandTool,
    ValidateProjectTool,
    WriteFileTool,
    register_workspace_tools,
)
from yok_ai.validator import ValidationIssue, validate_project


# ===========================================================================
# 1. Flat Project Import Consistency Tests
# ===========================================================================

def test_flat_project_import_consistency_valid(tmp_path: Path) -> None:
    """A flat project with 'from main import TaskManager' is valid and identifies flat structure."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text(
        "class TaskManager:\n    def __init__(self):\n        self.tasks = []\n",
        encoding="utf-8",
    )
    (proj_dir / "test_task_manager.py").write_text(
        "from main import TaskManager\n\ndef test_init():\n    tm = TaskManager()\n    assert len(tm.tasks) == 0\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is True
    assert report.structure_type == "flat"
    assert len(report.errors) == 0
    assert report.recommended_pytest_cwd == proj_dir
    assert "PASSED" in report.to_summary()


def test_flat_project_import_consistency_invalid_package_import(tmp_path: Path) -> None:
    """A flat project importing from container directory name is rejected with actionable error."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text(
        "class TaskManager:\n    pass\n",
        encoding="utf-8",
    )
    (proj_dir / "test_task_manager.py").write_text(
        "from task_manager import TaskManager\n\ndef test_init():\n    tm = TaskManager()\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is False
    assert report.structure_type == "flat"
    assert len(report.errors) == 1
    err = report.errors[0]
    assert err.category == "import"
    assert "Import mismatch" in err.message
    assert "from main import" in err.message
    assert "FAILED" in report.to_summary()


# ===========================================================================
# 2. Package Project Import Consistency Tests
# ===========================================================================

def test_package_project_import_consistency_valid(tmp_path: Path) -> None:
    """A packaged project with __init__.py and 'from task_manager.main import TaskManager' is valid."""
    proj_dir = tmp_path / "my_project"
    pkg_dir = proj_dir / "task_manager"
    tests_dir = proj_dir / "tests"
    pkg_dir.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "main.py").write_text(
        "class TaskManager:\n    pass\n",
        encoding="utf-8",
    )
    (tests_dir / "test_main.py").write_text(
        "from task_manager.main import TaskManager\n\ndef test_pkg():\n    tm = TaskManager()\n",
        encoding="utf-8",
    )

    report = validate_project(proj_dir)
    assert report.is_valid is True
    assert report.structure_type == "packaged"
    assert len(report.errors) == 0


# ===========================================================================
# 3. Missing Package Initializer Tests
# ===========================================================================

def test_missing_package_initializer_when_required(tmp_path: Path) -> None:
    """A package directory imported by tests without __init__.py is rejected."""
    proj_dir = tmp_path / "my_project"
    pkg_dir = proj_dir / "task_manager"
    tests_dir = proj_dir / "tests"
    pkg_dir.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    (pkg_dir / "main.py").write_text("class TaskManager:\n    pass\n", encoding="utf-8")
    (tests_dir / "test_main.py").write_text(
        "from task_manager.main import TaskManager\n\ndef test_init():\n    tm = TaskManager()\n",
        encoding="utf-8",
    )

    report = validate_project(proj_dir)
    assert report.is_valid is False
    assert len(report.errors) >= 1
    struct_errors = [e for e in report.errors if e.category == "structure"]
    assert len(struct_errors) == 1
    assert "Missing package initializer" in struct_errors[0].message
    assert "__init__.py" in struct_errors[0].message


# ===========================================================================
# 4. Test Files Importing Nonexistent Modules
# ===========================================================================

def test_test_files_importing_nonexistent_modules(tmp_path: Path) -> None:
    """A test importing a module that does not exist on disk and is not installed is rejected."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class TaskManager:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_task_manager.py").write_text(
        "from nonexistent_module_xyz_123 import SomeClass\n\ndef test_foo():\n    pass\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is False
    import_errors = [e for e in report.errors if e.category == "import"]
    assert len(import_errors) == 1
    assert "Nonexistent module import" in import_errors[0].message
    assert "nonexistent_module_xyz_123" in import_errors[0].message


# ===========================================================================
# 5. Non-Blocking Fixture Cleanup References (__del__ calls)
# ===========================================================================

def test_incorrect_fixture_cleanup_references(tmp_path: Path) -> None:
    """Calling __del__() in tests or fixtures produces a non-blocking advisory warning."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class TaskManager:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_task_manager.py").write_text(
        "import pytest\nfrom main import TaskManager\n\n@pytest.fixture\ndef manager():\n    m = TaskManager()\n    yield m\n    m.__del__()\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is True  # Non-blocking!
    assert len(report.errors) == 0
    assert len(report.warnings) == 1
    advisory = report.warnings[0]
    assert advisory.category == "advisory"
    assert advisory.is_error is False
    assert "Explicit call to '__del__()'" in advisory.message


# ===========================================================================
# 6. Non-Blocking Status Assertions
# ===========================================================================

def test_contradictory_task_status_assertions(tmp_path: Path) -> None:
    """Asserting that a task is neither pending nor completed produces a non-blocking advisory."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text(
        "class TaskManager:\n    def add_task(self, title):\n        return {'title': title, 'pending': True, 'completed': False}\n",
        encoding="utf-8",
    )
    (proj_dir / "test_task_manager.py").write_text(
        "from main import TaskManager\n\ndef test_status():\n    tm = TaskManager()\n    task = tm.add_task('Buy milk')\n    assert not task['pending'] and not task['completed']\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is True  # Non-blocking!
    assert len(report.errors) == 0
    assert len(report.warnings) == 1
    advisory = report.warnings[0]
    assert advisory.category == "advisory"
    assert advisory.is_error is False
    assert "Status assertion at line" in advisory.message


# ===========================================================================
# 7. Non-Blocking Unrequested Behavior Heuristics
# ===========================================================================

def test_tests_introducing_unspecified_behavior(tmp_path: Path) -> None:
    """Expecting ValueError on completing an already completed task produces a non-blocking advisory."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text(
        "class TaskManager:\n    def add_task(self, title):\n        return 0\n    def complete_task(self, task_id):\n        return True\n",
        encoding="utf-8",
    )
    (proj_dir / "test_task_manager.py").write_text(
        "import pytest\nfrom main import TaskManager\n\ndef test_complete_already_completed():\n    tm = TaskManager()\n    tid = tm.add_task('Task')\n    tm.complete_task(tid)\n    with pytest.raises(ValueError):\n        tm.complete_task(tid)\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is True  # Non-blocking!
    assert len(report.errors) == 0
    assert len(report.warnings) == 1
    advisory = report.warnings[0]
    assert advisory.category == "advisory"
    assert advisory.is_error is False
    assert "ValueError" in advisory.message


# ===========================================================================
# 8. Correct Working Directory for Pytest Execution
# ===========================================================================

def test_correct_working_directory_for_pytest_execution(tmp_path: Path) -> None:
    """Verifies that running pytest with cwd=project_dir succeeds for flat project layouts."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text(
        "class TaskManager:\n    def __init__(self):\n        self.tasks = []\n    def add_task(self, title):\n        if not title or not title.strip():\n            raise ValueError('Empty title')\n        tid = len(self.tasks)\n        self.tasks.append({'id': tid, 'title': title, 'completed': False})\n        return tid\n",
        encoding="utf-8",
    )
    (proj_dir / "test_task_manager.py").write_text(
        "import pytest\nfrom main import TaskManager\n\ndef test_add_task():\n    tm = TaskManager()\n    tid = tm.add_task('Test')\n    assert tid == 0\n    assert tm.tasks[0]['completed'] is False\n\ndef test_empty_title():\n    tm = TaskManager()\n    with pytest.raises(ValueError):\n        tm.add_task('  ')\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "task_manager")
    assert report.is_valid is True
    assert report.recommended_pytest_cwd == proj_dir

    runner = RunCommandTool(workspace_root=tmp_path)

    res_correct = runner.execute("pytest", cwd="task_manager")
    assert "Exit Code: 0" in res_correct
    assert "2 passed" in res_correct

    res_parent = runner.execute("python -m unittest task_manager/test_task_manager.py")
    assert "Exit Code: 1" in res_parent or "ModuleNotFoundError" in res_parent


# ===========================================================================
# 9. ValidateProjectTool via ToolRegistry
# ===========================================================================

def test_validate_project_tool_via_registry(tmp_path: Path) -> None:
    """ValidateProjectTool executes through ToolRegistry and produces diagnostic summary."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class TaskManager:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_main.py").write_text("from main import TaskManager\n", encoding="utf-8")

    registry = ToolRegistry()
    register_workspace_tools(registry, workspace_root=tmp_path, include_validator=True)

    tool_names = [t.name for t in registry.list_tools()]
    assert "validate_project" in tool_names

    output = registry.execute("validate_project", {"path": "task_manager"})
    assert "Project Validation: PASSED" in output
    assert "Structure: flat" in output


# ===========================================================================
# 10. Controller Pre-Execution Validation & Recovery
# ===========================================================================

class ScriptedMockProvider(LLMProvider):
    """Scripted mock provider returning pre-configured generation responses sequentially."""

    def __init__(self, settings: Settings, responses: List[GenerationResponse]) -> None:
        super().__init__(settings)
        self.responses = list(responses)
        self.call_count = 0

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="mock",
            model_name="mock",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self.call_count < len(self.responses):
            resp = self.responses[self.call_count]
            self.call_count += 1
            return resp
        return GenerationResponse(content="Done.", finish_reason=FinishReason.STOP)

    def initialize(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_controller_pre_execution_validation_rejection_and_recovery(tmp_path: Path) -> None:
    """Agent rejects finish_task when written test has invalid import, then accepts after fix."""
    settings = Settings(
        app_name="YOK AI Test",
        model_name="test-model",
        workspace_root=tmp_path,
        max_agent_steps=10,
        require_verification=True,
    )
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path, include_validator=True)
    reg.register(FinishTaskTool())

    tc_write_main = ToolCall(
        id="c_main",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "task_manager/main.py", "content": "class TaskManager:\n    pass\n"},
        ),
    )
    tc_write_bad_test = ToolCall(
        id="c_bad_test",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "task_manager/test_main.py", "content": "from task_manager import TaskManager\n"},
        ),
    )
    tc_run_test_1 = ToolCall(
        id="c_run_1",
        function=FunctionCall(name="run_command", arguments={"command": "pytest", "cwd": "task_manager"}),
    )
    tc_finish_bad = ToolCall(
        id="c_fin_bad",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created project", "verification_evidence": "Exit Code: 0"},
        ),
    )
    tc_write_good_test = ToolCall(
        id="c_good_test",
        function=FunctionCall(
            name="write_file",
            arguments={
                "path": "task_manager/test_main.py",
                "content": "from main import TaskManager\n\ndef test_tm():\n    tm = TaskManager()\n",
                "overwrite": True,
            },
        ),
    )
    tc_run_test_2 = ToolCall(
        id="c_run_2",
        function=FunctionCall(name="run_command", arguments={"command": "pytest", "cwd": "task_manager"}),
    )
    tc_finish_good = ToolCall(
        id="c_fin_good",
        function=FunctionCall(
            name="finish_task",
            arguments={"summary": "Created task_manager and verified tests", "verification_evidence": "Exit Code: 0, 1 passed"},
        ),
    )

    provider = ScriptedMockProvider(
        settings,
        responses=[
            GenerationResponse(content="Writing main.py", tool_calls=[tc_write_main]),
            GenerationResponse(content="Writing test_main.py", tool_calls=[tc_write_bad_test]),
            GenerationResponse(content="Running tests", tool_calls=[tc_run_test_1]),
            GenerationResponse(content="Finishing task", tool_calls=[tc_finish_bad]),
            GenerationResponse(content="Received validation rejection, fixing import", tool_calls=[tc_write_good_test]),
            GenerationResponse(content="Rerunning tests", tool_calls=[tc_run_test_2]),
            GenerationResponse(content="Finishing after fix", tool_calls=[tc_finish_good]),
        ],
    )
    context = ConversationContext()
    agent = Agent(
        provider=provider,
        context=context,
        registry=reg,
        settings=settings,
        approval_callback=lambda req: True,
        require_verification=True,
    )

    result = agent.run("Create task_manager")

    assert result.status == AgentStatus.COMPLETED
    assert result.completion_accepted is True
    assert result.verified is True

    finish_records = [r for r in result.tool_executions if r.tool_name == "finish_task"]
    assert len(finish_records) == 2
    assert finish_records[0].is_error is True
    assert "Pre-execution project validation failed" in finish_records[0].output
    assert "Import mismatch" in finish_records[0].output
    assert finish_records[1].is_error is False


# ===========================================================================
# 11. Fix A: External Imports (requests, numpy, fastapi, stdlib, indeterminate)
# ===========================================================================

def test_external_imports_installed_packages(tmp_path: Path) -> None:
    """Installed third-party packages (requests, httpx, etc.) are recognized and not falsely rejected."""
    proj_dir = tmp_path / "web_app"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class Client:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_web.py").write_text(
        "import httpx\nfrom main import Client\ndef test_ok():\n    pass\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "web_app")
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_external_imports_requests_when_installed(tmp_path: Path) -> None:
    """When requests is installed in the environment, it is recognized without false error."""
    if not importlib.util.find_spec("requests"):
        pytest.skip("requests is not installed in the current environment")

    proj_dir = tmp_path / "api_client"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class Api:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_api.py").write_text(
        "import requests\nfrom main import Api\ndef test_api():\n    pass\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "api_client")
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_external_imports_numpy_when_installed(tmp_path: Path) -> None:
    """When numpy is installed in the environment, it is recognized without false error."""
    if not importlib.util.find_spec("numpy"):
        pytest.skip("numpy is not installed in the current environment")

    proj_dir = tmp_path / "math_proj"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class Matrix:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_matrix.py").write_text(
        "import numpy as np\nfrom main import Matrix\ndef test_matrix():\n    pass\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "math_proj")
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_external_imports_fastapi_when_installed(tmp_path: Path) -> None:
    """When fastapi is installed in the environment, it is recognized without false error."""
    if not importlib.util.find_spec("fastapi"):
        pytest.skip("fastapi is not installed in the current environment")

    proj_dir = tmp_path / "fastapi_proj"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class App:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_app.py").write_text(
        "from fastapi import FastAPI\nfrom main import App\ndef test_app():\n    pass\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "fastapi_proj")
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_external_imports_unavailable_reported_accurately(tmp_path: Path) -> None:
    """An uninstalled/unavailable package is reported as nonexistent module error."""
    proj_dir = tmp_path / "missing_proj"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class App:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_app.py").write_text(
        "import uninstalled_super_lib_404\nfrom main import App\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "missing_proj")
    assert report.is_valid is False
    assert len(report.errors) == 1
    assert "uninstalled_super_lib_404" in report.errors[0].message
    assert "not installed in the Python environment" in report.errors[0].message


def test_external_imports_resolution_exception_treated_as_indeterminate(tmp_path: Path) -> None:
    """When find_spec raises an exception, import is treated as indeterminate, not nonexistent."""
    proj_dir = tmp_path / "indeterminate_proj"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class App:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_app.py").write_text(
        "import weird_module\nfrom main import App\n",
        encoding="utf-8",
    )

    with patch("importlib.util.find_spec", side_effect=ImportError("Corrupted module spec")):
        report = validate_project(tmp_path, "indeterminate_proj")
        # Indeterminate resolution must not report an error
        assert report.is_valid is True
        assert len(report.errors) == 0


def test_stdlib_imports_remain_valid(tmp_path: Path) -> None:
    """Standard library imports (math, json, os, sys, etc.) are always valid."""
    proj_dir = tmp_path / "stdlib_proj"
    proj_dir.mkdir()

    (proj_dir / "main.py").write_text("class App:\n    pass\n", encoding="utf-8")
    (proj_dir / "test_app.py").write_text(
        "import json\nimport math\nfrom pathlib import Path\nfrom main import App\n",
        encoding="utf-8",
    )

    report = validate_project(tmp_path, "stdlib_proj")
    assert report.is_valid is True
    assert len(report.errors) == 0


# ===========================================================================
# 12. Fix D: src-Layout Projects & Nested Packages
# ===========================================================================

def test_src_layout_package_valid(tmp_path: Path) -> None:
    """Projects using src/<pkg_name>/ layout with tests/test_*.py resolve cleanly."""
    proj_dir = tmp_path / "my_project"
    src_pkg = proj_dir / "src" / "my_pkg"
    tests_dir = proj_dir / "tests"
    src_pkg.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    (src_pkg / "core.py").write_text("class CoreEngine:\n    pass\n", encoding="utf-8")
    (tests_dir / "test_core.py").write_text(
        "from my_pkg.core import CoreEngine\ndef test_core():\n    assert CoreEngine()\n",
        encoding="utf-8",
    )

    report = validate_project(proj_dir)
    assert report.is_valid is True
    assert report.structure_type == "packaged"
    assert len(report.errors) == 0


def test_src_layout_nested_packages_valid(tmp_path: Path) -> None:
    """Nested subpackages under src/ resolve submodules and __init__.py correctly."""
    proj_dir = tmp_path / "nested_project"
    sub_pkg = proj_dir / "src" / "parent_pkg" / "sub_pkg"
    tests_dir = proj_dir / "tests"
    sub_pkg.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    (proj_dir / "src" / "parent_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (sub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub_pkg / "engine.py").write_text("class Engine:\n    pass\n", encoding="utf-8")
    (tests_dir / "test_engine.py").write_text(
        "from parent_pkg.sub_pkg.engine import Engine\ndef test_engine():\n    pass\n",
        encoding="utf-8",
    )

    report = validate_project(proj_dir)
    assert report.is_valid is True
    assert len(report.errors) == 0


def test_src_layout_missing_subpackage_init_flagged(tmp_path: Path) -> None:
    """Missing __init__.py in a nested subpackage is flagged as structure error."""
    proj_dir = tmp_path / "nested_project"
    sub_pkg = proj_dir / "src" / "parent_pkg" / "sub_pkg"
    tests_dir = proj_dir / "tests"
    sub_pkg.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    (proj_dir / "src" / "parent_pkg" / "__init__.py").write_text("", encoding="utf-8")
    # Intentionally omitted: (sub_pkg / "__init__.py")
    (sub_pkg / "engine.py").write_text("class Engine:\n    pass\n", encoding="utf-8")
    (tests_dir / "test_engine.py").write_text(
        "from parent_pkg.sub_pkg.engine import Engine\n",
        encoding="utf-8",
    )

    report = validate_project(proj_dir)
    assert report.is_valid is False
    assert any(e.category == "structure" and "__init__.py" in e.message for e in report.errors)


# ===========================================================================
# 13. Fix C: Controller Path Resolution & Multi-Directory Validation
# ===========================================================================

def test_controller_relative_and_absolute_windows_paths(tmp_path: Path) -> None:
    """Controller handles relative and absolute Windows paths within workspace correctly."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()
    main_file = proj_dir / "main.py"
    main_file.write_text("class TaskManager:\n    pass\n", encoding="utf-8")
    test_file = proj_dir / "test_main.py"
    test_file.write_text("from main import TaskManager\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    agent = Agent(
        provider=ScriptedMockProvider(settings, []),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        require_verification=False,
    )

    # Record with absolute Windows path
    rec = ToolExecutionRecord(
        step=1,
        tool_name="write_file",
        tool_call_id="c1",
        arguments={"path": str(main_file.resolve())},
        output="Created file.",
        executed=True,
    )
    ok, msg = agent._verify_completion({"summary": "done"}, [rec])
    assert ok is True
    assert "Completion criteria satisfied" in msg


def test_controller_paths_outside_workspace_safely_ignored(tmp_path: Path) -> None:
    """Controller ignores file paths outside the workspace without crashing."""
    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    agent = Agent(
        provider=ScriptedMockProvider(settings, []),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        require_verification=False,
    )

    outside_path = Path("C:/arbitrary_outside_path/main.py")
    rec = ToolExecutionRecord(
        step=1,
        tool_name="write_file",
        tool_call_id="c1",
        arguments={"path": str(outside_path)},
        output="Created file.",
        executed=True,
    )
    ok, msg = agent._verify_completion({"summary": "done"}, [rec])
    assert ok is True


def test_controller_multiple_modified_project_directories(tmp_path: Path) -> None:
    """Controller validates all modified project directories and flags errors from any of them."""
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    # proj_a is valid
    (proj_a / "main.py").write_text("class A:\n    pass\n", encoding="utf-8")
    (proj_a / "test_a.py").write_text("from main import A\n", encoding="utf-8")

    # proj_b has an invalid import mismatch
    (proj_b / "main.py").write_text("class B:\n    pass\n", encoding="utf-8")
    (proj_b / "test_b.py").write_text("from proj_b import B\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    agent = Agent(
        provider=ScriptedMockProvider(settings, []),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        require_verification=False,
    )

    rec_a = ToolExecutionRecord(
        step=1,
        tool_name="write_file",
        tool_call_id="c1",
        arguments={"path": "proj_a/main.py"},
        output="Created",
        executed=True,
    )
    rec_b = ToolExecutionRecord(
        step=2,
        tool_name="write_file",
        tool_call_id="c2",
        arguments={"path": "proj_b/test_b.py"},
        output="Created",
        executed=True,
    )

    ok, msg = agent._verify_completion({"summary": "done"}, [rec_a, rec_b])
    assert ok is False
    assert "Pre-execution project validation failed" in msg
    assert "Import mismatch" in msg


# ===========================================================================
# 14. Fix E: Validator Exception Handling in Controller
# ===========================================================================

def test_controller_validator_exception_surfaced_actionably(tmp_path: Path) -> None:
    """When validate_project raises an unexpected exception, completion is rejected with diagnostic."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()
    (proj_dir / "main.py").write_text("class A:\n    pass\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, require_verification=False)
    reg = ToolRegistry()
    agent = Agent(
        provider=ScriptedMockProvider(settings, []),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        require_verification=False,
    )

    rec = ToolExecutionRecord(
        step=1,
        tool_name="write_file",
        tool_call_id="c1",
        arguments={"path": "task_manager/main.py"},
        output="Created",
        executed=True,
    )

    with patch("yok_ai.validator.validate_project", side_effect=RuntimeError("AST parser lock failure")):
        ok, msg = agent._verify_completion({"summary": "done"}, [rec])
        assert ok is False
        assert "unexpected error" in msg
        assert "AST parser lock failure" in msg


def test_controller_validator_failure_cannot_bypass_verification(tmp_path: Path) -> None:
    """A validator error does not allow bypassing required verification commands."""
    proj_dir = tmp_path / "task_manager"
    proj_dir.mkdir()
    (proj_dir / "main.py").write_text("class A:\n    pass\n", encoding="utf-8")

    settings = Settings(workspace_root=tmp_path, require_verification=True)
    reg = ToolRegistry()
    agent = Agent(
        provider=ScriptedMockProvider(settings, []),
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        require_verification=True,
    )

    rec = ToolExecutionRecord(
        step=1,
        tool_name="write_file",
        tool_call_id="c1",
        arguments={"path": "task_manager/main.py"},
        output="Created",
        executed=True,
    )

    with patch("yok_ai.validator.validate_project", side_effect=OSError("Disk read failure")):
        ok, msg = agent._verify_completion({"summary": "done", "verification_evidence": "none"}, [rec])
        assert ok is False
        assert "filesystem error" in msg
