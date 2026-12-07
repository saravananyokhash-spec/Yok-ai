"""Lightweight pre-execution project structure, syntax, and test validation.

Validates that Python source and test files have:
1. Valid Python syntax and no markdown code fence leaks.
2. Consistent directory structures (flat, packaged, or src-layout).
3. Import statements that resolve to actual local modules, standard library, or installed dependencies.
4. Required package initializers (__init__.py) when packaged layouts are used.
5. Non-blocking advisory warnings for potential test antipatterns without overriding user requirements.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import sys
from typing import List, Optional, Set, Tuple, Union


# Standard library modules and known core runtime packages
STDLIB_MODULES: Set[str] = set(sys.stdlib_module_names) | set(sys.builtin_module_names) | {
    "_pytest",
    "typing_extensions",
}


@dataclass
class ValidationIssue:
    """A diagnostic issue found during project validation."""

    file_path: Path
    line_number: Optional[int]
    category: str  # "syntax", "structure", "import", "advisory", "test_antipattern", "specification"
    message: str
    is_error: bool = True

    def __str__(self) -> str:
        loc = f"{self.file_path.name}"
        if self.line_number is not None:
            loc += f":{self.line_number}"
        level = "ERROR" if self.is_error else "WARNING"
        return f"[{level}] [{self.category}] {loc} - {self.message}"


@dataclass
class ProjectValidationReport:
    """Comprehensive validation report for a project directory."""

    is_valid: bool
    structure_type: str  # "flat", "packaged", "empty", "mixed"
    project_root: Path
    source_files: List[Path] = field(default_factory=list)
    test_files: List[Path] = field(default_factory=list)
    issues: List[ValidationIssue] = field(default_factory=list)
    recommended_pytest_cwd: Optional[Path] = None
    recommended_pytest_cmd: Optional[str] = None

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.is_error]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if not i.is_error]

    def to_summary(self) -> str:
        """Render a concise, actionable summary string for models and humans."""
        status = "PASSED" if self.is_valid else "FAILED"
        lines = [
            f"Project Validation: {status}",
            f"- Project Root: {self.project_root.name or '.'}",
            f"- Structure: {self.structure_type}",
            f"- Source Files: {', '.join(f.name for f in self.source_files) if self.source_files else 'None'}",
            f"- Test Files: {', '.join(f.name for f in self.test_files) if self.test_files else 'None'}",
        ]
        if self.recommended_pytest_cwd and self.recommended_pytest_cmd:
            rel_cwd = self.recommended_pytest_cwd.name or "."
            lines.append(f"- Recommended Pytest: run_command(command='{self.recommended_pytest_cmd}', cwd='{rel_cwd}')")

        if self.errors:
            lines.append(f"- Errors ({len(self.errors)}):")
            for idx, err in enumerate(self.errors, 1):
                lines.append(f"  {idx}. {err}")
        if self.warnings:
            lines.append(f"- Warnings ({len(self.warnings)}):")
            for idx, warn in enumerate(self.warnings, 1):
                lines.append(f"  {idx}. {warn}")

        if not self.is_valid:
            lines.append("- Actionable Guidance:")
            for err in self.errors:
                if err.category == "import":
                    lines.append("  * Fix import statement to match actual file names on disk.")
                elif err.category == "structure":
                    lines.append("  * Create missing '__init__.py' file or switch to flat imports.")
                elif err.category == "syntax":
                    lines.append("  * Fix Python syntax error and remove any markdown code fences.")

        return "\n".join(lines)


def _is_test_file(file_path: Path) -> bool:
    """Determine whether a file is a test file based on naming and directory conventions."""
    name = file_path.name.lower()
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    parts = [p.lower() for p in file_path.parts]
    if "tests" in parts or "test" in parts:
        return True
    return False


def _find_python_files(root: Path) -> Tuple[List[Path], List[Path]]:
    """Discover and categorize all Python files under root into source and test files."""
    source_files: List[Path] = []
    test_files: List[Path] = []

    ignored_dirs = {
        ".git",
        ".pytest_cache",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "traces",
        ".gemini",
        "acceptance_workspace",
        "acceptance_workspace_phase2b",
        "acceptance_workspace_phase2c",
        "acceptance_workspace_phase2d",
        "build",
        "dist",
    }

    for p in root.rglob("*.py"):
        if any(ignored in p.parts or p.name.endswith(".egg-info") for ignored in ignored_dirs):
            continue
        if _is_test_file(p):
            test_files.append(p)
        else:
            source_files.append(p)

    return sorted(source_files), sorted(test_files)


def _check_syntax(file_path: Path) -> Tuple[Optional[ast.AST], Optional[ValidationIssue]]:
    """Parse a Python file and return (AST, error_issue)."""
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as ex:
        return None, ValidationIssue(
            file_path=file_path,
            line_number=None,
            category="syntax",
            message=f"Failed to read file: {ex}",
            is_error=True,
        )

    # Check for Markdown code fence leaks
    stripped = content.strip()
    if stripped.startswith("```"):
        return None, ValidationIssue(
            file_path=file_path,
            line_number=1,
            category="syntax",
            message="File contains Markdown code fences (e.g. ```python). Source files must contain raw code only.",
            is_error=True,
        )

    try:
        tree = ast.parse(content, filename=str(file_path))
        return tree, None
    except SyntaxError as syn_err:
        return None, ValidationIssue(
            file_path=file_path,
            line_number=syn_err.lineno,
            category="syntax",
            message=f"Syntax error at line {syn_err.lineno}: {syn_err.msg}",
            is_error=True,
        )


def _collect_defined_symbols(tree: ast.AST) -> Set[str]:
    """Collect top-level function, class, and variable names defined in a module."""
    symbols: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    symbols.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                symbols.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                symbols.add(alias.asname or alias.name)
    return symbols


def _resolve_import_spec(module_name: str) -> Tuple[str, bool]:
    """Resolve whether a module is a standard library module or an available external package.

    Returns:
        Tuple of (kind: str, is_available: bool)
        kind is one of: "stdlib", "external", "indeterminate", "unresolved"
    """
    root_module = module_name.split(".")[0]

    # 1. Standard library check
    if root_module in STDLIB_MODULES:
        return "stdlib", True

    # 2. Check sys.modules if already loaded in current runtime
    if root_module in sys.modules:
        return "external", True

    # 3. Dynamic environment check via find_spec
    try:
        spec = importlib.util.find_spec(root_module)
        if spec is not None:
            return "external", True
        return "unresolved", False
    except (ImportError, AttributeError, ValueError, TypeError):
        return "indeterminate", True
    except Exception:
        # Never crash on unusual third-party finder exceptions; treat as indeterminate
        return "indeterminate", True


def _find_local_candidate_roots(project_root: Path, test_file: Path) -> List[Path]:
    """Collect candidate root directories on disk where local modules/packages may reside."""
    candidates: List[Path] = [
        test_file.parent,
        project_root,
        project_root / "src",
    ]
    # If test is in a subdirectory such as tests/ or test/
    if test_file.parent.name in ("tests", "test"):
        candidates.append(test_file.parent.parent)
        candidates.append(test_file.parent.parent / "src")

    seen: Set[Path] = set()
    roots: List[Path] = []
    for c in candidates:
        try:
            c_res = c.resolve()
            if c_res.is_dir() and c_res not in seen:
                seen.add(c_res)
                roots.append(c)
        except Exception:
            pass
    return roots


def _check_test_antipatterns(test_file: Path, tree: ast.AST) -> List[ValidationIssue]:
    """Inspect AST of a test file for advisory warnings without blocking execution."""
    issues: List[ValidationIssue] = []

    for node in ast.walk(tree):
        # 1. Advisory for explicit __del__() calls (non-blocking warning)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "__del__":
                issues.append(
                    ValidationIssue(
                        file_path=test_file,
                        line_number=getattr(node, "lineno", None),
                        category="advisory",
                        message=(
                            "Advisory: Explicit call to '__del__()' detected in test code. "
                            "Standard Python classes typically rely on garbage collection unless "
                            "explicitly testing custom destructor behavior."
                        ),
                        is_error=False,
                    )
                )

        # 2. Advisory for contradictory status assertions (non-blocking warning)
        if isinstance(node, ast.Assert):
            test_src = ""
            try:
                test_src = ast.unparse(node.test)
            except Exception:
                pass

            lower_src = test_src.lower()
            if (
                ("not " in lower_src and "pending" in lower_src and "completed" in lower_src and "and" in lower_src)
                or ("is_pending is false" in lower_src and "is_completed is false" in lower_src)
                or ("pending == false" in lower_src and "completed == false" in lower_src)
                or ("not in " in lower_src and "pending" in lower_src and "completed" in lower_src and "and" in lower_src)
            ):
                issues.append(
                    ValidationIssue(
                        file_path=test_file,
                        line_number=getattr(node, "lineno", None),
                        category="advisory",
                        message=(
                            f"Advisory: Status assertion at line {getattr(node, 'lineno', '?')} "
                            f"('{test_src}') checks both pending and completed states as false. "
                            f"Verify this reflects intended state invariants."
                        ),
                        is_error=False,
                    )
                )

    # 3. Advisory for unrequested exception assumptions on complete_task (non-blocking warning)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                if isinstance(stmt, ast.With):
                    ctx_str = ""
                    try:
                        ctx_str = ast.unparse(stmt.items[0].context_expr)
                    except Exception:
                        pass
                    if "pytest.raises(ValueError)" in ctx_str:
                        for b_stmt in stmt.body:
                            call_node = None
                            if isinstance(b_stmt, ast.Expr) and isinstance(b_stmt.value, ast.Call):
                                call_node = b_stmt.value
                            elif isinstance(b_stmt, ast.Assign) and isinstance(b_stmt.value, ast.Call):
                                call_node = b_stmt.value

                            if call_node and getattr(call_node.func, "attr", "") == "complete_task":
                                issues.append(
                                    ValidationIssue(
                                        file_path=test_file,
                                        line_number=getattr(stmt, "lineno", None),
                                        category="advisory",
                                        message=(
                                            f"Advisory: Expecting ValueError on repeated complete_task calls at line {getattr(stmt, 'lineno', '?')} "
                                            f"introduces an exception assumption. Ensure this was explicitly requested."
                                        ),
                                        is_error=False,
                                    )
                                )

    return issues


def _check_imports(
    test_file: Path,
    tree: ast.AST,
    project_root: Path,
    source_files: List[Path],
    is_flat_layout: bool,
    source_symbols_cache: dict[Path, Set[str]],
) -> List[ValidationIssue]:
    """Inspect imports in a test file for consistency with the project structure."""
    issues: List[ValidationIssue] = []
    parent_dir_name = test_file.parent.name
    project_dir_name = project_root.name
    candidate_roots = _find_local_candidate_roots(project_root, test_file)

    for node in ast.walk(tree):
        imported_module: Optional[str] = None
        imported_names: List[str] = []

        if isinstance(node, ast.ImportFrom):
            imported_module = node.module
            imported_names = [alias.name for alias in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_module = alias.name
                imported_names = []

        if not imported_module:
            continue

        root_module = imported_module.split(".")[0]

        # Case 1: Flat layout import mismatch
        # e.g. test_file is in task_manager/ and does: from task_manager import TaskManager
        if is_flat_layout and root_module in (parent_dir_name, project_dir_name):
            sub_mod = imported_module.split(".")[1] if "." in imported_module else "main"
            issues.append(
                ValidationIssue(
                    file_path=test_file,
                    line_number=getattr(node, "lineno", None),
                    category="import",
                    message=(
                        f"Import mismatch: '{test_file.name}' imports 'from {imported_module} ...', "
                        f"but '{root_module}' is the project directory name, not an importable package in this flat structure. "
                        f"In a flat layout, import directly from the module name (e.g. 'from {sub_mod} import ...')."
                    ),
                    is_error=True,
                )
            )
            continue

        # Check whether root_module exists in local candidate roots
        found_local = False
        for cand_dir in candidate_roots:
            pkg_dir = cand_dir / root_module
            mod_file = cand_dir / f"{root_module}.py"

            if pkg_dir.is_dir():
                found_local = True
                init_file = pkg_dir / "__init__.py"
                if not init_file.exists():
                    issues.append(
                        ValidationIssue(
                            file_path=test_file,
                            line_number=getattr(node, "lineno", None),
                            category="structure",
                            message=(
                                f"Missing package initializer: Directory '{root_module}' is imported as a package, "
                                f"but '{pkg_dir.name}/__init__.py' does not exist. Create '__init__.py' to make it an "
                                f"importable package."
                            ),
                            is_error=True,
                        )
                    )
                else:
                    # Check nested submodule resolution
                    parts = imported_module.split(".")
                    curr: Path = pkg_dir
                    for part in parts[1:]:
                        sub_file = curr / f"{part}.py"
                        sub_dir = curr / part
                        if sub_file.exists():
                            curr = sub_file
                        elif sub_dir.is_dir():
                            if not (sub_dir / "__init__.py").exists():
                                issues.append(
                                    ValidationIssue(
                                        file_path=test_file,
                                        line_number=getattr(node, "lineno", None),
                                        category="structure",
                                        message=(
                                            f"Missing package initializer: Subpackage '{part}' in '{curr.name}' "
                                            f"is missing '__init__.py'."
                                        ),
                                        is_error=True,
                                    )
                                )
                            curr = sub_dir
                        else:
                            issues.append(
                                ValidationIssue(
                                    file_path=test_file,
                                    line_number=getattr(node, "lineno", None),
                                    category="import",
                                    message=(
                                        f"Nonexistent module import: Submodule '{part}' does not exist in package "
                                        f"'{curr.name}'."
                                    ),
                                    is_error=True,
                                )
                            )
                            break

                    # Check defined symbols if a file was reached
                    if curr.is_file() and isinstance(node, ast.ImportFrom) and imported_names and "*" not in imported_names:
                        if curr not in source_symbols_cache:
                            src_tree, _ = _check_syntax(curr)
                            source_symbols_cache[curr] = _collect_defined_symbols(src_tree) if src_tree else set()
                        defined = source_symbols_cache[curr]
                        if defined:
                            for sym in imported_names:
                                if sym not in defined:
                                    issues.append(
                                        ValidationIssue(
                                            file_path=test_file,
                                            line_number=getattr(node, "lineno", None),
                                            category="import",
                                            message=f"Symbol '{sym}' is imported from '{imported_module}', but is not defined in '{curr.name}'.",
                                            is_error=True,
                                        )
                                    )
                break

            elif mod_file.exists():
                found_local = True
                if isinstance(node, ast.ImportFrom) and imported_names and "*" not in imported_names:
                    if mod_file not in source_symbols_cache:
                        src_tree, _ = _check_syntax(mod_file)
                        source_symbols_cache[mod_file] = _collect_defined_symbols(src_tree) if src_tree else set()
                    defined = source_symbols_cache[mod_file]
                    if defined:
                        for sym in imported_names:
                            if sym not in defined:
                                issues.append(
                                    ValidationIssue(
                                        file_path=test_file,
                                        line_number=getattr(node, "lineno", None),
                                        category="import",
                                        message=f"Symbol '{sym}' is imported from '{root_module}', but is not defined in '{mod_file.name}'.",
                                        is_error=True,
                                    )
                                )
                break

        if found_local:
            continue

        # If not found locally, resolve against Python environment (stdlib, external packages)
        kind, is_available = _resolve_import_spec(root_module)
        if is_available or kind in ("stdlib", "external", "indeterminate"):
            continue

        # Truly unresolved import
        issues.append(
            ValidationIssue(
                file_path=test_file,
                line_number=getattr(node, "lineno", None),
                category="import",
                message=(
                    f"Nonexistent module import: Module '{imported_module}' does not exist on disk "
                    f"under project root '{project_root.name}' and is not installed in the Python environment."
                ),
                is_error=True,
            )
        )

    return issues


def validate_project(
    workspace_root: Path,
    project_path: Optional[Union[str, Path]] = None,
) -> ProjectValidationReport:
    """Validate project structure, syntax, and test import consistency.

    Args:
        workspace_root: Absolute path to the workspace root directory.
        project_path: Optional path to project directory or file relative to workspace_root.
                      Defaults to workspace_root or first subdirectory containing code.

    Returns:
        ProjectValidationReport containing validation findings, structure type, and recommendations.
    """
    workspace_root = Path(workspace_root).resolve()
    target_dir = workspace_root
    if project_path is not None and str(project_path).strip() and str(project_path).strip() != ".":
        target_dir = (workspace_root / project_path).resolve()

    # If target_dir is a file, use its parent directory
    if target_dir.is_file():
        target_dir = target_dir.parent

    # If target_dir has no python files directly, check subdirectories (e.g. task_manager/)
    source_files, test_files = _find_python_files(target_dir)

    if not source_files and not test_files:
        # Check direct subdirectories for a project
        subdirs = [p for p in target_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
        for s in subdirs:
            s_sources, s_tests = _find_python_files(s)
            if s_sources or s_tests:
                target_dir = s
                source_files, test_files = s_sources, s_tests
                break

    if not source_files and not test_files:
        return ProjectValidationReport(
            is_valid=True,
            structure_type="empty",
            project_root=target_dir,
            source_files=[],
            test_files=[],
            issues=[],
        )

    issues: List[ValidationIssue] = []

    # 1. Syntax Validation for all files
    ast_cache: dict[Path, ast.AST] = {}
    for py_file in source_files + test_files:
        tree, syn_issue = _check_syntax(py_file)
        if syn_issue:
            issues.append(syn_issue)
        elif tree:
            ast_cache[py_file] = tree

    # 2. Determine Structure Type
    all_files = source_files + test_files
    unique_dirs = {p.parent for p in all_files}
    has_init = any(p.name == "__init__.py" for p in all_files)
    has_src = (target_dir / "src").is_dir() or any("src" in p.parts for p in source_files)

    is_flat_layout = False
    if len(unique_dirs) == 1 and not has_init and not has_src:
        is_flat_layout = True
        structure_type = "flat"
        rec_cwd = list(unique_dirs)[0]
        rec_cmd = "pytest"
    elif has_init or has_src:
        structure_type = "packaged"
        rec_cwd = target_dir
        rec_cmd = "pytest"
    else:
        structure_type = "mixed"
        rec_cwd = target_dir
        rec_cmd = "pytest"

    # 3. Test Antipatterns and Quality Checks (Advisory)
    for test_file in test_files:
        tree = ast_cache.get(test_file)
        if tree:
            issues.extend(_check_test_antipatterns(test_file, tree))

    # 4. Import Consistency Checks
    source_symbols_cache: dict[Path, Set[str]] = {}
    for test_file in test_files:
        tree = ast_cache.get(test_file)
        if tree:
            issues.extend(
                _check_imports(
                    test_file=test_file,
                    tree=tree,
                    project_root=target_dir,
                    source_files=source_files,
                    is_flat_layout=is_flat_layout,
                    source_symbols_cache=source_symbols_cache,
                )
            )

    has_errors = any(i.is_error for i in issues)
    return ProjectValidationReport(
        is_valid=not has_errors,
        structure_type=structure_type,
        project_root=target_dir,
        source_files=source_files,
        test_files=test_files,
        issues=issues,
        recommended_pytest_cwd=rec_cwd,
        recommended_pytest_cmd=rec_cmd,
    )
