"""Technology-aware verification planner deriving checks from detected stacks and tasks."""

import re
from typing import List, Optional

from yok_ai.verifier.javascript_verifier import extract_runnable_node_test_script
from yok_ai.verifier.types import (
    CheckType,
    ProjectTechnology,
    TechnologyDetectionResult,
    VerificationCheck,
    VerificationPlan,
)

_TASK_TESTS_RE = re.compile(
    r"\b(?:pytest|unit\s*tests?|test\s+suite|write\s+tests|run\s+tests)\b",
    re.IGNORECASE,
)


def build_verification_plan(
    task: str,
    detection: TechnologyDetectionResult,
    *,
    verification_timeout: float = 30.0,
    enable_browser_verification: bool = False,
    expected_deliverables: Optional[List[str]] = None,
) -> VerificationPlan:
    """Build a stack-appropriate VerificationPlan from detected workspace technologies.

    Strictly avoids selecting Python pytest for non-Python workspaces and avoids hardcoding
    benchmark-specific filenames.
    """
    techs = set(detection.detected_technologies)
    if detection.technology in (ProjectTechnology.PYTHON, ProjectTechnology.JAVASCRIPT, ProjectTechnology.NODE, ProjectTechnology.WEB_STATIC):
        techs.add(detection.technology)

    checks: List[VerificationCheck] = []
    relevant_files: set[str] = set()
    notes: List[str] = []
    task_requests_tests = bool(_TASK_TESTS_RE.search(task or ""))
    ev = detection.evidence

    # 1. Python Component Planning
    if ProjectTechnology.PYTHON in techs:
        py_files = sorted(set(ev.python_files + ev.python_test_files))
        relevant_files.update(py_files)
        checks.append(
            VerificationCheck(
                check_id="py_structure_ast",
                technology=ProjectTechnology.PYTHON,
                check_type=CheckType.STRUCTURE,
                description="Validate Python AST syntax, project layout, and import consistency.",
                relevant_files=py_files,
                required=True,
                command=None,
                cwd=".",
                timeout=verification_timeout,
                requires_authorization=False,
                expected_evidence_type="python_ast_and_imports",
            )
        )

        if ev.python_test_files or task_requests_tests:
            relevant_files.update(ev.python_test_files)
            checks.append(
                VerificationCheck(
                    check_id="py_pytest",
                    technology=ProjectTechnology.PYTHON,
                    check_type=CheckType.UNIT_TEST,
                    description="Execute discoverable Python pytest suite cleanly via authorized shell execution.",
                    relevant_files=ev.python_test_files or py_files,
                    required=True,
                    command="pytest",
                    cwd=".",
                    timeout=verification_timeout,
                    requires_authorization=True,
                    expected_evidence_type="pytest_exit_0",
                )
            )
        elif ev.python_files:
            checks.append(
                VerificationCheck(
                    check_id="py_execution",
                    technology=ProjectTechnology.PYTHON,
                    check_type=CheckType.EXECUTION,
                    description="Execute Python script/verification command and confirm exit code 0.",
                    relevant_files=ev.python_files,
                    required=True,
                    command=None,
                    cwd=".",
                    timeout=verification_timeout,
                    requires_authorization=True,
                    expected_evidence_type="python_execution_exit_0",
                )
            )

    # 2. Static Website Component Planning (NEVER selects pytest)
    if ProjectTechnology.WEB_STATIC in techs:
        web_files = sorted(set(ev.html_files + ev.css_files + ev.js_files))
        relevant_files.update(web_files)
        checks.append(
            VerificationCheck(
                check_id="web_html_assets",
                technology=ProjectTechnology.WEB_STATIC,
                check_type=CheckType.ASSET_INTEGRITY,
                description="Parse HTML documents and verify local stylesheet/script references and structure.",
                relevant_files=sorted(set(ev.html_files + ev.css_files)),
                required=True,
                command=None,
                cwd=".",
                timeout=verification_timeout,
                requires_authorization=False,
                expected_evidence_type="html_asset_integrity",
            )
        )
        if ev.js_files:
            checks.append(
                VerificationCheck(
                    check_id="web_js_syntax",
                    technology=ProjectTechnology.WEB_STATIC,
                    check_type=CheckType.SYNTAX,
                    description="Validate client JavaScript syntax using node --check without executing code.",
                    relevant_files=list(ev.js_files),
                    required=True,
                    command=None,
                    cwd=".",
                    timeout=verification_timeout,
                    requires_authorization=False,
                    expected_evidence_type="js_syntax_check",
                )
            )
        checks.append(
            VerificationCheck(
                check_id="web_browser_runtime",
                technology=ProjectTechnology.WEB_STATIC,
                check_type=CheckType.BROWSER,
                description=(
                    "Optional headless browser check for rendered DOM/UI interaction "
                    "(requires installed runtime and authorization)."
                ),
                relevant_files=list(ev.html_files),
                required=False,
                command=None,
                cwd=".",
                timeout=verification_timeout,
                requires_authorization=True,
                expected_evidence_type="browser_runtime_check",
                advisory_only=True,
            )
        )
        notes.append(
            "Static website project detected: pytest is inapplicable and will not be planned or required."
        )

    # 3. Node.js / Standalone JavaScript Component Planning (NEVER selects pytest)
    if ProjectTechnology.NODE in techs or ProjectTechnology.JAVASCRIPT in techs:
        js_scope = sorted(set(ev.js_files + ev.js_test_files))
        if ProjectTechnology.NODE in techs and detection.has_package_json:
            js_scope.append("package.json")
        relevant_files.update(js_scope)

        if ev.js_files or ev.js_test_files:
            # Avoid duplicating web_js_syntax check if WEB_STATIC already planned identical check unless distinct
            if not any(c.check_id == "web_js_syntax" for c in checks):
                checks.append(
                    VerificationCheck(
                        check_id="js_syntax",
                        technology=(
                            ProjectTechnology.NODE
                            if ProjectTechnology.NODE in techs
                            else ProjectTechnology.JAVASCRIPT
                        ),
                        check_type=CheckType.SYNTAX,
                        description="Validate JavaScript (.js/.mjs/.cjs) syntax with node --check honoring module type.",
                        relevant_files=sorted(set(ev.js_files + ev.js_test_files)),
                        required=True,
                        command=None,
                        cwd=".",
                        timeout=verification_timeout,
                        requires_authorization=False,
                        expected_evidence_type="js_syntax_check",
                    )
                )

        if ProjectTechnology.NODE in techs:
            checks.append(
                VerificationCheck(
                    check_id="node_manifest",
                    technology=ProjectTechnology.NODE,
                    check_type=CheckType.MANIFEST,
                    description="Validate package.json schema and script configuration.",
                    relevant_files=["package.json"],
                    required=True,
                    command=None,
                    cwd=".",
                    timeout=verification_timeout,
                    requires_authorization=False,
                    expected_evidence_type="package_json_valid",
                )
            )
            runnable_test = extract_runnable_node_test_script(detection.package_json_data)
            if runnable_test or ev.js_test_files or task_requests_tests:
                checks.append(
                    VerificationCheck(
                        check_id="node_test_script",
                        technology=ProjectTechnology.NODE,
                        check_type=CheckType.UNIT_TEST,
                        description=(
                            f"Execute declared Node test verification ({runnable_test or 'JS test runner'}) "
                            "via authorized shell execution."
                        ),
                        relevant_files=sorted(set(["package.json"] + ev.js_test_files)),
                        required=bool(runnable_test or ev.js_test_files),
                        command="npm test" if runnable_test else None,
                        cwd=".",
                        timeout=verification_timeout,
                        requires_authorization=True,
                        expected_evidence_type="node_test_exit_0",
                    )
                )
        elif ev.js_test_files or task_requests_tests:
            checks.append(
                VerificationCheck(
                    check_id="js_tests",
                    technology=ProjectTechnology.JAVASCRIPT,
                    check_type=CheckType.UNIT_TEST,
                    description="Execute JavaScript test files via Node test runner.",
                    relevant_files=list(ev.js_test_files),
                    required=True,
                    command="node --test" if ev.js_test_files else None,
                    cwd=".",
                    timeout=verification_timeout,
                    requires_authorization=True,
                    expected_evidence_type="js_test_exit_0",
                )
            )

    if expected_deliverables:
        relevant_files.update(
            str(d).replace("\\", "/").lstrip("./") for d in expected_deliverables if d
        )

    return VerificationPlan(
        technology=detection.technology,
        detected_technologies=list(detection.detected_technologies),
        checks=checks,
        relevant_scope_files=sorted(relevant_files),
        notes=notes,
    )
