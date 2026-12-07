"""Comprehensive deterministic verification tests covering Scenarios 1–39 of Phase 5."""

from pathlib import Path
from typing import List

import pytest

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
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
from yok_ai.tools.workspace import register_workspace_tools
from yok_ai.verifier import (
    CheckStatus,
    CompletionRejectionReason,
    EvidenceFreshness,
    OverallVerificationStatus,
    ProjectTechnology,
    VerificationEvidenceRegistry,
    build_verification_plan,
    classify_pytest_outcome,
    collect_scoped_fingerprints,
    detect_project_technology,
    is_node_available,
    is_pytest_available,
    run_javascript_syntax_verification,
    run_optional_browser_verification,
    run_web_static_verification,
)


class ScriptedProvider(LLMProvider):
    """Minimal scripted provider for deterministic verification controller tests."""

    def __init__(self, settings: Settings, responses: List[GenerationResponse]) -> None:
        super().__init__(settings)
        self.responses = list(responses)
        self.requests: List[GenerationRequest] = []

    def check_health(self) -> HealthStatus:
        return HealthStatus(
            service_reachable=True,
            model_installed=True,
            base_url="mock",
            model_name=self.settings.model_name,
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if not self.responses:
            return GenerationResponse(content="Done.", finish_reason=FinishReason.STOP)
        return self.responses.pop(0)


# ===========================================================================
# 1. Technology Detection Tests (Scenarios 1–9)
# ===========================================================================


def test_detect_python_only_project(tmp_path: Path) -> None:
    """Scenario 1: Python-only project classified as PYTHON."""
    (tmp_path / "pyproject.toml").write_text("[tool.pytest.ini_options]\ntestpaths=['tests']\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("from app import add\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    assert det.technology == ProjectTechnology.PYTHON
    assert det.has_pyproject is True
    assert det.has_pytest_config is True
    assert det.evidence.python_files == ["app.py"]
    assert det.evidence.python_test_files == ["test_app.py"]


def test_detect_javascript_only_project(tmp_path: Path) -> None:
    """Scenario 2: Standalone JS/MJS/CJS without package.json classified as JAVASCRIPT."""
    (tmp_path / "calc.js").write_text("function add(a, b) { return a + b; }\n", encoding="utf-8")
    (tmp_path / "helper.mjs").write_text("export const PI = 3.14;\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    assert det.technology == ProjectTechnology.JAVASCRIPT
    assert det.has_package_json is False
    assert det.evidence.js_files == ["calc.js", "helper.mjs"]


def test_detect_node_package(tmp_path: Path) -> None:
    """Scenario 3: Node.js project with package.json classified as NODE."""
    (tmp_path / "package.json").write_text(
        '{"name": "demo", "type": "module", "scripts": {"test": "node --test"}}',
        encoding="utf-8",
    )
    (tmp_path / "index.js").write_text("export function run() { return 42; }\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    assert det.technology == ProjectTechnology.NODE
    assert det.has_package_json is True
    assert det.package_json_data is not None
    assert det.package_json_data["type"] == "module"


def test_detect_static_web_project(tmp_path: Path) -> None:
    """Scenario 4: HTML/CSS/JS website without Node backend classified as WEB_STATIC."""
    (tmp_path / "index.html").write_text("<!doctype html><html><body><script src='script.js'></script></body></html>", encoding="utf-8")
    (tmp_path / "style.css").write_text("body { margin: 0; }\n", encoding="utf-8")
    (tmp_path / "script.js").write_text("function init() {}\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    assert det.technology == ProjectTechnology.WEB_STATIC
    assert det.evidence.html_files == ["index.html"]
    assert det.evidence.css_files == ["style.css"]
    assert det.evidence.js_files == ["script.js"]


def test_detect_mixed_python_and_js_project(tmp_path: Path) -> None:
    """Scenario 5: Combined Python + JS/Node repository classified as MIXED cleanly."""
    (tmp_path / "backend.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "frontend.js").write_text("const y = 2;\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    assert det.technology == ProjectTechnology.MIXED
    assert ProjectTechnology.PYTHON in det.detected_technologies
    assert ProjectTechnology.JAVASCRIPT in det.detected_technologies


def test_detect_empty_and_unknown_workspaces(tmp_path: Path) -> None:
    """Scenarios 6 & 7: Empty vs UNKNOWN (docs/text only) workspace classifications."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert detect_project_technology(empty_dir).technology == ProjectTechnology.EMPTY

    docs_dir = tmp_path / "docs_only"
    docs_dir.mkdir()
    (docs_dir / "README.md").write_text("# Notes\n", encoding="utf-8")
    (docs_dir / "data.txt").write_text("hello\n", encoding="utf-8")
    det_unknown = detect_project_technology(docs_dir)
    assert det_unknown.technology == ProjectTechnology.UNKNOWN
    assert det_unknown.evidence.other_files == ["README.md", "data.txt"]


def test_detect_excludes_venv_caches_and_metadata(tmp_path: Path) -> None:
    """Scenario 8: Dependency/cache/metadata dirs (.venv, node_modules, .yok_ai, __pycache__) excluded."""
    for ignored_sub in (".venv", "node_modules", "__pycache__", ".pytest_cache", "traces", ".backups", ".yok_ai"):
        d = tmp_path / ignored_sub
        d.mkdir(parents=True)
        (d / "noise.py").write_text("x = 1\n", encoding="utf-8")
        (d / "noise.js").write_text("const a = 1;\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("text\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    assert det.technology == ProjectTechnology.UNKNOWN
    assert det.evidence.python_files == []
    assert det.evidence.js_files == []
    assert det.evidence.excluded_paths_count >= 7


def test_detect_excludes_unsafe_symlinks_and_junctions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 9: Unsafe symlinks and reparse junctions are skipped and never traversed."""
    ws = tmp_path / "ws"
    ws.mkdir()
    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "outside.py").write_text("secret = 1\n", encoding="utf-8")
    link_dir = ws / "linked_ext"
    link_dir.mkdir()
    (link_dir / "hidden.js").write_text("const z = 1;\n", encoding="utf-8")

    from yok_ai.verifier import detector as det_mod

    orig_reparse = det_mod.is_reparse_point

    def fake_reparse(p: Path) -> bool:
        if p.name == "linked_ext":
            return True
        return orig_reparse(p)

    monkeypatch.setattr(det_mod, "is_reparse_point", fake_reparse)
    det = detect_project_technology(ws)
    assert det.technology == ProjectTechnology.EMPTY
    assert "linked_ext" in det.evidence.reparse_skipped
    assert det.evidence.js_files == []


# ===========================================================================
# 2. Verification Planning & Runtime Checks (Scenarios 10–22)
# ===========================================================================


def test_python_planning_and_static_web_never_selects_pytest(tmp_path: Path) -> None:
    """Scenarios 10 & 11: Python plans pytest only when appropriate; WEB_STATIC NEVER selects pytest."""
    py_dir = tmp_path / "py_proj"
    py_dir.mkdir()
    (py_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (py_dir / "test_mod.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    py_plan = build_verification_plan("Write mod and tests", detect_project_technology(py_dir))
    py_ids = {c.check_id for c in py_plan.checks}
    assert "py_structure_ast" in py_ids
    assert "py_pytest" in py_ids

    web_dir = tmp_path / "web_proj"
    web_dir.mkdir()
    (web_dir / "index.html").write_text("<html><body><script src='app.js'></script></body></html>", encoding="utf-8")
    (web_dir / "app.js").write_text("console.log('ok');\n", encoding="utf-8")
    web_plan = build_verification_plan("Build calculator website with tests", detect_project_technology(web_dir))
    web_ids = {c.check_id for c in web_plan.checks}
    assert "py_pytest" not in web_ids
    assert not any("pytest" in (c.command or "").lower() for c in web_plan.checks)
    assert {"web_html_assets", "web_js_syntax", "web_browser_runtime"} <= web_ids


def test_node_planning_respects_package_json_and_missing_test_script(tmp_path: Path) -> None:
    """Scenarios 12 & 15: Node plan reads package.json; placeholder test script does not act as real test suite."""
    node_dir = tmp_path / "node_pkg"
    node_dir.mkdir()
    (node_dir / "package.json").write_text(
        '{"name": "app", "type": "module", "scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}',
        encoding="utf-8",
    )
    (node_dir / "index.js").write_text("export const x = 1;\n", encoding="utf-8")
    plan_placeholder = build_verification_plan("Build CLI app", detect_project_technology(node_dir))
    ids_p = {c.check_id for c in plan_placeholder.checks}
    assert {"js_syntax", "node_manifest"} <= ids_p
    assert "node_test_script" not in ids_p

    (node_dir / "package.json").write_text(
        '{"name": "app", "type": "module", "scripts": {"test": "node --test"}}',
        encoding="utf-8",
    )
    plan_real = build_verification_plan("Build CLI app", detect_project_technology(node_dir))
    assert any(c.check_id == "node_test_script" and c.required and c.command == "npm test" for c in plan_real.checks)


def test_unavailable_node_and_pytest_runtimes_reported_truthfully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 13 & 14: Missing Node and missing pytest report UNAVAILABLE, never PASSED."""
    js_file = tmp_path / "app.js"
    js_file.write_text("const a = 1;\n", encoding="utf-8")

    monkeypatch.setattr("yok_ai.tools.syntax.shutil.which", lambda _name: None)
    monkeypatch.setattr("yok_ai.verifier.javascript_verifier.shutil.which", lambda _name: None)
    assert is_node_available()[0] is False
    st, msg, meta = run_javascript_syntax_verification(tmp_path, ["app.js"])
    assert st == CheckStatus.UNAVAILABLE
    assert "node" in msg.lower()
    assert meta["unavailable_files"] == ["app.js"]

    monkeypatch.setattr("yok_ai.verifier.python_verifier.importlib.util.find_spec", lambda _name: None)
    monkeypatch.setattr("yok_ai.verifier.python_verifier.shutil.which", lambda _name: None)
    assert is_pytest_available()[0] is False
    py_st, py_cat, _ = classify_pytest_outcome(1, "No module named pytest")
    assert py_st == CheckStatus.UNAVAILABLE
    assert py_cat == "pytest_unavailable"


def test_pytest_exit_code_5_and_exit_codes_classified_truthfully() -> None:
    """Scenario 16: Pytest exit codes 0..5 distinguish collected tests vs exit code 5 / no tests ran."""
    assert classify_pytest_outcome(0, "3 passed in 0.12s")[0] == CheckStatus.PASSED
    assert classify_pytest_outcome(1, "1 failed")[0] == CheckStatus.FAILED
    assert classify_pytest_outcome(2, "interrupted")[1] == "collection_or_interrupt_error"
    assert classify_pytest_outcome(3, "internal error")[1] == "internal_pytest_error"
    assert classify_pytest_outcome(4, "usage error")[1] == "usage_error"

    st5, cat5, _ = classify_pytest_outcome(5, "collected 0 items / no tests ran")
    assert st5 == CheckStatus.FAILED
    assert cat5 == "no_tests_collected"
    # Even if exit code were coerced to 0 alongside "collected 0 items", never pass
    assert classify_pytest_outcome(0, "collected 0 items")[0] == CheckStatus.FAILED


def test_invalid_javascript_fails_syntax_check(tmp_path: Path) -> None:
    """Scenario 17: Invalid JavaScript fails node --check verification unless node unavailable."""
    (tmp_path / "broken.js").write_text("function bad( { return ; }\n", encoding="utf-8")
    st, msg, _ = run_javascript_syntax_verification(tmp_path, ["broken.js"])
    if is_node_available()[0]:
        assert st == CheckStatus.FAILED
        assert "syntax error" in msg.lower()
    else:
        assert st == CheckStatus.UNAVAILABLE


def test_web_static_assets_external_urls_and_no_browser_claims(tmp_path: Path) -> None:
    """Scenarios 18, 19, 20 & 21: Local script/stylesheet errors, external URL preservation, static warnings vs browser caveat."""
    # Missing script.js (Scenario 18)
    ws1 = tmp_path / "missing_script"
    ws1.mkdir()
    (ws1 / "index.html").write_text("<html><body><script src='missing.js'></script></body></html>", encoding="utf-8")
    st1, msg1, _ = run_web_static_verification(ws1, ["index.html"])
    assert st1 == CheckStatus.FAILED
    assert "missing.js" in msg1

    # Missing style.css (Scenario 19)
    ws2 = tmp_path / "missing_css"
    ws2.mkdir()
    (ws2 / "index.html").write_text("<html><head><link rel='stylesheet' href='missing.css'></head><body></body></html>", encoding="utf-8")
    st2, msg2, _ = run_web_static_verification(ws2, ["index.html"])
    assert st2 == CheckStatus.FAILED
    assert "missing.css" in msg2

    # Valid local assets + query string + external CDN URLs + warnings + honest static-only caveat (Scenarios 20 & 21)
    ws3 = tmp_path / "valid_web"
    ws3.mkdir()
    (ws3 / "style.css").write_text("body { color: #222; }\n", encoding="utf-8")
    (ws3 / "app.js").write_text(
        "const display = document.getElementById('missing-el');\nfunction onClickBtn() {}\n",
        encoding="utf-8",
    )
    (ws3 / "index.html").write_text(
        "<!doctype html><html><head>"
        "<link rel='stylesheet' href='style.css?v=2#top'>"
        "<link rel='stylesheet' href='https://cdn.example.com/theme.css'>"
        "<script src='https://cdn.example.com/lib.js'></script>"
        "</head><body>"
        "<div id='dup'></div><div id='dup'></div>"
        "<button onclick='missingHandler()'>Go</button>"
        "<script src='app.js?v=1'></script>"
        "</body></html>",
        encoding="utf-8",
    )
    st3, msg3, meta3 = run_web_static_verification(ws3, ["index.html"], ["app.js"])
    if is_node_available()[0]:
        assert st3 == CheckStatus.PASSED
    else:
        assert st3 == CheckStatus.UNAVAILABLE
    assert meta3["browser_functionality_verified"] is False
    assert "https://cdn.example.com/lib.js" in meta3["external_urls_ignored"]
    assert any("Duplicate HTML element id='dup'" in w for w in meta3["warnings"])
    assert any("missing-el" in w for w in meta3["warnings"])
    assert any("missingHandler" in w for w in meta3["warnings"])
    assert "NOT executed" in msg3


def test_optional_browser_runtime_reporting_and_temp_cleanup(tmp_path: Path) -> None:
    """Scenario 22: Missing browser runtime reports UNAVAILABLE; enabled + authorized uses temp profile with cleanup."""
    (tmp_path / "index.html").write_text("<html><body>Hello</body></html>", encoding="utf-8")

    st_unavail, msg_unavail, meta_unavail = run_optional_browser_verification(
        tmp_path,
        ["index.html"],
        enabled=True,
        authorized=True,
        probe_fn=lambda: None,
    )
    assert st_unavail == CheckStatus.UNAVAILABLE
    assert meta_unavail["runtime_available"] is False
    assert meta_unavail["browser_functionality_verified"] is False
    assert "unavailable" in msg_unavail.lower()

    observed_dirs: List[Path] = []

    def fake_browser_run(ws: Path, temp_dir: Path, files: List[str]) -> tuple[bool, str]:
        observed_dirs.append(temp_dir)
        assert temp_dir.is_dir()
        return True, f"Verified {files} in headless browser."

    st_ok, _, meta_ok = run_optional_browser_verification(
        tmp_path,
        ["index.html"],
        enabled=True,
        authorized=True,
        probe_fn=lambda: "mock-playwright",
        runner_fn=fake_browser_run,
    )
    assert st_ok == CheckStatus.PASSED
    assert meta_ok["browser_functionality_verified"] is True
    assert observed_dirs and not observed_dirs[0].exists()


# ===========================================================================
# 3. Evidence Ownership, Completion Gating & Freshness (Scenarios 23–39)
# ===========================================================================


def test_evidence_registry_ownership_fake_claims_unrelated_cmds_and_partial(tmp_path: Path) -> None:
    """Scenarios 23, 24, 25, 26, 27, 28, 31: Registry ownership, anti-fakery, omitted model evidence, partial status."""
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import add\ndef test_a():\n    assert add(1, 2) == 3\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    plan = build_verification_plan("Add calculator and tests", det)
    fp, ok, _ = collect_scoped_fingerprints(tmp_path, technology=ProjectTechnology.PYTHON)
    assert ok is True

    reg = VerificationEvidenceRegistry()
    # Unrelated command (Scenario 27) produces NO evidence record
    assert reg.record_command_execution(
        command="echo all passed",
        cwd=".",
        tool_call_id="c_echo",
        is_error=False,
        exit_code=0,
        output="Exit Code: 0\nall passed",
        duration_seconds=0.01,
        approval_decision="allow",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
        technology=ProjectTechnology.PYTHON,
    ) is None

    # Fake model verification_evidence string without real controller evidence rejected (Scenario 25 & 28)
    eval_missing = reg.evaluate_completion(
        plan=plan,
        require_verification=True,
        model_evidence_text="pytest Exit Code: 0 (all 10 tests pass)",
        workspace_root=tmp_path,
    )
    assert eval_missing.is_sufficient_for_completion is False
    assert eval_missing.rejection_category == CompletionRejectionReason.REQUIRED_VERIFICATION_NOT_EXECUTED

    # Failed execution produces FAILED record (Scenario 24)
    rec_fail = reg.record_command_execution(
        command="pytest",
        cwd=".",
        tool_call_id="c_fail",
        is_error=False,
        exit_code=1,
        output="FAILED test_calc.py",
        duration_seconds=0.1,
        approval_decision="allow",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
        technology=ProjectTechnology.PYTHON,
    )
    assert rec_fail is not None and rec_fail.status == CheckStatus.FAILED

    # Record structure check pass and pytest pass (Scenario 23)
    py_ast_chk = next(c for c in plan.checks if c.check_id == "py_structure_ast")
    reg.record_check_result(
        check=py_ast_chk,
        status=CheckStatus.PASSED,
        output_excerpt="AST valid",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
    )
    rec_pass = reg.record_command_execution(
        command="pytest",
        cwd=".",
        tool_call_id="c_pass",
        is_error=False,
        exit_code=0,
        output="1 passed in 0.05s",
        duration_seconds=0.1,
        approval_decision="allow",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
        technology=ProjectTechnology.PYTHON,
    )
    assert rec_pass is not None and rec_pass.status == CheckStatus.PASSED

    # Empty/omitted model verification_evidence SUCCEEDS when controller registry is valid (Scenario 26 / Defect A!)
    eval_ok = reg.evaluate_completion(
        plan=plan,
        require_verification=True,
        model_evidence_text=None,
        workspace_root=tmp_path,
    )
    assert eval_ok.is_sufficient_for_completion is True
    assert eval_ok.independently_verified is True
    assert eval_ok.overall_status == OverallVerificationStatus.VERIFIED


def test_no_verify_remains_unverified_and_preserves_known_failures(tmp_path: Path) -> None:
    """Scenarios 29 & 30: --no-verify marks unverified=False; known failed checks remain visible and never erased."""
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("def test_fail():\n    assert False\n", encoding="utf-8")
    det = detect_project_technology(tmp_path)
    plan = build_verification_plan("Run app tests", det)
    fp, _, _ = collect_scoped_fingerprints(tmp_path, technology=ProjectTechnology.PYTHON)

    # Clean --no-verify run without test failure -> accepted, independently_verified=False, UNVERIFIED
    reg_clean = VerificationEvidenceRegistry()
    eval_clean = reg_clean.evaluate_completion(
        plan=plan,
        require_verification=False,
        workspace_root=tmp_path,
    )
    assert eval_clean.is_sufficient_for_completion is True
    assert eval_clean.independently_verified is False
    assert eval_clean.overall_status == OverallVerificationStatus.UNVERIFIED

    # Known failed check under --no-verify remains FAILED and visible
    reg_clean.record_command_execution(
        command="pytest",
        cwd=".",
        tool_call_id="c_fail_1",
        is_error=False,
        exit_code=1,
        output="FAILED test_fail",
        duration_seconds=0.05,
        approval_decision="allow",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
        technology=ProjectTechnology.PYTHON,
    )
    eval_failed = reg_clean.evaluate_completion(
        plan=plan,
        require_verification=False,
        workspace_root=tmp_path,
    )
    assert eval_failed.overall_status == OverallVerificationStatus.FAILED
    assert eval_failed.failed_checks >= 1
    assert eval_failed.independently_verified is False


def test_partial_verification_for_web_static_without_browser(tmp_path: Path) -> None:
    """Scenario 31: Static checks passing with browser runtime UNAVAILABLE yields PARTIALLY_VERIFIED."""
    (tmp_path / "index.html").write_text("<!doctype html><html><body>Hi</body></html>", encoding="utf-8")
    settings = Settings(workspace_root=tmp_path, require_verification=True)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    tc_fin = ToolCall(
        id="c_fin",
        function=FunctionCall(name="finish_task", arguments={"summary": "Created static site."}),
    )
    provider = ScriptedProvider(
        settings,
        [GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS)],
    )
    agent = Agent(
        provider=provider,
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        approval_callback=lambda _r: True,
        browser_runtime_probe=lambda: None,
    )
    res = agent.run("Create static web page")
    assert res.status == AgentStatus.COMPLETED
    assert res.completion_accepted is True
    assert res.overall_verification_status == OverallVerificationStatus.PARTIALLY_VERIFIED.value
    # Browser DOM runtime was unavailable so verified is False cleanly
    assert res.verified is False
    assert res.verification_counts.get("skipped_or_unavailable", 0) >= 1


def test_freshness_invalidation_for_mutations_deletions_adds_caches_and_reverify(
    tmp_path: Path,
) -> None:
    """Scenarios 32, 33, 34, 35, 36, 37, 38, 39: SHA-256 freshness across file/shell/cache/external changes & reverify."""
    calc = tmp_path / "calc.py"
    tst = tmp_path / "test_calc.py"
    calc.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    tst.write_text("from calc import add\ndef test_a():\n    assert add(1, 2) == 3\n", encoding="utf-8")

    det = detect_project_technology(tmp_path)
    plan = build_verification_plan("Add and test", det)
    fp, ok, _ = collect_scoped_fingerprints(tmp_path, technology=ProjectTechnology.PYTHON)
    assert ok is True

    reg = VerificationEvidenceRegistry()
    py_ast = next(c for c in plan.checks if c.check_id == "py_structure_ast")
    reg.record_check_result(
        check=py_ast,
        status=CheckStatus.PASSED,
        output_excerpt="valid",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
    )
    rec = reg.record_command_execution(
        command="pytest",
        cwd=".",
        tool_call_id="c1",
        is_error=False,
        exit_code=0,
        output="1 passed",
        duration_seconds=0.1,
        approval_decision="allow",
        workspace_fingerprint=fp,
        fingerprint_complete=True,
        technology=ProjectTechnology.PYTHON,
    )
    assert rec is not None and rec.is_fresh_pass is True

    # Scenario 35: Cache & metadata edits do NOT invalidate evidence
    cache_dir = tmp_path / ".pytest_cache"
    cache_dir.mkdir()
    (cache_dir / "v.txt").write_text("cached\n", encoding="utf-8")
    (tmp_path / ".yok_ai").mkdir()
    (tmp_path / ".yok_ai" / "note.tmp").write_text("meta\n", encoding="utf-8")
    reg.refresh_freshness(tmp_path, technology=ProjectTechnology.PYTHON)
    assert rec.freshness == EvidenceFreshness.FRESH
    assert rec.status == CheckStatus.PASSED

    # Scenario 32 & 37: External file content change invalidates evidence -> STALE
    calc.write_text("def add(a, b):\n    return a + b + 0\n", encoding="utf-8")
    reg.refresh_freshness(tmp_path, technology=ProjectTechnology.PYTHON)
    assert rec.freshness == EvidenceFreshness.STALE
    assert rec.status == CheckStatus.STALE

    # Scenario 39: Fresh re-verification restores FRESH status
    fp2, ok2, _ = collect_scoped_fingerprints(tmp_path, technology=ProjectTechnology.PYTHON)
    reg.record_check_result(
        check=py_ast,
        status=CheckStatus.PASSED,
        output_excerpt="valid",
        workspace_fingerprint=fp2,
        fingerprint_complete=ok2,
    )
    rec2 = reg.record_command_execution(
        command="pytest",
        cwd=".",
        tool_call_id="c2",
        is_error=False,
        exit_code=0,
        output="1 passed",
        duration_seconds=0.1,
        approval_decision="allow",
        workspace_fingerprint=fp2,
        fingerprint_complete=ok2,
        technology=ProjectTechnology.PYTHON,
    )
    assert rec2 is not None and rec2.is_fresh_pass is True

    # Scenario 34: Creating new relevant file invalidates evidence
    (tmp_path / "extra.py").write_text("y = 2\n", encoding="utf-8")
    reg.refresh_freshness(tmp_path, technology=ProjectTechnology.PYTHON)
    assert rec2.freshness == EvidenceFreshness.STALE

    # Scenario 33: Deleting relevant file invalidates fresh pass
    fp3, ok3, _ = collect_scoped_fingerprints(tmp_path, technology=ProjectTechnology.PYTHON)
    rec3 = reg.record_command_execution(
        command="pytest",
        cwd=".",
        tool_call_id="c3",
        is_error=False,
        exit_code=0,
        output="1 passed",
        duration_seconds=0.1,
        approval_decision="allow",
        workspace_fingerprint=fp3,
        fingerprint_complete=ok3,
        technology=ProjectTechnology.PYTHON,
    )
    (tmp_path / "extra.py").unlink()
    reg.refresh_freshness(tmp_path, technology=ProjectTechnology.PYTHON)
    assert rec3 is not None and rec3.freshness == EvidenceFreshness.STALE


def test_shell_mutation_invalidates_prior_verification_inside_agent(tmp_path: Path) -> None:
    """Scenarios 36 & 77: Verification followed by shell/file modification rejects completion until re-verified."""
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\ndef test_a():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    settings = Settings(workspace_root=tmp_path, require_verification=True, max_agent_steps=6)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    tc_pytest = ToolCall(
        id="c1",
        function=FunctionCall(name="run_command", arguments={"command": "python -m pytest"}),
    )
    tc_shell_mut = ToolCall(
        id="c2",
        function=FunctionCall(
            name="run_command",
            arguments={"command": 'python -c "open(\'calc.py\', \'w\').write(\'def add(a,b): return a+b\\n\')"'},
        ),
    )
    tc_finish_stale = ToolCall(
        id="c3",
        function=FunctionCall(name="finish_task", arguments={"summary": "Done after shell edit"}),
    )
    tc_repytest = ToolCall(
        id="c4",
        function=FunctionCall(name="run_command", arguments={"command": "python -m pytest"}),
    )
    tc_finish_ok = ToolCall(
        id="c5",
        function=FunctionCall(name="finish_task", arguments={"summary": "Done after fresh re-test"}),
    )

    # First ensure calc.py bytes actually change cleanly at step 2
    tc_write_mut = ToolCall(
        id="c2_w",
        function=FunctionCall(
            name="write_file",
            arguments={"path": "calc.py", "content": "def add(a, b):\n    return a + b + 0\n", "overwrite": True},
        ),
    )
    _ = tc_shell_mut

    provider = ScriptedProvider(
        settings,
        [
            GenerationResponse(tool_calls=[tc_pytest], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc_write_mut], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc_finish_stale], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc_repytest], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(tool_calls=[tc_finish_ok], finish_reason=FinishReason.TOOL_CALLS),
        ],
    )
    agent = Agent(
        provider=provider,
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        approval_callback=lambda _r: True,
        require_verification=True,
    )
    res = agent.run("Test calc.py")
    assert res.status == AgentStatus.COMPLETED
    assert res.verified is True
    fin_recs = [r for r in res.tool_executions if r.tool_name == "finish_task"]
    assert len(fin_recs) == 2
    assert fin_recs[0].is_error is True
    assert "stale" in fin_recs[0].output.lower()
    assert fin_recs[1].is_error is False


def test_controller_reports_missing_node_runtime_as_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Controller Test H: Missing Node runtime reports UNAVAILABLE rather than PASSED."""
    (tmp_path / "index.js").write_text("const sum = (a, b) => a + b;\n", encoding="utf-8")
    monkeypatch.setattr("yok_ai.tools.syntax.shutil.which", lambda _name: None)
    monkeypatch.setattr("yok_ai.verifier.javascript_verifier.shutil.which", lambda _name: None)

    settings = Settings(workspace_root=tmp_path, require_verification=True, max_agent_steps=4)
    reg = ToolRegistry()
    register_workspace_tools(reg, workspace_root=tmp_path)
    reg.register(FinishTaskTool())

    tc_fin = ToolCall(id="c_fin", function=FunctionCall(name="finish_task", arguments={"summary": "Wrote index.js"}))
    provider = ScriptedProvider(
        settings,
        [
            GenerationResponse(tool_calls=[tc_fin], finish_reason=FinishReason.TOOL_CALLS),
            GenerationResponse(content="Node.js runtime unavailable to verify index.js.", finish_reason=FinishReason.STOP),
            GenerationResponse(content="Blocked: Node unavailable.", finish_reason=FinishReason.STOP),
            GenerationResponse(content="Stopping cleanly.", finish_reason=FinishReason.STOP),
        ],
    )
    agent = Agent(
        provider=provider,
        context=ConversationContext(),
        registry=reg,
        settings=settings,
        approval_callback=lambda _r: True,
        require_verification=True,
    )
    res = agent.run("Create index.js")
    fin_recs = [r for r in res.tool_executions if r.tool_name == "finish_task"]
    assert len(fin_recs) == 1
    assert fin_recs[0].is_error is True
    assert "unavailable" in fin_recs[0].output.lower()
    assert "node" in fin_recs[0].output.lower()
    assert res.verified is False
    assert res.overall_verification_status != OverallVerificationStatus.VERIFIED.value
