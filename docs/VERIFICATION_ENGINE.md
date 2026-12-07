# YOK AI — Technology-Aware Verification Engine (`src/yok_ai/verifier/`)

Phase 5 introduces a modular, controller-owned verification engine shared across single-model (`qwen2.5:3b`) and dual-model (`qwen3:4b` -> `qwen2.5-coder:7b`) execution modes.

---

## 1. Architecture & Modules

| Module | Purpose |
| :--- | :--- |
| [`types.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/types.py) | Typed models & enums (`ProjectTechnology`, `CheckType`, `CheckStatus`, `OverallVerificationStatus`, `EvidenceFreshness`, `CompletionRejectionReason`, `VerificationCheck`, `VerificationPlan`, `VerificationEvidenceRecord`, `VerificationEvaluation`). |
| [`detector.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/detector.py) | Safe workspace technology detection (`detect_project_technology`) classifying `python`, `javascript`, `node`, `web_static`, `mixed`, `empty`, and `unknown`. |
| [`python_verifier.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/python_verifier.py) | Integrates [`validator.py`](file:///D:/YOK%20AI/src/yok_ai/validator.py) (`validate_project`), checks `pytest` availability, and classifies exit codes `0..5` truthfully. |
| [`javascript_verifier.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/javascript_verifier.py) | Inspects `package.json` (`inspect_package_json`, `extract_runnable_node_test_script`), probes `node`, and runs pre-commit syntax validation via `node --check`. |
| [`web_verifier.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/web_verifier.py) | Uses stdlib `html.parser.HTMLParser` (`run_web_static_verification`) to check HTML documents, local `<script src>` / `<link href>` targets, external URL tolerance, inline script syntax, and JS-to-HTML static diagnostics; includes bounded optional browser runtime adapter (`run_optional_browser_verification`). |
| [`planner.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/planner.py) | Builds stack-specific `VerificationPlan` via `build_verification_plan`. |
| [`freshness.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/freshness.py) | Computes bounded SHA-256 fingerprints (`collect_scoped_fingerprints`) and compares post-verification file hashes (`evaluate_evidence_freshness`). |
| [`evidence.py`](file:///D:/YOK%20AI/src/yok_ai/verifier/evidence.py) | Controller-owned `VerificationEvidenceRegistry` storing verified check/tool records and evaluating final completion gating (`evaluate_completion`). |

---

## 2. Technology Classification Rules

`detect_project_technology(workspace_root)` walks directories using `os.scandir` while:
1. Skipping cache/environment directories (`.venv`, `venv`, `node_modules`, `.git`, `.yok_ai`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`, `.eggs`, `dist`, `build`, `coverage`, `.next`, `.nuxt`) and `.coverage` / `.pyc` artifacts.
2. Never traversing symlinks or Windows NTFS reparse junctions (`is_reparse_point`), recording skipped paths in `evidence.reparse_skipped`.
3. Bounding scans cleanly (`max_files=2000` default) and recording `scan_truncated` / `is_complete_scan`.
4. Distinguishing:
   - **`python`:** `.py` files, `pyproject.toml`, `requirements*.txt`, `setup.py`, `setup.cfg`, `pytest.ini`, `tox.ini`, or `conftest.py`.
   - **`web_static`:** HTML/CSS websites (plus optional client-side JS when `package.json` does not indicate a standalone Node runtime).
   - **`node`:** `package.json` + `.js`/`.mjs`/`.cjs` without static web HTML pages.
   - **`javascript`:** `.js`/`.mjs`/`.cjs` without `package.json` or HTML.
   - **`mixed`:** Multiple independent executable/web stacks coexisting (e.g., Python API + HTML/JS UI).
   - **`empty`:** Empty directory or containing only excluded/unsafe-skipped directories.
   - **`unknown`:** Only non-code deliverables (e.g., `.txt`, `.md`).

---

## 3. Stack-Specific Planning & Non-Python `pytest` Prevention

- **Python (`python` / `mixed`):** Always runs `py_structure_ast` via existing `validate_project()`. If test files or explicit testing intent exist, requires `py_pytest`; for script-only workspaces without tests, requires passing `py_execution`. Pytest exit code `5` (`no tests collected`) and missing `pytest` (`UNAVAILABLE`) are never reported as `PASSED`.
- **Static Web (`web_static`):** Never plans or demands `pytest`. Runs `web_html_assets` (`HTMLParser` local asset resolution, external HTTP/HTTPS/`data:`/`mailto:` tolerance, syntax validation, and static DOM/ID warnings) and `web_js_syntax` (`node --check`), plus optional `web_browser_runtime` (`required=False`, `advisory_only=True`). Without a browser runner, verified static websites report `PARTIALLY_VERIFIED` cleanly (`scope="static_html_css_js (browser runtime unavailable)"`) and never fabricate browser DOM execution claims.
- **Node / JavaScript (`node` / `javascript`):** Never plans or demands `pytest`. Validates `.js`/`.mjs`/`.cjs` syntax via `node --check` (reporting `UNAVAILABLE` if `node` is missing — never `PASSED`), validates `package.json` structure cleanly, and ignores npm's default placeholder `"echo \"Error: no test specified\" && exit 1"`.
