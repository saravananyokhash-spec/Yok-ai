# YOK AI — Verification Evidence, Freshness & Completion Gating

Phase 5 moves completion verification authority exclusively into the controller ([`controller.py`](file:///D:/YOK%20AI/src/yok_ai/agent/controller.py) + [`VerificationEvidenceRegistry`](file:///D:/YOK%20AI/src/yok_ai/verifier/evidence.py)), eliminating the Phase 4 defect where models had to duplicate `verification_evidence` arguments inside `finish_task`.

---

## 1. Controller-Owned Evidence (`VerificationEvidenceRegistry`)

Every verification check or `run_command` execution observed during a task run is recorded directly by the controller and tool engine as a `VerificationEvidenceRecord`:
- **`origin="controller"`:** In-process static checks (`py_structure_ast`, `web_html_assets`, `web_js_syntax`/`js_syntax`, `node_manifest`, optional `web_browser_runtime`).
- **`origin="tool_engine"`:** Shell executions (`run_command`) annotated with classified exit code (`classify_pytest_outcome` for `pytest` invocations, separating `0` passed, `1` failed, `2..4` error, and `5` no tests collected), command string, `tool_call_id`, approval decision, bounded workspace SHA-256 fingerprint, and timestamps.

### Eliminating Duplicate `finish_task` Failures
- `FinishTaskArgs.verification_evidence` remains optional (`Optional[str] = None`) for backward compatibility.
- When `finish_task` is called **without** `verification_evidence`, the controller inspects `VerificationEvidenceRegistry`. If required fresh passing checks exist, completion succeeds cleanly (`VERIFIED`, `independently_verified=True`).
- If `finish_task` supplies a self-reported `verification_evidence` claim without actual passing runtime evidence, completion is still **rejected** (`REQUIRED_VERIFICATION_NOT_EXECUTED`).

---

## 2. Bounded SHA-256 Freshness & Invalidation

Before each execution check and immediately upon `finish_task`, the controller computes SHA-256 hashes (`collect_scoped_fingerprints`) over relevant project files (ignoring `.git`, `.venv`, `node_modules`, `__pycache__`, `.pytest_cache`, `.yok_ai`, build caches, and reparse points), capped at `max_fingerprint_files` (`500`) and `max_fingerprint_bytes` (`2 MiB`).

Verification evidence becomes **`STALE`** whenever:
- Any hashed project file's SHA-256 digest changes (via `write_file`, `edit_file`, `run_command` shell side effects, or external modification).
- A relevant workspace file is added or deleted inside scope.
- Bounded fingerprint limits are exceeded (`INCOMPLETE_SCOPE`).

Caches alone (`.pytest_cache`, `__pycache__`) do **not** invalidate fresh verification evidence.

---

## 3. Verification Modes (`--verify` vs `--no-verify`) & `OverallVerificationStatus`

| Status | Meaning | `AgentResult.verified` |
| :--- | :--- | :--- |
| `verified` | All required checks executed, passed, and remain hash-fresh under `--verify`. | `True` |
| `partially_verified` | All required static/syntax checks passed & fresh under `--verify`, while an optional/runtime layer (e.g., headless browser runtime) was unavailable or not authorized. | `False` |
| `unverified` | Verification disabled (`--no-verify`), authorization blocked without runtime verification, or required runtime/check incomplete. | `False` |
| `failed` | Static AST/asset check or latest verification command failed with non-zero exit code. | `False` |
| `not_applicable` | Non-code deliverable workspace (`unknown`) with no applicable automated tests, or empty unverified workspace rejected cleanly. | `False` |

Under `--no-verify` (`require_verification=False`):
- `AgentResult.verified` is strictly `False` (`overall_verification_status="unverified"` when accepted).
- Unresolved static syntax/asset errors or non-zero failing commands are **never masked** — they still reject completion as `FAILED` until resolved.
