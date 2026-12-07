"""Controller-owned verification evidence registry, staleness invalidation, and completion gating."""

from pathlib import Path
import re
import shlex
from typing import Any, Dict, List, Optional, Tuple
import uuid

from pydantic import BaseModel, ConfigDict, Field

from yok_ai.verifier.freshness import collect_scoped_fingerprints, evaluate_evidence_freshness
from yok_ai.verifier.python_verifier import classify_pytest_outcome
from yok_ai.verifier.types import (
    CheckStatus,
    CompletionRejectionReason,
    EvidenceFreshness,
    OverallVerificationStatus,
    ProjectTechnology,
    VerificationCheck,
    VerificationEvaluation,
    VerificationEvidenceRecord,
    VerificationPlan,
)

_FAKE_PASS_CLAIM_RE = re.compile(
    r"\b(?:passed|exit\s*code\s*:?\s*0|100%|all\s+\d+\s+tests?\s+pass)\b",
    re.IGNORECASE,
)
_INFORMATIONAL_BINS: frozenset[str] = frozenset(
    {
        "echo",
        "dir",
        "ls",
        "type",
        "cat",
        "head",
        "tail",
        "where",
        "which",
        "pwd",
        "cd",
        "whoami",
        "hostname",
        "find",
        "findstr",
        "grep",
    }
)


def is_authoritative_verification_command(command: Optional[str]) -> bool:
    """Return True if a command is an active verification/execution command rather than informational."""
    if not command or not isinstance(command, str):
        return False
    cmd = command.strip()
    if not cmd:
        return False
    try:
        tokens = shlex.split(cmd, posix=False)
    except Exception:
        tokens = cmd.split()
    if not tokens:
        return False

    first = tokens[0].lower().replace('"', "").replace("'", "")
    if first.endswith(".exe"):
        first = first[:-4]
    first_base = Path(first).name

    if first_base in _INFORMATIONAL_BINS:
        return False
    if first_base in ("python", "python3", "py"):
        args = [t.lower() for t in tokens[1:]]
        if not args or any(a in ("--version", "-v", "-h", "--help") for a in args):
            return False
        return True
    if first_base in ("pytest", "unittest", "tox", "nox", "coverage", "node", "npm", "npx", "cargo", "go", "ruby", "dotnet"):
        if first_base in ("node", "npm") and any(a in ("--version", "-v") for a in tokens[1:]):
            return False
        return True
    if "test" in first_base or first_base.endswith(".py") or first_base.endswith(".js"):
        return True
    return False


def _command_matches_python_test(command: Optional[str]) -> bool:
    if not command:
        return False
    low = command.lower()
    return "pytest" in low or "unittest" in low


def _command_matches_node_test(command: Optional[str]) -> bool:
    if not command:
        return False
    low = command.lower()
    return (
        "npm test" in low
        or "npm run test" in low
        or "node --test" in low
        or "jest" in low
        or "vitest" in low
        or "mocha" in low
    )


class VerificationEvidenceRegistry(BaseModel):
    """Controller-owned registry tracking trusted verification evidence and freshness."""

    model_config = ConfigDict(extra="forbid")

    records: List[VerificationEvidenceRecord] = Field(default_factory=list)

    def add_record(self, record: VerificationEvidenceRecord) -> VerificationEvidenceRecord:
        """Append a controller/tool-originated VerificationEvidenceRecord cleanly."""
        if record.origin not in {"controller", "tool_engine"}:
            raise ValueError(
                f"Evidence origin must be 'controller' or 'tool_engine', got {record.origin!r}."
            )
        self.records.append(record)
        return record

    def record_check_result(
        self,
        *,
        check: VerificationCheck,
        status: CheckStatus,
        output_excerpt: str,
        workspace_fingerprint: Dict[str, str],
        fingerprint_complete: bool = True,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        duration_seconds: float = 0.0,
        execution_id: Optional[str] = None,
        exit_code: Optional[int] = None,
        approval_decision: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> VerificationEvidenceRecord:
        """Record an internally executed static/structural/browser check."""
        from yok_ai.verifier.types import _utc_now_iso

        now_iso = _utc_now_iso()
        rec = VerificationEvidenceRecord(
            evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
            check_id=check.check_id,
            technology=check.technology,
            verification_scope=check.check_type.value,
            command=check.command,
            cwd=check.cwd,
            execution_id=execution_id or check.check_id,
            exit_code=exit_code,
            output_excerpt=(output_excerpt or "")[:600],
            started_at=started_at or now_iso,
            completed_at=completed_at or now_iso,
            duration_seconds=max(0.0, float(duration_seconds)),
            status=status,
            workspace_fingerprint=dict(workspace_fingerprint),
            fingerprint_complete=fingerprint_complete,
            approval_decision=approval_decision,
            freshness=(
                EvidenceFreshness.FRESH
                if fingerprint_complete
                else EvidenceFreshness.INCOMPLETE_SCOPE
            ),
            origin="controller",
            metadata=dict(metadata or {}),
        )
        return self.add_record(rec)

    def record_command_execution(
        self,
        *,
        command: str,
        cwd: Optional[str],
        tool_call_id: Optional[str],
        is_error: bool,
        exit_code: Optional[int],
        output: str,
        duration_seconds: float,
        approval_decision: Optional[str],
        workspace_fingerprint: Dict[str, str],
        fingerprint_complete: bool,
        technology: ProjectTechnology,
        is_pytest_hint: bool = False,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> Optional[VerificationEvidenceRecord]:
        """Convert an actual tool-engine run_command observation into evidence.

        Informational commands (e.g. 'echo done', 'dir') are ignored so they can never
        substitute for or mask real verification. Failed commands ALWAYS record FAILED.
        """
        if not is_authoritative_verification_command(command):
            return None

        from yok_ai.verifier.types import _utc_now_iso

        now_iso = _utc_now_iso()
        is_pytest = is_pytest_hint or _command_matches_python_test(command)
        is_node_test = _command_matches_node_test(command)
        meta: Dict[str, Any] = {}

        if is_error:
            if is_pytest and (
                "no module named pytest" in (output or "").lower()
                or "not recognized" in (output or "").lower()
            ):
                status = CheckStatus.UNAVAILABLE
                meta["pytest_category"] = "pytest_unavailable"
            elif "not recognized" in (output or "").lower() or "executable not found" in (output or "").lower():
                status = CheckStatus.UNAVAILABLE
            else:
                status = CheckStatus.FAILED
        elif is_pytest and exit_code is not None:
            status, py_cat, _ = classify_pytest_outcome(exit_code, output)
            meta["pytest_category"] = py_cat
        elif exit_code == 0:
            if "node --check" in command.lower() or "npm run" in command.lower():
                status = CheckStatus.PASSED
            elif "pytest" in (output or "").lower() and "collected 0 items" in (output or "").lower():
                status = CheckStatus.FAILED
                meta["pytest_category"] = "no_tests_collected"
            else:
                status = CheckStatus.PASSED
        elif exit_code is not None and exit_code != 0:
            status = CheckStatus.FAILED
        else:
            # exit_code is None (e.g. lightweight unit test doubles returning "executed: pytest")
            low_out = (output or "").lower()
            if "(command failed)" in low_out or "failed" in low_out or "error" in low_out:
                status = CheckStatus.FAILED
            else:
                status = CheckStatus.PASSED

        scope = (
            "unit_test"
            if (is_pytest or is_node_test)
            else ("syntax" if "node --check" in command.lower() else "execution")
        )
        check_id: Optional[str] = None
        if is_pytest:
            check_id = "py_pytest"
        elif is_node_test:
            check_id = "node_test_script"
        elif technology == ProjectTechnology.PYTHON:
            check_id = "py_execution"

        rec = VerificationEvidenceRecord(
            evidence_id=f"ev_{uuid.uuid4().hex[:12]}",
            check_id=check_id,
            technology=technology,
            verification_scope=scope,
            command=command,
            cwd=cwd or ".",
            execution_id=tool_call_id,
            exit_code=exit_code,
            output_excerpt=(output or "")[:600],
            started_at=started_at or now_iso,
            completed_at=completed_at or now_iso,
            duration_seconds=max(0.0, float(duration_seconds)),
            status=status,
            workspace_fingerprint=dict(workspace_fingerprint),
            fingerprint_complete=fingerprint_complete,
            approval_decision=approval_decision,
            freshness=(
                EvidenceFreshness.FRESH
                if (fingerprint_complete and status == CheckStatus.PASSED)
                else (
                    EvidenceFreshness.INCOMPLETE_SCOPE
                    if not fingerprint_complete
                    else EvidenceFreshness.FRESH
                )
            ),
            origin="tool_engine",
            metadata=meta,
        )
        return self.add_record(rec)

    def refresh_freshness(
        self,
        workspace_root: Optional[Path],
        *,
        technology: Optional[ProjectTechnology] = None,
        scoped_paths: Optional[List[str]] = None,
        max_files: int = 500,
        max_file_bytes: int = 2 * 1024 * 1024,
    ) -> Tuple[Dict[str, str], bool]:
        """Recompute current bounded fingerprints and update freshness of all PASSED evidence."""
        if workspace_root is None:
            return {}, True

        current_fp, current_complete, _ = collect_scoped_fingerprints(
            workspace_root,
            scoped_paths=scoped_paths,
            technology=technology,
            max_files=max_files,
            max_file_bytes=max_file_bytes,
        )
        for rec in self.records:
            if rec.status != CheckStatus.PASSED:
                continue
            freshness, reason = evaluate_evidence_freshness(
                rec, current_fp, current_complete
            )
            rec.freshness = freshness
            rec.stale_reason = reason
            if freshness == EvidenceFreshness.STALE:
                rec.status = CheckStatus.STALE
        return current_fp, current_complete

    def invalidate_matching(self, reason: str) -> int:
        """Mark all currently PASSED+FRESH records stale cleanly after a known mutation."""
        count = 0
        for rec in self.records:
            if rec.status == CheckStatus.PASSED:
                rec.status = CheckStatus.STALE
                rec.freshness = EvidenceFreshness.STALE
                rec.stale_reason = reason
                count += 1
        return count

    def latest_for_check(self, check_id: str) -> Optional[VerificationEvidenceRecord]:
        """Return the most recent evidence record matching check_id."""
        for rec in reversed(self.records):
            if rec.check_id == check_id:
                return rec
        return None

    def latest_command_record(self) -> Optional[VerificationEvidenceRecord]:
        """Return the most recent evidence record produced by run_command."""
        for rec in reversed(self.records):
            if rec.origin == "tool_engine":
                return rec
        return None

    def evaluate_completion(
        self,
        *,
        plan: VerificationPlan,
        require_verification: bool,
        model_evidence_text: Optional[str] = None,
        last_tool_error: Optional[Tuple[str, str]] = None,
        unresolved_command_failure: Optional[Tuple[str, Optional[int], str]] = None,
        expected_deliverables: Optional[List[str]] = None,
        workspace_root: Optional[Path] = None,
        approval_blocked_reason: Optional[str] = None,
    ) -> VerificationEvaluation:
        """Evaluate all verification evidence against the VerificationPlan and mode."""
        # 0. Check explicit deliverables on disk first if declared
        if workspace_root is not None and expected_deliverables:
            missing_deliv: List[str] = []
            for raw in expected_deliverables:
                rel = str(raw).replace("\\", "/").lstrip("./")
                if not rel:
                    continue
                if not (workspace_root / rel).exists():
                    missing_deliv.append(rel)
            if missing_deliv:
                return VerificationEvaluation(
                    overall_status=OverallVerificationStatus.FAILED,
                    is_sufficient_for_completion=False,
                    independently_verified=False,
                    technology=plan.technology,
                    verification_mode="verify" if require_verification else "no_verify",
                    verification_scope="deliverables",
                    rejection_category=CompletionRejectionReason.MISSING_REQUIRED_DELIVERABLE,
                    rejection_message=(
                        "Missing required deliverable(s) on disk: " + ", ".join(missing_deliv)
                    ),
                    summary="Required deliverables are missing.",
                    missing_checks=missing_deliv,
                )

        # 1. Preceding non-command tool error blocks completion
        if last_tool_error is not None:
            t_name, t_err = last_tool_error
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.FAILED,
                is_sufficient_for_completion=False,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify" if require_verification else "no_verify",
                verification_scope="tool_execution",
                rejection_category=CompletionRejectionReason.UNRESOLVED_EXECUTION_ERROR,
                rejection_message=(
                    f"Previous tool '{t_name}' failed with an unresolved error: {t_err[:200]}"
                ),
                summary="Previous tool error remains unresolved.",
            )

        required_checks = [c for c in plan.checks if c.required]
        optional_checks = [c for c in plan.checks if not c.required]

        passed_req = 0
        failed_details: List[str] = []
        stale_details: List[str] = []
        unavailable_details: List[str] = []
        missing_details: List[str] = []
        warnings: List[str] = []
        executed_count = 0
        skipped_unavail_count = 0

        for chk in plan.checks:
            rec = self.latest_for_check(chk.check_id)
            if rec is None:
                # For Python execution checks without dedicated check_id match, accept any fresh tool execution pass
                if chk.check_id == "py_execution":
                    for cand in reversed(self.records):
                        if cand.origin == "tool_engine" and cand.technology == ProjectTechnology.PYTHON:
                            rec = cand
                            break

            if rec is None:
                if chk.required:
                    missing_details.append(f"{chk.check_id}: {chk.description}")
                else:
                    skipped_unavail_count += 1
                continue

            executed_count += 1
            if rec.status == CheckStatus.PASSED and rec.freshness == EvidenceFreshness.FRESH:
                if chk.required:
                    passed_req += 1
                if isinstance(rec.metadata, dict):
                    warnings.extend(rec.metadata.get("warnings", []) or [])
            elif rec.status == CheckStatus.STALE or rec.freshness == EvidenceFreshness.STALE:
                reason = rec.stale_reason or "relevant files changed after verification"
                stale_details.append(f"{chk.check_id}: stale ({reason})")
            elif rec.status == CheckStatus.FAILED:
                failed_details.append(f"{chk.check_id}: {rec.output_excerpt or 'check failed'}")
            elif rec.status in (CheckStatus.UNAVAILABLE, CheckStatus.SKIPPED):
                skipped_unavail_count += 1
                unavailable_details.append(
                    f"{chk.check_id}: {rec.output_excerpt or rec.status.value}"
                )
            elif rec.freshness == EvidenceFreshness.INCOMPLETE_SCOPE:
                stale_details.append(
                    f"{chk.check_id}: workspace scope exceeded bounded fingerprint limits"
                )

        # Also inspect any failing command/record not bound cleanly to a plan check_id
        for rec in self.records:
            if rec.origin == "tool_engine":
                if rec.status == CheckStatus.FAILED and not any(
                    (rec.check_id or "cmd") in d for d in failed_details
                ):
                    # Check if a newer record for the same command/scope later passed
                    later_pass = any(
                        r is not rec
                        and self.records.index(r) > self.records.index(rec)
                        and r.status == CheckStatus.PASSED
                        and r.freshness == EvidenceFreshness.FRESH
                        and (r.check_id == rec.check_id or r.verification_scope == rec.verification_scope)
                        for r in self.records
                    )
                    if not later_pass:
                        failed_details.append(
                            f"Command failed with non-zero exit code ({rec.exit_code}) for verification command '{rec.command}': {rec.output_excerpt[:160]}"
                        )

        if unresolved_command_failure is not None:
            cmd_str, exit_code, snippet = unresolved_command_failure
            msg = (
                f"The last command execution failed with non-zero exit code ({exit_code}) "
                f"for verification command '{cmd_str}': {snippet[:200]}"
            )
            if msg not in failed_details:
                failed_details.insert(0, msg)

        passed_total = sum(
            1 for r in self.records if r.status == CheckStatus.PASSED and r.freshness == EvidenceFreshness.FRESH
        )
        # Deduplicate logical pass count per check_id if present
        unique_passed_ids = {
            r.check_id or r.evidence_id
            for r in self.records
            if r.status == CheckStatus.PASSED and r.freshness == EvidenceFreshness.FRESH
        }
        passed_count = len(unique_passed_ids)
        failed_count = len(failed_details)
        stale_count = len(stale_details)

        scope_label = _compute_scope_label(plan, optional_checks, unavailable_details)

        # --no-verify handling: explicitly unverified, but NEVER hides failed static/syntax or command checks!
        if not require_verification:
            if unresolved_command_failure is not None or failed_details:
                return VerificationEvaluation(
                    overall_status=OverallVerificationStatus.FAILED,
                    is_sufficient_for_completion=False,
                    independently_verified=False,
                    technology=plan.technology,
                    verification_mode="no_verify",
                    verification_scope=scope_label,
                    required_checks=len(required_checks),
                    executed_checks=executed_count,
                    passed_checks=passed_count,
                    failed_checks=failed_count,
                    skipped_or_unavailable_checks=skipped_unavail_count,
                    stale_evidence_count=stale_count,
                    rejection_category=CompletionRejectionReason.VERIFICATION_FAILED,
                    rejection_message=failed_details[0],
                    summary="Known verification or validation failure remains unresolved under --no-verify.",
                    warnings=warnings,
                    failed_check_details=failed_details,
                )

            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.UNVERIFIED,
                is_sufficient_for_completion=True,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="no_verify",
                verification_scope="disabled (--no-verify)",
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                summary="Completion criteria satisfied (verification skipped via --no-verify; completion is unverified).",
                warnings=warnings,
                failed_check_details=failed_details,
                stale_check_details=stale_details,
                unavailable_check_details=unavailable_details,
            )

        # --verify active from here onward:
        if approval_blocked_reason:
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.UNVERIFIED,
                is_sufficient_for_completion=False,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify",
                verification_scope=scope_label,
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                rejection_category=CompletionRejectionReason.AUTHORIZATION_REQUIRED,
                rejection_message=approval_blocked_reason,
                summary="Verification blocked by missing authorization.",
                warnings=warnings,
            )

        # Explicit check failures reject immediately
        if failed_details:
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.FAILED,
                is_sufficient_for_completion=False,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify",
                verification_scope=scope_label,
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                rejection_category=CompletionRejectionReason.VERIFICATION_FAILED,
                rejection_message="Verification check(s) failed:\n- " + "\n- ".join(failed_details[:5]),
                summary="Verification failed.",
                warnings=warnings,
                failed_check_details=failed_details,
                stale_check_details=stale_details,
                unavailable_check_details=unavailable_details,
            )

        # Stale evidence after latest file mutation rejects completion until re-verified
        if stale_details:
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.UNVERIFIED,
                is_sufficient_for_completion=False,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify",
                verification_scope=scope_label,
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                rejection_category=CompletionRejectionReason.VERIFICATION_EVIDENCE_STALE,
                rejection_message=(
                    "Prior verification evidence is stale because relevant project files changed after "
                    "verification ran:\n- " + "\n- ".join(stale_details[:5])
                    + "\nRe-run fresh verification before completing."
                ),
                summary="Verification evidence is stale.",
                warnings=warnings,
                stale_check_details=stale_details,
            )

        # Reject missing required checks
        if missing_details:
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.UNVERIFIED,
                is_sufficient_for_completion=False,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify",
                verification_scope=scope_label,
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                rejection_category=CompletionRejectionReason.REQUIRED_VERIFICATION_NOT_EXECUTED,
                rejection_message=(
                    "Required verification has not been executed:\n- "
                    + "\n- ".join(missing_details[:5])
                    + (
                        f"\n(Model claim '{model_evidence_text.strip()[:80]}' cannot replace actual verification execution.)"
                        if model_evidence_text and _FAKE_PASS_CLAIM_RE.search(model_evidence_text)
                        else ""
                    )
                ),
                summary="Mandatory verification not yet executed.",
                warnings=warnings,
                missing_checks=missing_details,
            )

        # Required check unavailable (e.g., node missing on JS task or pytest missing on Python test task)
        req_unavail = [
            d for chk in required_checks
            for d in unavailable_details
            if d.startswith(f"{chk.check_id}:")
        ]
        if req_unavail:
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.UNVERIFIED,
                is_sufficient_for_completion=False,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify",
                verification_scope=scope_label,
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                rejection_category=CompletionRejectionReason.VERIFICATION_UNAVAILABLE,
                rejection_message=(
                    "Mandatory verification runtime is unavailable:\n- "
                    + "\n- ".join(req_unavail[:5])
                ),
                summary="Required verification runtime unavailable.",
                warnings=warnings,
                unavailable_check_details=unavailable_details,
            )

        # When plan has no specific required checks (e.g., workspace_root is None unit test mock or EMPTY/UNKNOWN)
        if not required_checks:
            fresh_tool_pass = any(
                r.origin == "tool_engine" and r.is_fresh_pass for r in self.records
            )
            if plan.technology == ProjectTechnology.EMPTY and passed_total == 0:
                if not fresh_tool_pass:
                    return VerificationEvaluation(
                        overall_status=OverallVerificationStatus.NOT_APPLICABLE,
                        is_sufficient_for_completion=False,
                        independently_verified=False,
                        technology=plan.technology,
                        verification_mode="verify",
                        verification_scope="none",
                        rejection_category=CompletionRejectionReason.REQUIRED_VERIFICATION_NOT_EXECUTED,
                        rejection_message=(
                            "No verification command was executed. When verification is required, you must "
                            "execute tests or verification commands and confirm they pass before finishing."
                        ),
                        summary="No verification executed.",
                    )
            elif plan.technology == ProjectTechnology.UNKNOWN and not fresh_tool_pass:
                return VerificationEvaluation(
                    overall_status=OverallVerificationStatus.NOT_APPLICABLE,
                    is_sufficient_for_completion=True,
                    independently_verified=False,
                    technology=plan.technology,
                    verification_mode="verify",
                    verification_scope="non_executable_files",
                    summary="Workspace contains non-code deliverables; no automated test verification applicable.",
                )

        # Check optional unavailable checks (e.g., browser runtime on static website)
        if unavailable_details:
            return VerificationEvaluation(
                overall_status=OverallVerificationStatus.PARTIALLY_VERIFIED,
                is_sufficient_for_completion=True,
                independently_verified=False,
                technology=plan.technology,
                verification_mode="verify",
                verification_scope=scope_label,
                required_checks=len(required_checks),
                executed_checks=executed_count,
                passed_checks=passed_count,
                failed_checks=failed_count,
                skipped_or_unavailable_checks=skipped_unavail_count,
                stale_evidence_count=stale_count,
                summary=(
                    f"Partial verification passed ({passed_count} passed; "
                    f"{skipped_unavail_count} optional/runtime check(s) unavailable). Scope: {scope_label}."
                ),
                warnings=warnings,
                unavailable_check_details=unavailable_details,
            )

        return VerificationEvaluation(
            overall_status=OverallVerificationStatus.VERIFIED,
            is_sufficient_for_completion=True,
            independently_verified=True,
            technology=plan.technology,
            verification_mode="verify",
            verification_scope=scope_label,
            required_checks=len(required_checks),
            executed_checks=executed_count,
            passed_checks=passed_count,
            failed_checks=failed_count,
            skipped_or_unavailable_checks=skipped_unavail_count,
            stale_evidence_count=stale_count,
            summary=f"All {passed_count} required verification check(s) passed and remain fresh ({scope_label}).",
            warnings=warnings,
        )


def _compute_scope_label(
    plan: VerificationPlan,
    optional_checks: List[VerificationCheck],
    unavailable_details: List[str],
) -> str:
    if plan.technology == ProjectTechnology.WEB_STATIC:
        if any("web_browser_runtime" in d and "authorization" in d.lower() for d in unavailable_details):
            return "static_html_css_js (browser check not authorized)"
        if any("web_browser_runtime" in d for d in unavailable_details):
            return "static_html_css_js (browser runtime unavailable)"
        if optional_checks:
            return "static_html_css_js_and_browser"
        return "static_html_css_js"
    if plan.technology == ProjectTechnology.PYTHON:
        ids = {c.check_id for c in plan.checks}
        if "py_pytest" in ids:
            return "python_ast_and_pytest"
        return "python_ast_and_execution"
    if plan.technology in (ProjectTechnology.NODE, ProjectTechnology.JAVASCRIPT):
        ids = {c.check_id for c in plan.checks}
        if "node_test_script" in ids or "js_tests" in ids:
            return "javascript_syntax_and_tests"
        return "javascript_syntax"
    if plan.technology == ProjectTechnology.MIXED:
        return "mixed (" + ", ".join(t.value for t in plan.detected_technologies) + ")"
    return plan.technology.value
