"""Core data models and taxonomies for technology-aware verification and evidence."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class ProjectTechnology(str, Enum):
    """Detected project technology stack within a workspace."""

    PYTHON = "python"
    JAVASCRIPT = "javascript"
    NODE = "node"
    WEB_STATIC = "web_static"
    MIXED = "mixed"
    EMPTY = "empty"
    UNKNOWN = "unknown"


class CheckType(str, Enum):
    """Category of verification check included in a VerificationPlan."""

    SYNTAX = "syntax"
    STRUCTURE = "structure"
    UNIT_TEST = "unit_test"
    EXECUTION = "execution"
    MANIFEST = "manifest"
    ASSET_INTEGRITY = "asset_integrity"
    STATIC_ANALYSIS = "static_analysis"
    BROWSER = "browser"


class CheckStatus(str, Enum):
    """Execution result status for an individual verification check or evidence item."""

    PASSED = "passed"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"
    SKIPPED = "skipped"
    STALE = "stale"
    NOT_RUN = "not_run"


class OverallVerificationStatus(str, Enum):
    """Overall verification state across planned checks and collected evidence."""

    VERIFIED = "verified"
    FAILED = "failed"
    PARTIALLY_VERIFIED = "partially_verified"
    UNVERIFIED = "unverified"
    NOT_APPLICABLE = "not_applicable"


class EvidenceFreshness(str, Enum):
    """Freshness state of verification evidence relative to current workspace inputs."""

    FRESH = "fresh"
    STALE = "stale"
    UNTRACKED = "untracked"
    INCOMPLETE_SCOPE = "incomplete_scope"


class CompletionRejectionReason(str, Enum):
    """Structured actionable reason codes when completion is rejected."""

    MISSING_REQUIRED_DELIVERABLE = "missing_required_deliverable"
    REQUIRED_VERIFICATION_NOT_EXECUTED = "required_verification_not_executed"
    VERIFICATION_FAILED = "verification_failed"
    VERIFICATION_EVIDENCE_STALE = "verification_evidence_stale"
    VERIFICATION_UNAVAILABLE = "verification_unavailable"
    UNRESOLVED_EXECUTION_ERROR = "unresolved_execution_error"
    AUTHORIZATION_REQUIRED = "authorization_required"


class DetectionEvidence(BaseModel):
    """Concrete observed workspace files and manifests supporting stack classification."""

    model_config = ConfigDict(extra="forbid")

    python_files: List[str] = Field(default_factory=list)
    python_test_files: List[str] = Field(default_factory=list)
    js_files: List[str] = Field(default_factory=list)
    js_test_files: List[str] = Field(default_factory=list)
    html_files: List[str] = Field(default_factory=list)
    css_files: List[str] = Field(default_factory=list)
    manifest_files: List[str] = Field(default_factory=list)
    other_files: List[str] = Field(default_factory=list)
    excluded_paths_count: int = Field(default=0, ge=0)
    reparse_skipped: List[str] = Field(default_factory=list)
    scan_truncated: bool = Field(default=False)
    notes: List[str] = Field(default_factory=list)


class TechnologyDetectionResult(BaseModel):
    """Structured output of bounded, security-safe project technology detection."""

    model_config = ConfigDict(extra="forbid")

    workspace_root: str
    technology: ProjectTechnology
    detected_technologies: List[ProjectTechnology] = Field(default_factory=list)
    evidence: DetectionEvidence = Field(default_factory=DetectionEvidence)
    has_pyproject: bool = Field(default=False)
    has_requirements: bool = Field(default=False)
    has_pytest_config: bool = Field(default=False)
    has_package_json: bool = Field(default=False)
    package_json_data: Optional[Dict[str, Any]] = Field(default=None)
    is_complete_scan: bool = Field(default=True)


class VerificationCheck(BaseModel):
    """Single stack-appropriate verification check in a VerificationPlan."""

    model_config = ConfigDict(extra="forbid")

    check_id: str = Field(..., min_length=1)
    technology: ProjectTechnology
    check_type: CheckType
    description: str = Field(..., min_length=1)
    relevant_files: List[str] = Field(default_factory=list)
    required: bool = Field(default=True)
    command: Optional[str] = Field(default=None)
    cwd: str = Field(default=".")
    timeout: float = Field(default=30.0, gt=0)
    requires_authorization: bool = Field(default=False)
    expected_evidence_type: str = Field(..., min_length=1)
    advisory_only: bool = Field(default=False)


class VerificationPlan(BaseModel):
    """Stack-appropriate plan of verification checks for the active task/workspace."""

    model_config = ConfigDict(extra="forbid")

    technology: ProjectTechnology
    detected_technologies: List[ProjectTechnology] = Field(default_factory=list)
    checks: List[VerificationCheck] = Field(default_factory=list)
    relevant_scope_files: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class VerificationEvidenceRecord(BaseModel):
    """Authoritative, controller-owned record of an executed or evaluated verification check."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(..., min_length=1)
    check_id: Optional[str] = Field(default=None)
    technology: ProjectTechnology
    verification_scope: str = Field(..., min_length=1)
    command: Optional[str] = Field(default=None)
    cwd: Optional[str] = Field(default=None)
    execution_id: Optional[str] = Field(default=None)
    exit_code: Optional[int] = Field(default=None)
    output_excerpt: str = Field(default="")
    output_ref: Optional[str] = Field(default=None)
    started_at: str = Field(default_factory=_utc_now_iso)
    completed_at: str = Field(default_factory=_utc_now_iso)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    status: CheckStatus
    workspace_fingerprint: Dict[str, str] = Field(default_factory=dict)
    fingerprint_complete: bool = Field(default=True)
    approval_decision: Optional[str] = Field(default=None)
    freshness: EvidenceFreshness = Field(default=EvidenceFreshness.FRESH)
    stale_reason: Optional[str] = Field(default=None)
    origin: str = Field(default="controller", description="'controller' or 'tool_engine'")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_fresh_pass(self) -> bool:
        """Return True iff the check passed AND remains fresh relative to current files."""
        return (
            self.status == CheckStatus.PASSED
            and self.freshness == EvidenceFreshness.FRESH
        )


class VerificationEvaluation(BaseModel):
    """Comprehensive verification verdict produced by the controller before completion."""

    model_config = ConfigDict(extra="forbid")

    overall_status: OverallVerificationStatus
    is_sufficient_for_completion: bool
    independently_verified: bool
    technology: ProjectTechnology
    verification_mode: str
    verification_scope: str
    required_checks: int = Field(default=0, ge=0)
    executed_checks: int = Field(default=0, ge=0)
    passed_checks: int = Field(default=0, ge=0)
    failed_checks: int = Field(default=0, ge=0)
    skipped_or_unavailable_checks: int = Field(default=0, ge=0)
    stale_evidence_count: int = Field(default=0, ge=0)
    rejection_category: Optional[CompletionRejectionReason] = Field(default=None)
    rejection_message: str = Field(default="")
    summary: str = Field(default="")
    warnings: List[str] = Field(default_factory=list)
    missing_checks: List[str] = Field(default_factory=list)
    failed_check_details: List[str] = Field(default_factory=list)
    stale_check_details: List[str] = Field(default_factory=list)
    unavailable_check_details: List[str] = Field(default_factory=list)
