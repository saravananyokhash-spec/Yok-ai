"""Technology-aware verification, freshness tracking, and evidence registry package."""

from yok_ai.verifier.detector import detect_project_technology
from yok_ai.verifier.evidence import (
    VerificationEvidenceRegistry,
    is_authoritative_verification_command,
)
from yok_ai.verifier.freshness import (
    EXCLUDED_DIRS,
    collect_scoped_fingerprints,
    diff_fingerprints,
    evaluate_evidence_freshness,
    is_relevant_project_file,
)
from yok_ai.verifier.javascript_verifier import (
    extract_runnable_node_test_script,
    inspect_package_json,
    is_node_available,
    run_javascript_syntax_verification,
)
from yok_ai.verifier.planner import build_verification_plan
from yok_ai.verifier.python_verifier import (
    classify_pytest_outcome,
    is_pytest_available,
    run_python_structure_validation,
)
from yok_ai.verifier.types import (
    CheckStatus,
    CheckType,
    CompletionRejectionReason,
    DetectionEvidence,
    EvidenceFreshness,
    OverallVerificationStatus,
    ProjectTechnology,
    TechnologyDetectionResult,
    VerificationCheck,
    VerificationEvaluation,
    VerificationEvidenceRecord,
    VerificationPlan,
)
from yok_ai.verifier.web_verifier import (
    detect_browser_runtime,
    is_external_or_virtual_url,
    run_optional_browser_verification,
    run_web_static_verification,
)

__all__ = [
    "CheckStatus",
    "CheckType",
    "CompletionRejectionReason",
    "DetectionEvidence",
    "EXCLUDED_DIRS",
    "EvidenceFreshness",
    "OverallVerificationStatus",
    "ProjectTechnology",
    "TechnologyDetectionResult",
    "VerificationCheck",
    "VerificationEvaluation",
    "VerificationEvidenceRecord",
    "VerificationEvidenceRegistry",
    "VerificationPlan",
    "build_verification_plan",
    "classify_pytest_outcome",
    "collect_scoped_fingerprints",
    "detect_browser_runtime",
    "detect_project_technology",
    "diff_fingerprints",
    "evaluate_evidence_freshness",
    "extract_runnable_node_test_script",
    "inspect_package_json",
    "is_authoritative_verification_command",
    "is_external_or_virtual_url",
    "is_node_available",
    "is_pytest_available",
    "is_relevant_project_file",
    "run_javascript_syntax_verification",
    "run_optional_browser_verification",
    "run_python_structure_validation",
    "run_web_static_verification",
]
