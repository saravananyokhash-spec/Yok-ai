"""Versioned atomic checkpoint persistence, privacy checks, and resume validation."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlunparse
import uuid

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.planner import TaskPlan
from yok_ai.agent.recovery import RecoveryBudgetTracker
from yok_ai.agent.stagnation import StagnationDetector
from yok_ai.exceptions import CheckpointError, ContextError, WorkspaceSecurityError
from yok_ai.tools.security import WorkspacePathValidator, is_reparse_point
from yok_ai.verifier.types import VerificationEvidenceRecord, VerificationPlan

CHECKPOINT_SCHEMA_VERSION = 1
DEFAULT_CHECKPOINT_DIR = ".yok_ai"
CHECKPOINT_FILENAME = "checkpoint.json"
DEFAULT_MAX_CHECKPOINT_BYTES = 2 * 1024 * 1024

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer_token", re.compile(r"\bAuthorization\s*:\s*Bearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE)),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("api_secret_key", re.compile(r"\bsk-(?:live|test|proj-)?[A-Za-z0-9_\-]{20,}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ("url_credentials", re.compile(r"https?://[^\s:/@]+:[^\s/@]+@[^\s]+", re.IGNORECASE)),
    (
        "sensitive_env_assignment",
        re.compile(
            r"\b(?:API_KEY|AUTH_TOKEN|ACCESS_TOKEN|SECRET_KEY|PASSWORD|OPENAI_API_KEY|HF_TOKEN)\s*=\s*['\"]?[A-Za-z0-9._\-/+=]{12,}",
            re.IGNORECASE,
        ),
    ),
)

_SENSITIVE_URL_QUERY_RE = re.compile(
    r"(?:token|api_key|apikey|secret|password|auth|key)=",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_provider_url(url: str) -> str:
    """Strip embedded userinfo credentials from provider URL and reject secret-bearing query params."""
    if not url or not isinstance(url, str):
        return "http://localhost:11434"
    parsed = urlparse(url.strip())
    if parsed.query and _SENSITIVE_URL_QUERY_RE.search(parsed.query):
        raise CheckpointError(
            "Provider base URL contains sensitive credential query parameters and cannot be persisted."
        )
    hostname = parsed.hostname or ""
    netloc = hostname
    if parsed.port is not None:
        netloc = f"{hostname}:{parsed.port}"
    sanitized = urlunparse((parsed.scheme, netloc, parsed.path, "", parsed.query, ""))
    return sanitized or url


def detect_sensitive_secrets(obj: Any) -> Optional[str]:
    """Scan serialized structures conservatively for secret/credential material without mutating values."""
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=True, default=str)
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            return label
    return None


class CheckpointProviderConfig(BaseModel):
    """Non-secret provider configuration captured in a checkpoint."""

    model_config = ConfigDict(extra="forbid")

    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    request_timeout: float = 120.0
    num_ctx: int = 8192
    temperature: float = 0.1
    max_tokens: int = 4096
    planner_temperature: float = 0.0
    coder_temperature: Optional[float] = None
    planner_max_tokens: int = 1536
    coder_max_tokens: Optional[int] = None
    planner_timeout: Optional[float] = None
    planner_thinking: Optional[bool] = False
    coder_thinking: Optional[bool] = None
    single_thinking: Optional[bool] = None
    model_thinking: Dict[str, bool] = Field(default_factory=dict)


class CheckpointExecutionConfig(BaseModel):
    """Execution parameters persisted with the checkpoint."""

    model_config = ConfigDict(extra="forbid")

    max_agent_steps: int = Field(default=10, ge=1)
    shell_timeout: float = Field(default=30.0, gt=0)
    require_verification: bool = True
    enable_finish_tool: bool = True
    enable_syntax_validation: bool = True
    syntax_validation_timeout: float = 10.0
    max_search_results: int = 50
    max_consecutive_text_replies: int = 2
    max_finish_rejections: int = 3
    max_tool_output_chars: int = 10000


class CheckpointPendingOperation(BaseModel):
    """Sanitized descriptor of an awaiting-approval, denied, or interrupted tool call."""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(
        ...,
        description="'awaiting_approval', 'uncertain_interrupted', 'denied_by_user', or 'policy_denied'",
    )
    tool_call_id: Optional[str] = None
    tool_name: str = Field(..., min_length=1)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    step: int = Field(..., ge=1)
    risk_class: Optional[str] = None
    rule_id: Optional[str] = None
    is_mutating: bool = False
    before_fingerprint: Optional[Dict[str, Any]] = None
    reason: str = ""


class TaskCheckpoint(BaseModel):
    """Strict versioned schema persisted at <workspace>/.yok_ai/checkpoint.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=CHECKPOINT_SCHEMA_VERSION)
    run_id: str = Field(..., min_length=1)
    original_task: str = Field(..., min_length=1)
    workspace_root: str = Field(..., min_length=1)
    architecture: str = Field(..., description="'single_model' or 'dual_model'")
    model_name: str = Field(..., min_length=1)
    planner_model: Optional[str] = None
    coder_model: Optional[str] = None
    provider_config: CheckpointProviderConfig = Field(default_factory=CheckpointProviderConfig)
    execution_config: CheckpointExecutionConfig = Field(default_factory=CheckpointExecutionConfig)
    task_plan: Optional[Dict[str, Any]] = None
    context: Optional[Dict[str, Any]] = None
    tool_executions: List[Dict[str, Any]] = Field(default_factory=list)
    current_step: int = Field(default=0, ge=0)
    total_model_invocations: int = Field(default=0, ge=0)
    max_model_invocations: int = Field(default=18, ge=0)
    model_invocations: List[Dict[str, Any]] = Field(default_factory=list)
    finish_rejections: int = Field(default=0, ge=0)
    consecutive_text_replies: int = Field(default=0, ge=0)
    recovery_tracker_state: Dict[str, Any] = Field(default_factory=dict)
    recovery_events: List[Dict[str, Any]] = Field(default_factory=list)
    stagnation_state: Dict[str, Any] = Field(default_factory=dict)
    metrics_state: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Serialized Phase 6 TelemetryCollector state enabling exact cross-session metrics without double-counting",
    )
    workspace_fingerprints: Dict[str, str] = Field(default_factory=dict)
    fingerprint_complete: bool = True
    verification_plan: Optional[Dict[str, Any]] = None
    verification_evidence: Optional[Dict[str, Any]] = None
    pending_operation: Optional[CheckpointPendingOperation] = None
    terminal_status: str = Field(default="in_progress")
    terminal_reason: Optional[str] = None
    is_resumable: bool = True
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class CheckpointManager:
    """Path-safe atomic checkpoint reader, writer, validator, and lifecycle manager."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
        max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
    ) -> None:
        self.validator = WorkspacePathValidator(workspace_root)
        self.workspace_root = self.validator.workspace_root
        self.checkpoint_dir_rel = self._validate_rel_dir(checkpoint_dir)
        self.max_bytes = max(1024, int(max_bytes))

    def _validate_rel_dir(self, checkpoint_dir: str) -> str:
        raw = (checkpoint_dir or DEFAULT_CHECKPOINT_DIR).strip()
        if not raw:
            raise CheckpointError("Checkpoint directory name cannot be empty.")
        resolved = self.validator.validate_path(raw, must_exist=False)
        if resolved == self.workspace_root:
            raise CheckpointError("Checkpoint directory cannot be identical to workspace root.")
        if resolved.exists() and not resolved.is_dir():
            raise CheckpointError(
                f"Checkpoint directory path '{raw}' exists and is not a directory."
            )
        if is_reparse_point(resolved):
            raise WorkspaceSecurityError(
                f"Security Violation: Checkpoint directory '{raw}' is an unsafe symlink or junction."
            )
        return raw.replace("\\", "/").strip("/")

    @property
    def checkpoint_dir_path(self) -> Path:
        """Return validated checkpoint metadata directory path inside workspace_root."""
        resolved = self.validator.validate_path(self.checkpoint_dir_rel, must_exist=False)
        if resolved.exists() and is_reparse_point(resolved):
            raise WorkspaceSecurityError(
                f"Security Violation: Checkpoint directory '{self.checkpoint_dir_rel}' is a reparse point."
            )
        return resolved

    @property
    def checkpoint_path(self) -> Path:
        """Return validated path to checkpoint.json inside checkpoint_dir."""
        _ = self.checkpoint_dir_path
        target = self.validator.validate_path(
            f"{self.checkpoint_dir_rel}/{CHECKPOINT_FILENAME}", must_exist=False
        )
        if target.exists() and is_reparse_point(target):
            raise WorkspaceSecurityError(
                f"Security Violation: Checkpoint file '{target}' is an unsafe symlink or junction."
            )
        if target.exists() and target.is_dir():
            raise CheckpointError(f"Checkpoint path '{target}' is a directory, not a file.")
        return target

    def save_checkpoint(self, checkpoint: TaskCheckpoint) -> Path:
        """Atomically persist checkpoint via temp staging, flush, fsync, and os.replace."""
        ckpt = checkpoint.model_copy(deep=True)
        ckpt.updated_at = _utc_now_iso()
        ckpt.workspace_root = str(self.workspace_root)
        ckpt.provider_config.ollama_base_url = sanitize_provider_url(
            ckpt.provider_config.ollama_base_url
        )

        # Fail closed on credential detection without mutating/corrupting conversation history
        secret_hit = detect_sensitive_secrets(
            {
                "original_task": ckpt.original_task,
                "context": ckpt.context,
                "pending_operation": (
                    ckpt.pending_operation.model_dump(mode="json")
                    if ckpt.pending_operation is not None
                    else None
                ),
            }
        )
        if secret_hit is not None:
            ckpt.is_resumable = False
            ckpt.terminal_reason = (
                f"Checkpoint marked non-resumable because state contained sensitive '{secret_hit}' data."
            )
            ckpt.context = None
            if ckpt.pending_operation is not None:
                ckpt.pending_operation.arguments = {}
                ckpt.pending_operation.reason = "Omitted due to sensitive secret detection."
        if ckpt.metrics_state is not None:
            from yok_ai.metrics.redaction import redact_payload

            ckpt.metrics_state = redact_payload(ckpt.metrics_state)

        payload = json.dumps(ckpt.model_dump(mode="json"), indent=2, ensure_ascii=True)
        payload_bytes = payload.encode("utf-8")
        if len(payload_bytes) > self.max_bytes:
            raise CheckpointError(
                f"Serialized checkpoint size ({len(payload_bytes)} bytes) exceeds max limit "
                f"({self.max_bytes} bytes)."
            )

        ckpt_dir = self.checkpoint_dir_path
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if is_reparse_point(ckpt_dir):
            raise WorkspaceSecurityError(
                f"Security Violation: Checkpoint directory '{ckpt_dir}' became a reparse point."
            )

        target = self.checkpoint_path
        tmp_path = ckpt_dir / f".{CHECKPOINT_FILENAME}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(payload_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except Exception as err:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise CheckpointError(f"Failed to persist checkpoint atomically: {err}", cause=err) from err

        return target

    def load_checkpoint(self) -> TaskCheckpoint:
        """Load, size-check, and strictly validate existing checkpoint.json."""
        target = self.checkpoint_path
        if not target.exists():
            raise CheckpointError(
                f"No checkpoint found at '{target}'. Run without '--resume' to start a new task."
            )
        if not target.is_file():
            raise CheckpointError(f"Checkpoint path '{target}' is not a regular file.")

        try:
            st = target.stat()
        except OSError as err:
            raise CheckpointError(f"Cannot inspect checkpoint '{target}': {err}", cause=err) from err

        if st.st_size > self.max_bytes:
            raise CheckpointError(
                f"Checkpoint '{target}' exceeds max permitted size ({st.st_size} > {self.max_bytes} bytes)."
            )
        if st.st_size == 0:
            raise CheckpointError(f"Checkpoint file '{target}' is empty or truncated.")

        try:
            raw_data = json.loads(target.read_text(encoding="utf-8"))
        except Exception as err:
            raise CheckpointError(f"Corrupted or unreadable checkpoint JSON '{target}': {err}", cause=err) from err

        if not isinstance(raw_data, dict):
            raise CheckpointError("Checkpoint root JSON value must be an object.")

        schema_ver = raw_data.get("schema_version")
        if schema_ver != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointError(
                f"Unsupported checkpoint schema_version={schema_ver!r} (expected {CHECKPOINT_SCHEMA_VERSION})."
            )

        try:
            ckpt = TaskCheckpoint.model_validate(raw_data)
        except ValidationError as err:
            raise CheckpointError(f"Invalid checkpoint schema: {err}", cause=err) from err

        # Workspace identity verification
        saved_ws_norm = os.path.normcase(os.path.abspath(str(Path(ckpt.workspace_root).resolve())))
        cur_ws_norm = os.path.normcase(os.path.abspath(str(self.workspace_root)))
        if saved_ws_norm != cur_ws_norm:
            raise CheckpointError(
                f"Checkpoint workspace mismatch: saved='{ckpt.workspace_root}', "
                f"requested='{self.workspace_root}'."
            )

        # Validate embedded ConversationContext
        if ckpt.context is not None:
            try:
                ConversationContext.from_dict(ckpt.context)
            except ContextError as err:
                raise CheckpointError(
                    f"Checkpoint conversation context failed integrity validation: {err}",
                    cause=err,
                ) from err

        # Validate embedded TaskPlan when present
        if ckpt.task_plan is not None:
            try:
                TaskPlan.model_validate(ckpt.task_plan)
            except ValidationError as err:
                raise CheckpointError(f"Checkpoint saved plan failed validation: {err}", cause=err) from err

        # Validate verification plan and evidence registry when present
        if ckpt.verification_plan is not None:
            try:
                VerificationPlan.model_validate(ckpt.verification_plan)
            except ValidationError as err:
                raise CheckpointError(f"Checkpoint verification plan failed validation: {err}", cause=err) from err

        if ckpt.verification_evidence is not None:
            try:
                raw_ev = ckpt.verification_evidence
                if not isinstance(raw_ev, dict) or not isinstance(raw_ev.get("records", []), list):
                    raise ValueError("verification_evidence.records must be a list")
                for rec_item in raw_ev.get("records", []):
                    VerificationEvidenceRecord.model_validate(rec_item)
            except Exception as err:
                raise CheckpointError(
                    f"Checkpoint verification evidence failed validation: {err}",
                    cause=err,
                ) from err

        return ckpt

    def validate_for_resume(
        self,
        ckpt: TaskCheckpoint,
        *,
        requested_dual_model: Optional[bool] = None,
        requested_model: Optional[str] = None,
        requested_planner_model: Optional[str] = None,
        requested_coder_model: Optional[str] = None,
        requested_max_steps: Optional[int] = None,
        allow_budget_extension: bool = False,
        additional_interventions: int = 0,
    ) -> TaskCheckpoint:
        """Validate resumability, model compatibility, and explicit budget extension semantics."""
        if ckpt.terminal_status == "completed":
            raise CheckpointError(
                "Checkpoint represents an already completed task and cannot be resumed. "
                "Start a new task without '--resume'."
            )
        if not ckpt.is_resumable:
            reason = ckpt.terminal_reason or "Checkpoint is marked non-resumable."
            raise CheckpointError(f"Checkpoint is not resumable: {reason}")
        if (
            ckpt.pending_operation is not None
            and ckpt.pending_operation.status == "policy_denied"
        ):
            raise CheckpointError(
                "Checkpoint terminated on a non-bypassable policy-denied operation and cannot be resumed."
            )
        if ckpt.context is None:
            raise CheckpointError("Checkpoint lacks restorable ConversationContext history.")

        # Model configuration conflict enforcement (never silently switch models)
        is_saved_dual = ckpt.architecture == "dual_model"
        if requested_dual_model is True and not is_saved_dual:
            raise CheckpointError(
                "Model configuration conflict on resume: '--dual-model' specified, but checkpoint was created "
                f"in 'single_model' mode (model='{ckpt.model_name}')."
            )
        if requested_model is not None:
            if is_saved_dual:
                raise CheckpointError(
                    "Model configuration conflict on resume: '--model' specified, but checkpoint was created "
                    f"in 'dual_model' mode (planner='{ckpt.planner_model}', coder='{ckpt.coder_model}')."
                )
            if requested_model.strip() != ckpt.model_name:
                raise CheckpointError(
                    f"Model configuration conflict on resume: '--model {requested_model}' conflicts with "
                    f"checkpoint model '{ckpt.model_name}'. Omit '--model' to restore saved model."
                )
        if requested_planner_model is not None:
            if not is_saved_dual or requested_planner_model.strip() != (ckpt.planner_model or ""):
                raise CheckpointError(
                    f"Planner model conflict on resume: requested '{requested_planner_model}' conflicts with "
                    f"checkpoint planner '{ckpt.planner_model}'."
                )
        if requested_coder_model is not None:
            if not is_saved_dual or requested_coder_model.strip() != (ckpt.coder_model or ""):
                raise CheckpointError(
                    f"Coder model conflict on resume: requested '{requested_coder_model}' conflicts with "
                    f"checkpoint coder '{ckpt.coder_model}'."
                )

        # Validate recovery state & budget extension rules cleanly without resetting total attempts
        if ckpt.recovery_tracker_state:
            try:
                tracker = RecoveryBudgetTracker.from_dict(ckpt.recovery_tracker_state)
            except ValueError as err:
                raise CheckpointError(f"Corrupted recovery tracker state in checkpoint: {err}", cause=err) from err
        else:
            tracker = RecoveryBudgetTracker()

        if ckpt.stagnation_state:
            try:
                StagnationDetector.from_dict(
                    ckpt.stagnation_state, workspace_root=self.workspace_root
                )
            except Exception as err:
                raise CheckpointError(f"Corrupted stagnation state in checkpoint: {err}", cause=err) from err

        saved_max_steps = ckpt.execution_config.max_agent_steps
        if requested_max_steps is not None:
            if requested_max_steps <= ckpt.current_step:
                raise CheckpointError(
                    f"Requested '--max-steps {requested_max_steps}' cannot be <= already executed step "
                    f"count ({ckpt.current_step}). Pass a larger limit to extend budget explicitly."
                )
            if requested_max_steps > saved_max_steps and not allow_budget_extension:
                raise CheckpointError(
                    f"Checkpoint step limit was {saved_max_steps} (current step {ckpt.current_step}). "
                    f"Granting additional execution steps (--max-steps {requested_max_steps}) requires "
                    "explicit budget extension (--extend-budget)."
                )
        elif ckpt.current_step >= saved_max_steps:
            raise CheckpointError(
                f"Checkpoint reached step limit ({ckpt.current_step}/{saved_max_steps}). "
                "Pass '--extend-budget --max-steps <N>' to continue with additional steps."
            )

        if ckpt.terminal_status == "stalled":
            if not allow_budget_extension or additional_interventions <= 0:
                raise CheckpointError(
                    "Checkpoint terminated in STALLED state after exhausting stagnation recovery budget. "
                    "Resuming a stalled run requires explicit budget extension "
                    "('--extend-budget' and additional stagnation/recovery budget) while preserving "
                    f"prior cumulative total_recovery_attempts={tracker.total_recovery_attempts}."
                )

        return ckpt

    def finalize_on_completion(
        self,
        checkpoint: TaskCheckpoint,
        *,
        clear_on_complete: bool = True,
        archive_completed: bool = False,
    ) -> Optional[Path]:
        """Handle active checkpoint lifecycle cleanly once a task finishes COMPLETED."""
        finalized = checkpoint.model_copy(deep=True)
        finalized.terminal_status = "completed"
        finalized.is_resumable = False
        finalized.updated_at = _utc_now_iso()

        archive_path: Optional[Path] = None
        if archive_completed:
            completed_dir = self.checkpoint_dir_path / "completed"
            completed_dir.mkdir(parents=True, exist_ok=True)
            if is_reparse_point(completed_dir):
                raise WorkspaceSecurityError(
                    f"Security Violation: Checkpoint archive dir '{completed_dir}' is a reparse point."
                )
            archive_target = completed_dir / f"{finalized.run_id}.json"
            tmp_arch = completed_dir / f".{finalized.run_id}.{uuid.uuid4().hex[:8]}.tmp"
            payload = json.dumps(finalized.model_dump(mode="json"), indent=2, ensure_ascii=True).encode("utf-8")
            with open(tmp_arch, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_arch, archive_target)
            archive_path = archive_target

        if clear_on_complete:
            self.clear_checkpoint()
        elif not archive_completed:
            # Mark non-resumable in place so subsequent --resume cannot falsely rerun completed run
            self.save_checkpoint(finalized)

        return archive_path

    def clear_checkpoint(self) -> None:
        """Delete active checkpoint.json cleanly and remove empty checkpoint dir if empty."""
        target = self.checkpoint_path
        try:
            if target.exists():
                target.unlink()
        except OSError as err:
            raise CheckpointError(f"Failed to clear checkpoint '{target}': {err}", cause=err) from err

        try:
            ckpt_dir = self.checkpoint_dir_path
            if ckpt_dir.exists() and not any(ckpt_dir.iterdir()):
                ckpt_dir.rmdir()
        except OSError:
            pass
