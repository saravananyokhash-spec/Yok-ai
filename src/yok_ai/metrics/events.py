"""Versioned typed telemetry execution events for YOK AI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from yok_ai.metrics.redaction import redact_payload

EVENT_SCHEMA_VERSION = 1


class ExecutionEventType(str, Enum):
    """Enumerated lifecycle events emitted cleanly by controller and subsystems."""

    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"
    RUN_INTERRUPTED = "run_interrupted"
    MODEL_REQUEST_STARTED = "model_request_started"
    MODEL_REQUEST_FINISHED = "model_request_finished"
    MODEL_REQUEST_FAILED = "model_request_failed"
    PLAN_CREATED = "plan_created"
    PLAN_REJECTED = "plan_rejected"
    TOOL_REQUESTED = "tool_requested"
    TOOL_APPROVED = "tool_approved"
    TOOL_DENIED = "tool_denied"
    TOOL_EXECUTION_STARTED = "tool_execution_started"
    TOOL_EXECUTION_FINISHED = "tool_execution_finished"
    TOOL_EXECUTION_FAILED = "tool_execution_failed"
    RECOVERY_STARTED = "recovery_started"
    RECOVERY_FINISHED = "recovery_finished"
    STAGNATION_DETECTED = "stagnation_detected"
    STAGNATION_INTERVENTION = "stagnation_intervention"
    VERIFICATION_STARTED = "verification_started"
    VERIFICATION_FINISHED = "verification_finished"
    VERIFICATION_INVALIDATED = "verification_invalidated"
    CHECKPOINT_SAVED = "checkpoint_saved"
    CHECKPOINT_SAVE_FAILED = "checkpoint_save_failed"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    COMPLETION_REQUESTED = "completion_requested"
    COMPLETION_ACCEPTED = "completion_accepted"
    COMPLETION_REJECTED = "completion_rejected"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _coerce_json_safe(obj: Any, *, depth: int = 0) -> Any:
    """Convert nested metadata strictly into JSON-safe primitives without live handles."""
    if depth > 24:
        return "<max_depth>"
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, BaseModel):
        return _coerce_json_safe(obj.model_dump(mode="json"), depth=depth + 1)
    if isinstance(obj, dict):
        return {str(k): _coerce_json_safe(v, depth=depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_coerce_json_safe(v, depth=depth + 1) for v in obj]
    # Never serialize arbitrary live runtime objects (sessions, clients, sockets, callbacks)
    return f"<{type(obj).__name__}>"


class ExecutionEvent(BaseModel):
    """Strict, versioned, secret-safe execution lifecycle event."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=EVENT_SCHEMA_VERSION, ge=1)
    event_id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    run_id: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    sequence: int = Field(..., ge=1)
    event_type: ExecutionEventType
    timestamp: str = Field(default_factory=_utc_now_iso)
    step: Optional[int] = Field(default=None, ge=0)
    model_role: Optional[str] = None
    model_id: Optional[str] = None
    invocation_id: Optional[str] = None
    tool_call_id: Optional[str] = None
    duration_seconds: Optional[float] = Field(default=None, ge=0.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def sanitize_metadata(cls, v: Any) -> Dict[str, Any]:
        """Coerce live handles safely and apply defensive secret redaction."""
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("ExecutionEvent.metadata must be a dictionary.")
        safe = _coerce_json_safe(v)
        return redact_payload(safe)
