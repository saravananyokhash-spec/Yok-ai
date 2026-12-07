"""Structured execution result and error taxonomy models for YOK AI tools."""

from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class ToolErrorCategory(str, Enum):
    """Normalized error category for structured tool reporting and metrics."""

    NONE = "none"
    ARGUMENT_ERROR = "argument_error"
    SECURITY_ERROR = "security_error"
    APPROVAL_DENIED = "approval_denied"
    POLICY_DENIED = "policy_denied"
    NOT_FOUND = "not_found"
    SYNTAX_ERROR = "syntax_error"
    EXECUTION_ERROR = "execution_error"
    TIMEOUT = "timeout"
    LAUNCH_FAILURE = "launch_failure"
    IO_ERROR = "io_error"
    UNKNOWN = "unknown"


class ToolExecutionOutcome(BaseModel):
    """Structured metadata capturing the outcome of a single tool invocation."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(..., description="Registered tool name")
    success: bool = Field(..., description="Whether the tool call completed without raising ToolError")
    output: str = Field(default="", description="Formatted string output returned to caller/model")
    error_category: ToolErrorCategory = Field(
        default=ToolErrorCategory.NONE,
        description="Classified failure category when success is False",
    )
    error_message: Optional[str] = Field(
        default=None,
        description="Concise diagnostic error message when failed",
    )
    path: Optional[str] = Field(
        default=None,
        description="Normalized relative or input path targeted by filesystem tools",
    )
    approval_decision: Optional[str] = Field(
        default=None,
        description="Authorization policy outcome ('allow', 'require_approval', 'deny', 'approved', 'denied')",
    )
    exit_code: Optional[int] = Field(
        default=None,
        description="Subprocess exit code for shell tool executions",
    )
    duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock execution duration in seconds",
    )
    truncated: bool = Field(
        default=False,
        description="Whether returned output or search results were bounded/truncated",
    )
    syntax_status: Optional[str] = Field(
        default=None,
        description="Pre-commit syntax validation status ('valid', 'invalid', 'skipped', 'unavailable')",
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional tool-specific execution metadata",
    )
