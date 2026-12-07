"""Core provider-independent Agent controller implementing the ReAct execution loop."""

from datetime import datetime, timezone
from enum import Enum
import json
from pathlib import Path
import re
import shlex
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import uuid

from pydantic import BaseModel, Field

from yok_ai.agent.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointExecutionConfig,
    CheckpointManager,
    CheckpointPendingOperation,
    CheckpointProviderConfig,
    TaskCheckpoint,
    sanitize_provider_url,
)
from yok_ai.agent.context import ConversationContext
from yok_ai.agent.planner import (
    PlanValidationError,
    TaskPlanner,
    collect_read_only_workspace_context,
)
from yok_ai.agent.prompts import build_coder_task_prompt
from yok_ai.agent.recovery import (
    RecoveryBudgetConfig,
    RecoveryBudgetTracker,
    RecoveryClassification,
    RecoveryDisposition,
    ToolFailureAssessment,
    assess_generation_response,
    assess_text_only_response,
    build_stagnation_intervention_directive,
    classify_provider_exception,
    classify_tool_failure,
)
from yok_ai.agent.stagnation import (
    MUTATING_TOOLS,
    StagnationDetector,
    StagnationReport,
)
from yok_ai.agent.tracer import RunTracer
from yok_ai.config import Settings
from yok_ai.exceptions import (
    AgentExecutionError,
    CheckpointError,
    ConfigurationError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
    TelemetryError,
    ToolError,
    YokAIError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.router import ModelRole, ModelRoleRouter
from yok_ai.llm.types import (
    FinishReason,
    GenerationResponse,
    Message,
    Role,
    ToolCall,
)
from yok_ai.metrics import (
    ExecutionEvent,
    ExecutionEventType,
    TelemetryCollector,
    persist_session_metrics,
    save_run_metrics,
)
from yok_ai.tools.policy import ApprovalDecision, ApprovalPolicy, PolicyDecision
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.results import ToolErrorCategory, ToolExecutionOutcome
from yok_ai.verifier import (
    CheckStatus,
    CompletionRejectionReason,
    EvidenceFreshness,
    OverallVerificationStatus,
    ProjectTechnology,
    VerificationEvaluation,
    VerificationEvidenceRegistry,
    VerificationPlan,
    build_verification_plan,
    collect_scoped_fingerprints,
    detect_project_technology,
    inspect_package_json,
    run_javascript_syntax_verification,
    run_optional_browser_verification,
    run_python_structure_validation,
    run_web_static_verification,
)


class AgentStatus(str, Enum):
    """Terminal or resumable pause state of an Agent execution task."""

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    STALLED = "stalled"
    BLOCKED = "blocked"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    CANCELLED = "cancelled"
    MAX_STEPS_EXCEEDED = "max_steps_exceeded"


class CompletionOutcome(str, Enum):
    """Granular outcome classification distinguishing delivery, policy blocks, verification, and pause states."""

    DELIVERED_VERIFIED = "delivered_verified"
    DELIVERED_PARTIALLY_VERIFIED = "delivered_partially_verified"
    DELIVERED_UNVERIFIED = "delivered_unverified"
    PARTIALLY_DELIVERED = "partially_delivered"
    BLOCKED_AUTHORIZATION = "blocked_authorization"
    STOPPED_BY_POLICY = "stopped_by_policy"
    STALLED = "stalled"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ToolApprovalRequest(BaseModel):
    """Payload provided to an approval callback before executing a protected tool."""

    tool_name: str = Field(..., description="Name of the requested tool")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Validated tool arguments")
    tool_call_id: Optional[str] = Field(default=None, description="Unique identifier of the tool call")
    step: int = Field(..., ge=1, description="Current agent reasoning step")


ApprovalCallback = Callable[[ToolApprovalRequest], bool]


class ToolExecutionRecord(BaseModel):
    """Audit record representing a single tool invocation and its outcome."""

    step: int = Field(..., ge=1, description="Reasoning step in which the call occurred")
    tool_name: str = Field(..., description="Name of the tool")
    tool_call_id: Optional[str] = Field(default=None, description="Tool-call ID matching context")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Arguments supplied to the tool")
    output: str = Field(..., description="Tool output or error message")
    is_error: Optional[bool] = Field(
        default=None,
        description="Whether the tool execution failed (True), succeeded (False), or unknown (None)",
    )
    approved: Optional[bool] = Field(
        default=None,
        description="True if explicitly approved, False if explicitly denied, None if not evaluated or not required",
    )
    execution_started: bool = Field(
        default=False,
        description="Whether tool execution was actually initiated",
    )
    executed: bool = Field(
        default=False,
        description="Whether tool execution completed (normally or with a ToolError)",
    )
    exit_code: Optional[int] = Field(
        default=None,
        description="Process exit code if tool is run_command, else None",
    )
    approval_decision: Optional[str] = Field(
        default=None,
        description="Policy evaluation decision ('allow', 'require_approval', 'deny')",
    )
    error_category: Optional[str] = Field(
        default=None,
        description="Normalized error category when tool execution or authorization fails",
    )
    duration_seconds: Optional[float] = Field(
        default=None,
        description="Wall-clock tool execution duration in seconds",
    )
    truncated: Optional[bool] = Field(
        default=None,
        description="Whether tool output or search results were truncated",
    )
    syntax_status: Optional[str] = Field(
        default=None,
        description="Pre-commit syntax validation status ('valid', 'invalid', 'skipped', 'unavailable')",
    )
    recovery_classification: Optional[str] = Field(
        default=None,
        description="Typed recovery classification when tool call failed or triggered recovery",
    )
    action_signature: Optional[str] = Field(
        default=None,
        description="Normalized canonical action signature tracked by StagnationDetector",
    )
    progress_made: Optional[bool] = Field(
        default=None,
        description="Whether this action produced measurable forward progress",
    )


def extract_command_exit_code(output: Optional[str]) -> Optional[int]:
    """Extract integer exit code from run_command output string, or None if not found."""
    if not output or not isinstance(output, str):
        return None
    match = re.search(r"Exit Code:\s*(-?\d+)", output)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def is_verification_command(command: Optional[str]) -> bool:
    """Determine whether a shell command is an executable verification/test command.

    Distinguishes active test runners and program execution (e.g., pytest, python main.py,
    python -m unittest) from informational, exploratory, or inspection commands
    (e.g., echo, dir, ls, type, cat, python --version, which, where).
    """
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

    # Explicit informational / non-verification command binaries
    informational_bins = {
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
    if first in informational_bins:
        return False

    # Check python / python3 / py commands
    if first in ("python", "python3", "py"):
        args = [t.lower() for t in tokens[1:]]
        if not args:
            return False
        if any(arg in ("--version", "-v", "-h", "--help") for arg in args):
            return False
        return True

    # Dedicated test runners and build/test tools
    test_runners = {"pytest", "unittest", "tox", "nox", "coverage"}
    if first in test_runners:
        return True

    if first in ("node", "cargo", "go", "ruby", "dotnet"):
        return True

    if "test" in first or first.endswith(".py"):
        return True

    return False


class AgentResult(BaseModel):
    """Structured result returned upon completion or termination of an Agent task."""

    task: str = Field(..., description="Original user task prompt")
    status: AgentStatus = Field(..., description="Terminal status of the agent run")
    final_response: Optional[str] = Field(default=None, description="Final natural-language response")
    steps_executed: int = Field(default=0, ge=0, description="Total ReAct reasoning steps executed")
    tool_executions: List[ToolExecutionRecord] = Field(
        default_factory=list, description="Ordered audit log of all tool calls and outcomes"
    )
    error_message: Optional[str] = Field(default=None, description="Diagnostic error details if terminated")
    completion_requested: bool = Field(
        default=False, description="Whether the agent explicitly requested task completion"
    )
    completion_accepted: bool = Field(
        default=False, description="Whether the completion request was accepted by the controller"
    )
    verified: bool = Field(
        default=False, description="Whether task completion criteria were independently verified"
    )
    architecture: str = Field(
        default="single_model",
        description="Active execution architecture ('single_model' or 'dual_model')",
    )
    planner_model: Optional[str] = Field(
        default=None,
        description="Planner model used in dual-model mode, or None in single-model mode",
    )
    coder_model: Optional[str] = Field(
        default=None,
        description="Coder or single model executed in the ReAct loop",
    )
    plan: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Validated structured TaskPlan dictionary in dual-model mode",
    )
    model_invocations: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Recorded per-role model invocation telemetry (tokens and latency as reported)",
    )
    recovery_attempts: int = Field(
        default=0,
        ge=0,
        description="Total bounded recovery and stagnation intervention attempts consumed during the run",
    )
    recovery_events: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Structured history of response anomalies, stagnation detections, and recovery outcomes",
    )
    stagnation_type: Optional[str] = Field(
        default=None,
        description="Terminal stagnation classification when execution terminates STALLED",
    )
    stagnation_summary: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Detailed diagnostic summary reported when execution terminates STALLED",
    )
    files_modified: List[str] = Field(
        default_factory=list,
        description="Workspace-relative file paths created or modified during execution",
    )
    verification_summary: Optional[str] = Field(
        default=None,
        description="Most recent verification command or completion verification outcome observed",
    )
    completion_outcome: Optional[str] = Field(
        default=None,
        description="Granular outcome distinguishing verified delivery, unverified delivery, policy block, or partial pause",
    )
    detected_technology: Optional[str] = Field(
        default=None,
        description="Detected workspace project technology (e.g. python, node, javascript, web_static, mixed)",
    )
    verification_mode: Optional[str] = Field(
        default=None,
        description="Verification mode active during the run ('verify' or 'no_verify')",
    )
    verification_scope: Optional[str] = Field(
        default=None,
        description="Exact verification check scope evaluated before completion",
    )
    overall_verification_status: Optional[str] = Field(
        default=None,
        description="Overall verification result ('verified', 'failed', 'partially_verified', 'unverified', 'not_applicable')",
    )
    verification_counts: Dict[str, int] = Field(
        default_factory=dict,
        description="Truthful check counts: required, executed, passed, failed, skipped_or_unavailable, stale",
    )
    verification_checks: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Recorded VerificationEvidenceRecord items owned by controller",
    )
    checkpoint_path: Optional[str] = Field(
        default=None,
        description="Path to saved or archived task checkpoint file if applicable",
    )
    is_resumable: bool = Field(
        default=False,
        description="Whether execution can be safely resumed from checkpoint using --resume",
    )
    resume_command: Optional[str] = Field(
        default=None,
        description="Exact workspace-scoped resume command when is_resumable is True",
    )
    workspace_root: Optional[str] = Field(
        default=None,
        description="Canonical workspace root path when configured",
    )
    metrics: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Authoritative Phase 6 RunMetrics telemetry dictionary when metrics collection is enabled",
    )
    metrics_path: Optional[str] = Field(
        default=None,
        description="Local path where RunMetrics JSON was exported or persisted, if any",
    )
    trace_path: Optional[str] = Field(
        default=None,
        description="Local path to structured execution trace JSON if written",
    )


class Agent:
    """Provider-independent Autonomous Agent orchestrating the ReAct execution loop."""

    PROTECTED_TOOLS: Set[str] = {"write_file", "edit_file", "run_command", "create_directory"}

    def __init__(
        self,
        provider: LLMProvider,
        context: ConversationContext,
        registry: ToolRegistry,
        settings: Settings,
        approval_callback: Optional[ApprovalCallback] = None,
        tracer: Optional[RunTracer] = None,
        require_verification: Optional[bool] = None,
        router: Optional[ModelRoleRouter] = None,
        planner: Optional[TaskPlanner] = None,
        validate_models_before_run: Optional[bool] = None,
        approval_policy: Optional[ApprovalPolicy] = None,
        auto_approve: bool = False,
        browser_runtime_probe: Optional[Callable[[], Optional[str]]] = None,
        browser_verification_runner: Optional[Callable[[Path, Path, List[str]], Tuple[bool, str]]] = None,
        enable_metrics: Optional[bool] = None,
        metrics_dir: Optional[Path] = None,
        metrics_json_path: Optional[Path] = None,
        metrics_overwrite: bool = False,
    ) -> None:
        """Initialize the Agent controller with injected dependencies."""
        self.provider = provider
        self.context = context
        self.registry = registry
        self.settings = settings
        self.approval_callback = approval_callback
        self.tracer = tracer
        self.router = router
        self.planner = planner
        self.validate_models_before_run = validate_models_before_run
        self.approval_policy = approval_policy if approval_policy is not None else ApprovalPolicy()
        self.auto_approve = bool(auto_approve)
        self.browser_runtime_probe = browser_runtime_probe
        self.browser_verification_runner = browser_verification_runner
        self.enable_metrics = (
            enable_metrics
            if enable_metrics is not None
            else bool(getattr(settings, "enable_metrics", True))
        )
        self.metrics_dir = Path(metrics_dir) if metrics_dir is not None else None
        self.metrics_json_path = Path(metrics_json_path) if metrics_json_path is not None else None
        self.metrics_overwrite = bool(metrics_overwrite)
        self._last_policy_decision: Optional[PolicyDecision] = None
        self._last_approval_wait_seconds: Optional[float] = None
        self.require_verification = (
            require_verification
            if require_verification is not None
            else getattr(settings, "require_verification", False)
        )
        self._terminal_result: Optional[AgentResult] = None
        self._terminal_checkpoint_handler: Optional[Callable[[AgentResult], None]] = None
        self._terminal_metrics_handler: Optional[Callable[[AgentResult], None]] = None
        self._active_collector: Optional[TelemetryCollector] = None

    def _emit_telemetry_event(
        self,
        event_type: ExecutionEventType,
        *,
        step: Optional[int] = None,
        model_role: Optional[str] = None,
        model_id: Optional[str] = None,
        invocation_id: Optional[str] = None,
        tool_call_id: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[ExecutionEvent]:
        collector = self._active_collector
        if collector is None:
            return None
        evt = collector.emit_event(
            event_type,
            step=step,
            model_role=model_role,
            model_id=model_id,
            invocation_id=invocation_id,
            tool_call_id=tool_call_id,
            duration_seconds=duration_seconds,
            metadata=metadata,
        )
        if collector.on_event is None and self.tracer is not None:
            self.tracer.record_event(evt)
        return evt

    # -------------------------------------------------------------------------
    # Trajectory & Context Ground-Truth Inspection Helpers
    # -------------------------------------------------------------------------

    def _is_turn_closed(self) -> bool:
        """Determine whether the current user turn has already been closed with a terminal assistant message."""
        last_msg = self.context.get_last_message()
        if last_msg is None:
            return False
        return last_msg.role == Role.ASSISTANT and not last_msg.tool_calls

    def _has_open_user_turn(self) -> bool:
        """Check whether an open user turn exists in context awaiting closure.

        Returns True if a user message exists in context and no terminal assistant message
        has closed it yet. Returns False if no user message exists or the latest turn is already closed.
        """
        messages = self.context.get_messages()
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == Role.USER:
                last_user_idx = idx
                break
        if last_user_idx == -1:
            return False
        for msg in messages[last_user_idx + 1:]:
            if msg.role == Role.ASSISTANT and not msg.tool_calls:
                return False
        return True

    def _is_tool_call_fulfilled(self, tool_call_id: Optional[str]) -> bool:
        """Check whether a tool call has already been fulfilled using public message inspection."""
        if not tool_call_id:
            return False
        for msg in self.context.get_messages():
            if msg.role == Role.TOOL and msg.tool_call_id == tool_call_id:
                return True
        return False

    def _find_committed_tool_message(
        self,
        tool_call_id: Optional[str],
        assistant_msg: Optional[Message] = None,
    ) -> Optional[Message]:
        """Locate the committed TOOL message in context satisfying tool_call_id.

        A committed TOOL result can only satisfy a tool call if it appears strictly
        after the assistant message that declared it in the current active turn.
        Historical results from previous turns or earlier reasoning steps cannot satisfy
        a later tool call.
        """
        if not tool_call_id:
            return None

        messages = self.context.get_messages()
        if not messages:
            return None

        # Scope strictly to the current active turn (since the latest USER message)
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == Role.USER:
                last_user_idx = idx
                break

        turn_start = last_user_idx if last_user_idx != -1 else 0

        # Locate the relevant assistant message declaring this tool call
        asst_idx = -1
        if assistant_msg is not None:
            for idx in range(len(messages) - 1, turn_start - 1, -1):
                if messages[idx] is assistant_msg or (
                    messages[idx].role == Role.ASSISTANT
                    and messages[idx].tool_calls
                    and any(tc.id == tool_call_id for tc in messages[idx].tool_calls)
                ):
                    asst_idx = idx
                    break
        else:
            for idx in range(len(messages) - 1, turn_start - 1, -1):
                if (
                    messages[idx].role == Role.ASSISTANT
                    and messages[idx].tool_calls
                    and any(tc.id == tool_call_id for tc in messages[idx].tool_calls)
                ):
                    asst_idx = idx
                    break

        if asst_idx == -1:
            return None

        # Look for the TOOL message strictly following that assistant message
        for idx in range(asst_idx + 1, len(messages)):
            msg = messages[idx]
            if msg.role == Role.ASSISTANT:
                # Reached a subsequent assistant message without finding the tool message
                break
            if msg.role == Role.TOOL and msg.tool_call_id == tool_call_id:
                return msg

        return None

    def _get_pending_tool_calls_from_context(self) -> List[ToolCall]:
        """Retrieve currently pending (unfulfilled) ToolCalls using public message-history inspection.

        Detects the latest committed assistant tool-call message in the active turn,
        identifies its tool-call IDs, cross-references corresponding TOOL result messages,
        and determines which calls remain unresolved.
        """
        messages = self.context.get_messages()
        if not messages:
            return []

        # Find the start of the current active turn (since the latest USER message)
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == Role.USER:
                last_user_idx = idx
                break

        turn_messages = messages[last_user_idx:] if last_user_idx != -1 else messages

        # Find the latest assistant message in the active turn
        latest_assistant_msg: Optional[Message] = None
        assistant_idx = -1
        for idx in range(len(turn_messages) - 1, -1, -1):
            msg = turn_messages[idx]
            if msg.role == Role.ASSISTANT:
                if msg.tool_calls:
                    latest_assistant_msg = msg
                    assistant_idx = idx
                # If the latest assistant message has no tool calls, turn is closed / no pending calls
                break

        if latest_assistant_msg is None or not latest_assistant_msg.tool_calls:
            return []

        # Identify fulfilled tool-call IDs in messages following this assistant message
        fulfilled_ids: Set[str] = set()
        for msg in turn_messages[assistant_idx + 1:]:
            if msg.role == Role.TOOL and msg.tool_call_id:
                fulfilled_ids.add(msg.tool_call_id)

        # Preserve original declaration order for unresolved tool calls
        pending: List[ToolCall] = []
        for tc in latest_assistant_msg.tool_calls:
            if tc.id not in fulfilled_ids:
                pending.append(tc)

        return pending

    def _reconcile_records(
        self,
        tool_records: List[ToolExecutionRecord],
        step: int,
        run_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
        turn_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Ensure all fulfilled tool results in context for the current run have accurate audit records.

        Scans tool results belonging strictly to the current Agent.run() invocation.
        Historical TOOL messages from previous runs are ignored.
        Updates output, error status, and tool name independently without bypassing when output is empty.
        Preserves is_error=None when the true error state is unknown.
        Respects execution_started and executed lifecycle flags without overwriting known results.
        """
        call_info = run_call_info if run_call_info is not None else (turn_call_info or {})
        records_by_id: Dict[str, ToolExecutionRecord] = {
            r.tool_call_id: r for r in tool_records if r.tool_call_id is not None
        }

        messages = self.context.get_messages()
        # Find start of active turn (since latest USER message)
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].role == Role.USER:
                last_user_idx = idx
                break
        active_turn_messages = messages[last_user_idx:] if last_user_idx != -1 else messages

        for msg in active_turn_messages:
            if msg.role == Role.TOOL and msg.tool_call_id and msg.tool_call_id in call_info:
                info = call_info[msg.tool_call_id]
                tc = info.get("call")
                args = tc.function.arguments if tc else {}
                approved_val = info.get("approved")
                actual_output = msg.content if msg.content is not None else ""
                tool_name = msg.tool_name or (tc.function.name if tc else "unknown")
                rec_step = info.get("step", step)
                exec_started = info.get("execution_started", False)
                was_executed = info.get("executed", False)

                # Derive is_error from recorded metadata, never from output text parsing
                if "is_error" in info and info["is_error"] is not None:
                    is_err: Optional[bool] = info["is_error"]
                elif was_executed:
                    is_err = False
                elif exec_started:
                    is_err = None
                elif approved_val is False:
                    is_err = True
                else:
                    is_err = None

                if msg.tool_call_id in records_by_id:
                    rec = records_by_id[msg.tool_call_id]
                    # Update output unconditionally (including empty string)
                    rec.output = actual_output
                    # Update tool name independently
                    if tool_name and tool_name != "unknown":
                        rec.tool_name = tool_name
                    # Update is_error independently based on metadata (preserving None if unknown)
                    rec.is_error = is_err
                    if "execution_started" in info:
                        rec.execution_started = exec_started
                    if "executed" in info:
                        rec.executed = was_executed
                    # Preserve approval metadata and arguments when already known
                    if approved_val is not None and rec.approved is None:
                        rec.approved = approved_val
                    if not rec.arguments and args:
                        rec.arguments = args
                    if rec.exit_code is None and tool_name == "run_command":
                        rec.exit_code = info.get("exit_code", extract_command_exit_code(actual_output))
                else:
                    rec = ToolExecutionRecord(
                        step=rec_step,
                        tool_name=tool_name,
                        tool_call_id=msg.tool_call_id,
                        arguments=args,
                        output=actual_output,
                        is_error=is_err,
                        approved=approved_val,
                        execution_started=exec_started,
                        executed=was_executed,
                        exit_code=info.get("exit_code", extract_command_exit_code(actual_output) if tool_name == "run_command" else None),
                    )
                    tool_records.append(rec)
                    records_by_id[msg.tool_call_id] = rec

    # -------------------------------------------------------------------------
    # Normalization & Validation
    # -------------------------------------------------------------------------

    def _normalize_tool_calls(
        self,
        tool_calls: List[ToolCall],
        run_call_info: Optional[Dict[str, Any]] = None,
    ) -> List[ToolCall]:
        """Normalize tool-call IDs using a two-pass globally collision-free reservation algorithm.

        Guarantees that every tool-call ID is unique across:
        - All historical and active conversation messages in ConversationContext.
        - All tool calls tracked during the current agent run.
        - All tool calls within the current model response.

        Pass 1: Collect all previously used IDs from conversation history and run tracking.
                Reserve all valid, non-empty, previously unused IDs across the current response.
        Pass 2: Allocate IDs in declaration order, preserving the first occurrence of valid,
                previously unused IDs, and generating collision-free synthetic IDs for missing,
                blank, duplicate, or previously used IDs.
        """
        # Step 1: Collect previously used IDs from context and run tracking
        previously_used_ids: Set[str] = set()
        for msg in self.context.get_messages():
            if msg.role == Role.ASSISTANT and msg.tool_calls:
                for tc in msg.tool_calls:
                    if tc.id and isinstance(tc.id, str) and tc.id.strip():
                        previously_used_ids.add(tc.id.strip())
            elif msg.role == Role.TOOL and msg.tool_call_id:
                if isinstance(msg.tool_call_id, str) and msg.tool_call_id.strip():
                    previously_used_ids.add(msg.tool_call_id.strip())

        if run_call_info:
            for k in run_call_info.keys():
                if isinstance(k, str) and k.strip():
                    previously_used_ids.add(k.strip())

        # Pass 1: Pre-scan and reserve valid, previously unused IDs in the current response
        reserved_ids: Set[str] = set(previously_used_ids)
        for tc in tool_calls:
            if tc.id is not None and isinstance(tc.id, str) and tc.id.strip():
                clean_id = tc.id.strip()
                if clean_id not in previously_used_ids:
                    reserved_ids.add(clean_id)

        # Pass 2: Allocate IDs in declaration order
        allocated_ids: Set[str] = set()
        normalized: List[ToolCall] = []

        for tc in tool_calls:
            clean_id = tc.id.strip() if tc.id and isinstance(tc.id, str) and tc.id.strip() else None

            # Preserve only if valid, never previously used, and not yet allocated in this response
            if clean_id is not None and clean_id not in previously_used_ids and clean_id not in allocated_ids:
                final_id = clean_id
                allocated_ids.add(final_id)
            else:
                while True:
                    candidate = f"call_{uuid.uuid4().hex[:10]}"
                    if candidate not in reserved_ids and candidate not in allocated_ids:
                        final_id = candidate
                        allocated_ids.add(final_id)
                        break

            normalized.append(
                ToolCall(
                    id=final_id,
                    type="function",
                    function=tc.function,
                )
            )

        return normalized

    def _validate_response(self, response: GenerationResponse) -> Optional[str]:
        """Validate GenerationResponse structure against the FinishReason contract.

        Returns:
            Error message string if invalid, or None if valid.
        """
        if response.finish_reason == FinishReason.ERROR:
            return "Model reported finish_reason=ERROR"

        if response.finish_reason == FinishReason.LENGTH:
            return "Model output truncated due to token limit (finish_reason=LENGTH)"

        if response.finish_reason == FinishReason.TOOL_CALLS and not response.has_tool_calls:
            return "Model reported finish_reason=TOOL_CALLS but returned no tool calls"

        if not response.has_tool_calls and (not response.content or not response.content.strip()):
            return "Model returned empty response without tool calls"

        return None

    def _get_tool_contract_hint(self, tool_name: str) -> Optional[str]:
        """Return compact Allowed/Required parameter contract for a registered tool."""
        if not self.registry.has(tool_name):
            available = sorted(t.name for t in self.registry.list_tools())
            return f"Unknown tool '{tool_name}'. Available tools: {available}"
        try:
            tool = self.registry.get(tool_name)
            schema = tool.args_schema
            if schema is None:
                return None
            allowed = sorted(schema.model_fields.keys())
            required = sorted(
                k for k, field in schema.model_fields.items() if field.is_required()
            )
            return f"Allowed parameters: {allowed or ['<none>']}; Required: {required or ['<none>']}."
        except Exception:
            return None

    # -------------------------------------------------------------------------
    # Approval Check
    # -------------------------------------------------------------------------

    def _request_approval(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str],
        step: int,
    ) -> Tuple[bool, Optional[bool], str]:
        """Evaluate composable ApprovalPolicy and interactive callback cleanly.

        Invariants:
        - Policy `DENY` is strictly non-bypassable: auto_approve and approval_callback cannot override it.
        - Policy `ALLOW` (when tool is not in self.PROTECTED_TOOLS) passes without prompting.
        - Policy `REQUIRE_APPROVAL` (or membership in PROTECTED_TOOLS) requires auto_approve or callback.
        """
        self._last_approval_wait_seconds = None
        policy_decision = self.approval_policy.evaluate(tool_name, arguments)

        if policy_decision.decision == ApprovalDecision.DENY:
            self._last_policy_decision = policy_decision
            return (
                False,
                False,
                f"Denied by security policy ({policy_decision.rule_id}): {policy_decision.reason}",
            )

        if (
            policy_decision.decision == ApprovalDecision.ALLOW
            and tool_name not in self.PROTECTED_TOOLS
        ):
            self._last_policy_decision = policy_decision
            return True, None, "Safe tool, approval not required"

        if policy_decision.decision == ApprovalDecision.ALLOW and tool_name in self.PROTECTED_TOOLS:
            policy_decision = policy_decision.model_copy(
                update={
                    "decision": ApprovalDecision.REQUIRE_APPROVAL,
                    "reason": f"Protected tool '{tool_name}' requires authorization.",
                    "rule_id": "protected_tools.require_approval",
                    "auto_approvable": True,
                }
            )
        self._last_policy_decision = policy_decision

        if self.auto_approve and policy_decision.auto_approvable:
            return True, True, "Approved by auto-approve policy"

        if self.approval_callback is None:
            self._last_approval_wait_seconds = None
            return False, None, "tool requires explicit approval but no approval callback is configured"

        wait_started = time.perf_counter()
        try:
            req = ToolApprovalRequest(
                tool_name=tool_name,
                arguments=arguments,
                tool_call_id=tool_call_id,
                step=step,
            )
            approved = self.approval_callback(req)
            self._last_approval_wait_seconds = max(0.0, time.perf_counter() - wait_started)
            if not isinstance(approved, bool):
                return False, None, f"approval callback returned non-boolean: {approved!r}"
            if not approved:
                return False, False, "denied by approval policy or user"
            return True, True, "Approved"
        except (KeyboardInterrupt, SystemExit):
            self._last_approval_wait_seconds = max(0.0, time.perf_counter() - wait_started)
            raise
        except Exception as err:
            self._last_approval_wait_seconds = max(0.0, time.perf_counter() - wait_started)
            return False, None, f"approval callback raised exception: {err}"

    # -------------------------------------------------------------------------
    # Turn Draining & Idempotent Closure
    # -------------------------------------------------------------------------

    def _drain_unresolved_calls(
        self,
        drain_message: str,
        tool_records: List[ToolExecutionRecord],
        step: int,
        run_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
        turn_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Safely drain pending tool calls directly from ConversationContext with peek-before-commit.

        Distinguishes four cases:
        - Case A: Tool never started (cancellation before execution, denied approval, max steps before execution).
                  Synthetic drain message committed, rec.executed=False, rec.execution_started=False, rec.is_error=True (denial) or None.
        - Case B1: Tool execution completed (success or ToolError), but TOOL result commit was interrupted before completion.
                  Recover actual output, preserve execution_started=True, executed=True, and is_error (False or True), committing output.
        - Case B2: Tool started but execution was interrupted before completion.
                  Outcome unknown. Explanatory drain message committed, rec.execution_started=True,
                  rec.executed=False, rec.is_error=None.
        - Case C: Tool completed and TOOL result was committed in context.
                  Recover actual output, tool name, error status, approval, and execution flags from context and metadata.
        """
        call_info = run_call_info if run_call_info is not None else (turn_call_info or {})
        pending = self._get_pending_tool_calls_from_context()
        while pending:
            tc = pending.pop(0)
            info = call_info.get(tc.id, {}) if tc.id else {}
            tc_args = tc.function.arguments if tc.function else {}
            approved_val = info.get("approved", None)
            exec_started = info.get("execution_started", False)
            was_executed = info.get("executed", False)

            committed_msg = self._find_committed_tool_message(tc.id)

            if committed_msg is not None:
                # Case C: Tool completed and TOOL result was committed
                actual_output = committed_msg.content if committed_msg.content is not None else ""
                tool_name = committed_msg.tool_name or (tc.function.name if tc.function else "unknown")
                if "is_error" in info and info["is_error"] is not None:
                    rec_is_error: Optional[bool] = info["is_error"]
                elif was_executed:
                    rec_is_error = False
                else:
                    rec_is_error = None
                rec_output = actual_output
                rec_exec_started = exec_started if "execution_started" in info else True
                rec_executed = was_executed if "executed" in info else True
            else:
                # Not fulfilled in context
                if was_executed:
                    # Case B1: Tool execution completed (success or ToolError), but TOOL result commit was interrupted
                    # Recover actual output and outcome from run metadata and commit actual result
                    rec_output = info.get("output", "")
                    rec_is_error = info.get("is_error", False)
                    rec_exec_started = True
                    rec_executed = True
                    info["execution_started"] = True
                    info["executed"] = True
                    info["is_error"] = rec_is_error
                    info["output"] = rec_output
                    self.context.add_tool_result(
                        tool_name=tc.function.name,
                        content=rec_output,
                        tool_call_id=tc.id,
                    )
                    tool_name = tc.function.name
                elif exec_started:
                    # Case B2: Tool started but execution was interrupted before completion
                    # Preserve is_error=None, execution_started=True, executed=False
                    info["execution_started"] = True
                    info["executed"] = False
                    info["is_error"] = None
                    interrupted_msg = (
                        f"Execution interrupted: Tool '{tc.function.name}' was initiated but interrupted before completion; "
                        "outcome and potential side effects are unknown."
                    )
                    self.context.add_tool_result(
                        tool_name=tc.function.name,
                        content=interrupted_msg,
                        tool_call_id=tc.id,
                    )
                    tool_name = tc.function.name
                    rec_output = interrupted_msg
                    rec_is_error = None
                    rec_exec_started = True
                    rec_executed = False
                else:
                    # Case A: Tool never started (cancellation, step exhaustion, denial)
                    # Contract:
                    # - Explicit approval denial or callback failure: execution_started=False, executed=False, is_error=True
                    # - Cancellation before execution: execution_started=False, executed=False, is_error=None
                    # - Maximum-step exhaustion: execution_started=False, executed=False, is_error=None
                    if "is_error" in info and info["is_error"] is not None:
                        rec_is_error = info["is_error"]
                    elif approved_val is False:
                        rec_is_error = True
                    else:
                        rec_is_error = None

                    case_a_msg = (
                        info["output"]
                        if info.get("output") is not None
                        else drain_message
                    )
                    info["execution_started"] = False
                    info["executed"] = False
                    info["is_error"] = rec_is_error
                    self.context.add_tool_result(
                        tool_name=tc.function.name,
                        content=case_a_msg,
                        tool_call_id=tc.id,
                    )
                    tool_name = tc.function.name
                    rec_output = case_a_msg
                    rec_exec_started = False
                    rec_executed = False

            # Prevent duplicate records by tool_call_id and ensure records cannot be bypassed
            existing_rec: Optional[ToolExecutionRecord] = None
            for r in tool_records:
                if r.tool_call_id == tc.id:
                    existing_rec = r
                    break

            rec_exit_code = info.get("exit_code", extract_command_exit_code(rec_output) if tool_name == "run_command" else None)
            if existing_rec is not None:
                existing_rec.output = rec_output
                existing_rec.is_error = rec_is_error
                existing_rec.tool_name = tool_name
                existing_rec.execution_started = rec_exec_started
                existing_rec.executed = rec_executed
                if approved_val is not None and existing_rec.approved is None:
                    existing_rec.approved = approved_val
                if not existing_rec.arguments and tc_args:
                    existing_rec.arguments = tc_args
                if existing_rec.exit_code is None and rec_exit_code is not None:
                    existing_rec.exit_code = rec_exit_code
            else:
                tool_records.append(
                    ToolExecutionRecord(
                        step=info.get("step", step),
                        tool_name=tool_name,
                        tool_call_id=tc.id,
                        arguments=tc_args,
                        output=rec_output,
                        is_error=rec_is_error,
                        approved=approved_val,
                        execution_started=rec_exec_started,
                        executed=rec_executed,
                        exit_code=rec_exit_code,
                    )
                )

    def _close_turn_if_needed(self, terminal_content: str) -> None:
        """Close active turn with a terminal assistant message if an open user turn exists and is not already closed."""
        if self._has_open_user_turn() and not self._is_turn_closed():
            self.context.add_assistant_message(content=terminal_content)

    def _verify_completion(
        self,
        arguments: Dict[str, Any],
        tool_records: List[ToolExecutionRecord],
    ) -> Tuple[bool, str]:
        """Independently verify whether a finish_task request satisfies completion criteria.

        Maintains backward-compatible (is_verified, message) return signature while delegating
        to technology-aware VerificationPlan planning, controller-owned evidence registry,
        and bounded SHA-256 freshness validation.
        """
        is_ok, msg, evaluation = self._evaluate_completion_v2(arguments, tool_records)
        self._last_verification_evaluation = evaluation
        return is_ok, msg

    def _get_checkpoint_manager(
        self,
        workspace_root: Optional[Path] = None,
    ) -> Optional[CheckpointManager]:
        """Return CheckpointManager when workspace_root is configured and checkpointing is enabled."""
        if not getattr(self.settings, "enable_checkpointing", True):
            return None
        ws = workspace_root if workspace_root is not None else self.settings.workspace_root
        if ws is None:
            return None
        return CheckpointManager(
            ws,
            checkpoint_dir=getattr(self.settings, "checkpoint_dir", ".yok_ai"),
            max_bytes=int(getattr(self.settings, "max_checkpoint_bytes", 2 * 1024 * 1024)),
        )

    def _run_controller_static_checks(
        self,
        ws_root: Path,
        plan: VerificationPlan,
        registry: VerificationEvidenceRegistry,
        fingerprints: Dict[str, str],
        fingerprint_complete: bool,
        tool_records: List[ToolExecutionRecord],
    ) -> None:
        """Execute non-arbitrary in-process/syntax checks required by VerificationPlan without bypassing policy."""
        ver_started_mono = time.perf_counter()
        self._emit_telemetry_event(
            ExecutionEventType.VERIFICATION_STARTED,
            metadata={"technology": plan.technology.value, "planned_checks": len(plan.checks)},
        )
        max_files = int(getattr(self.settings, "max_fingerprint_files", 500))
        max_bytes = int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024))
        syntax_timeout = float(getattr(self.settings, "syntax_validation_timeout", 10.0))

        def _check_already_fresh(chk_id: str) -> bool:
            existing = registry.latest_for_check(chk_id)
            return bool(existing is not None and existing.is_fresh_pass)

        # Compute Python project directories from recently written files if applicable
        py_project_dirs: Optional[List[str]] = None
        written_py = [
            str(r.arguments.get("path"))
            for r in tool_records
            if r.tool_name in ("write_file", "edit_file")
            and r.executed
            and not r.is_error
            and r.arguments.get("path")
            and str(r.arguments.get("path")).endswith(".py")
        ]
        if written_py:
            dirs_found: List[str] = []
            seen_d: Set[str] = set()
            for p_str in written_py:
                p = Path(p_str)
                resolved_p = (ws_root / p).resolve() if not p.is_absolute() else p.resolve()
                try:
                    rel_p = resolved_p.relative_to(ws_root)
                except ValueError:
                    continue
                first_dir = rel_p.parts[0] if len(rel_p.parts) > 1 else "."
                if first_dir == ".":
                    if resolved_p.exists() and "." not in seen_d:
                        seen_d.add(".")
                        dirs_found.append(".")
                elif (ws_root / first_dir).is_dir() and first_dir not in seen_d:
                    seen_d.add(first_dir)
                    dirs_found.append(first_dir)
            if dirs_found:
                py_project_dirs = dirs_found

        web_js_already_checked_by_web = False
        web_js_status: Optional[CheckStatus] = None
        web_js_summary: str = ""
        web_js_meta: Dict[str, Any] = {}

        for chk in plan.checks:
            if chk.check_id == "py_structure_ast":
                if _check_already_fresh(chk.check_id):
                    continue
                status, msg, meta = run_python_structure_validation(
                    ws_root, project_dirs=py_project_dirs
                )
                chk_fp, chk_complete, _ = collect_scoped_fingerprints(
                    ws_root,
                    scoped_paths=chk.relevant_files or None,
                    technology=ProjectTechnology.PYTHON,
                    max_files=max_files,
                    max_file_bytes=max_bytes,
                )
                # Ensure consistency across overall plan fingerprints when global scan ran
                use_fp = fingerprints if fingerprints else chk_fp
                use_complete = fingerprint_complete and chk_complete
                registry.record_check_result(
                    check=chk,
                    status=status,
                    output_excerpt=msg,
                    workspace_fingerprint=use_fp,
                    fingerprint_complete=use_complete,
                    metadata=meta,
                )

            elif chk.check_id == "web_html_assets":
                if _check_already_fresh(chk.check_id):
                    continue
                js_files_in_plan = []
                for c in plan.checks:
                    if c.check_id == "web_js_syntax":
                        js_files_in_plan = list(c.relevant_files)
                        break
                html_files = [f for f in chk.relevant_files if f.lower().endswith((".html", ".htm"))]
                status, msg, meta = run_web_static_verification(
                    ws_root,
                    html_files,
                    js_rel_paths=js_files_in_plan,
                    js_timeout=syntax_timeout,
                )
                # Separate HTML asset failures from JS unavailability/syntax so web_js_syntax gets accurate status
                if js_files_in_plan:
                    web_js_already_checked_by_web = True
                    js_st, js_msg, js_m = run_javascript_syntax_verification(
                        ws_root, js_files_in_plan, timeout=syntax_timeout
                    )
                    web_js_status, web_js_summary, web_js_meta = js_st, js_msg, js_m
                    if (
                        status == CheckStatus.UNAVAILABLE
                        and not meta.get("errors")
                    ):
                        # HTML asset links themselves passed cleanly; unavailability is tracked on web_js_syntax
                        status = CheckStatus.PASSED
                        msg = (
                            f"HTML local script/stylesheet references passed ({len(html_files)} HTML file(s)). "
                            + meta.get("caveat", "")
                        )
                registry.record_check_result(
                    check=chk,
                    status=status,
                    output_excerpt=msg,
                    workspace_fingerprint=fingerprints,
                    fingerprint_complete=fingerprint_complete,
                    metadata=meta,
                )

            elif chk.check_id in ("web_js_syntax", "js_syntax"):
                if _check_already_fresh(chk.check_id):
                    continue
                if chk.check_id == "web_js_syntax" and web_js_already_checked_by_web:
                    assert web_js_status is not None
                    status, msg, meta = web_js_status, web_js_summary, web_js_meta
                else:
                    # Respect syntax validation policy when Syntax Checks disabled via config
                    if not getattr(self.settings, "enable_syntax_validation", True):
                        status, msg, meta = (
                            CheckStatus.SKIPPED,
                            "JavaScript syntax check skipped because enable_syntax_validation=False.",
                            {},
                        )
                    else:
                        status, msg, meta = run_javascript_syntax_verification(
                            ws_root, list(chk.relevant_files), timeout=syntax_timeout
                        )
                registry.record_check_result(
                    check=chk,
                    status=status,
                    output_excerpt=msg,
                    workspace_fingerprint=fingerprints,
                    fingerprint_complete=fingerprint_complete,
                    metadata=meta,
                )

            elif chk.check_id == "node_manifest":
                if _check_already_fresh(chk.check_id):
                    continue
                pkg_data, pkg_errs, pkg_warns = inspect_package_json(ws_root / "package.json")
                if pkg_errs:
                    status = CheckStatus.FAILED
                    msg = "; ".join(pkg_errs)
                else:
                    status = CheckStatus.PASSED
                    msg = f"package.json valid (type={pkg_data.get('type', 'commonjs') if pkg_data else 'unknown'})."
                registry.record_check_result(
                    check=chk,
                    status=status,
                    output_excerpt=msg,
                    workspace_fingerprint=fingerprints,
                    fingerprint_complete=fingerprint_complete,
                    metadata={"warnings": pkg_warns, "errors": pkg_errs},
                )

            elif chk.check_id == "web_browser_runtime":
                # Do not re-run if already recorded fresh
                if _check_already_fresh(chk.check_id):
                    continue
                enable_browser = bool(getattr(self.settings, "enable_browser_verification", False))
                authorized = False
                approval_val = None
                if enable_browser:
                    # Must pass through ApprovalPolicy just like any shell/process action
                    auth_ok, app_val, _auth_msg = self._request_approval(
                        "run_command",
                        {"command": "browser_verification", "cwd": "."},
                        f"browser_{chk.check_id}",
                        1,
                    )
                    authorized = auth_ok
                    approval_val = "approved" if app_val else ("denied" if app_val is False else None)

                status, msg, meta = run_optional_browser_verification(
                    ws_root,
                    list(chk.relevant_files),
                    authorized=authorized,
                    enabled=enable_browser,
                    probe_fn=self.browser_runtime_probe,
                    runner_fn=self.browser_verification_runner,
                )
                registry.record_check_result(
                    check=chk,
                    status=status,
                    output_excerpt=msg,
                    workspace_fingerprint=fingerprints,
                    fingerprint_complete=fingerprint_complete,
                    approval_decision=approval_val,
                    metadata=meta,
                )

        ver_elapsed = max(0.0, time.perf_counter() - ver_started_mono)
        if self._active_collector is not None:
            self._active_collector.record_verification_static_duration(ver_elapsed)
        self._emit_telemetry_event(
            ExecutionEventType.VERIFICATION_FINISHED,
            duration_seconds=ver_elapsed,
            metadata={"technology": plan.technology.value, "records": len(registry.records)},
        )

    def _evaluate_completion_v2(
        self,
        arguments: Dict[str, Any],
        tool_records: List[ToolExecutionRecord],
    ) -> Tuple[bool, str, Optional[VerificationEvaluation]]:
        """Run full Phase 5 technology-aware verification and freshness evaluation."""
        summary = arguments.get("summary")
        if not summary or not str(summary).strip():
            return False, "A non-empty summary of deliverables is required.", None

        # Determine immediately preceding unhandled non-command/non-finish error
        last_tool_err: Optional[Tuple[str, str]] = None
        if tool_records:
            last_rec = tool_records[-1]
            if last_rec.is_error is True and last_rec.tool_name not in ("finish_task", "run_command"):
                last_tool_err = (last_rec.tool_name, last_rec.output or "unknown error")

        # Determine latest unresolved run_command failure
        command_records = [r for r in tool_records if r.tool_name == "run_command" and r.executed]
        unresolved_cmd_failure: Optional[Tuple[str, Optional[int], str]] = None
        if command_records:
            last_cmd = command_records[-1]
            last_exit = (
                last_cmd.exit_code
                if last_cmd.exit_code is not None
                else extract_command_exit_code(last_cmd.output)
            )
            if (last_exit is not None and last_exit != 0) or (
                last_cmd.is_error is True or "(Command Failed)" in (last_cmd.output or "")
            ):
                unresolved_cmd_failure = (
                    str(last_cmd.arguments.get("command", "command")),
                    last_exit,
                    last_cmd.output or "failed",
                )

        # Check if authorization blocked a required command
        approval_blocked_reason: Optional[str] = None
        if not command_records:
            denied_reqs = [
                r for r in tool_records
                if r.error_category in (
                    ToolErrorCategory.APPROVAL_DENIED.value,
                    ToolErrorCategory.POLICY_DENIED.value,
                )
            ]
            # Only treat as authorization block when finish_task specifically faces missing verification
            if denied_reqs and self.require_verification:
                last_den = denied_reqs[-1]
                if last_den.error_category == ToolErrorCategory.APPROVAL_DENIED.value:
                    approval_blocked_reason = (
                        f"Verification or build command '{last_den.tool_name}' could not run because "
                        f"authorization was unavailable or denied: {last_den.output[:180]}"
                    )

        registry = getattr(self, "_active_evidence_registry", None)
        if registry is None:
            registry = VerificationEvidenceRegistry()
            for r in tool_records:
                if r.tool_name == "run_command" and r.executed:
                    registry.record_command_execution(
                        command=str(r.arguments.get("command") or ""),
                        cwd=r.arguments.get("cwd"),
                        tool_call_id=r.tool_call_id,
                        is_error=bool(r.is_error),
                        exit_code=r.exit_code,
                        output=r.output or "",
                        duration_seconds=float(r.duration_seconds or 0.0),
                        approval_decision=r.approval_decision,
                        workspace_fingerprint={},
                        fingerprint_complete=True,
                        technology=ProjectTechnology.UNKNOWN,
                    )

        if self.settings.workspace_root is None:
            # Workspace-free test environment (unit test mock doubles)
            empty_plan = VerificationPlan(
                technology=ProjectTechnology.EMPTY,
                detected_technologies=[],
                checks=[],
                relevant_scope_files=[],
            )
            ev_res = registry.evaluate_completion(
                plan=empty_plan,
                require_verification=self.require_verification,
                model_evidence_text=arguments.get("verification_evidence"),
                last_tool_error=last_tool_err,
                unresolved_command_failure=unresolved_cmd_failure,
                approval_blocked_reason=approval_blocked_reason,
            )
            self._active_verification_plan = empty_plan
            if ev_res.is_sufficient_for_completion:
                return True, ev_res.summary or "Completion criteria satisfied.", ev_res
            return False, ev_res.rejection_message or "Verification requirements not met.", ev_res

        ws_root = self.settings.workspace_root.resolve()
        max_files = int(getattr(self.settings, "max_fingerprint_files", 500))
        max_bytes = int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024))
        active_task = getattr(self, "_active_task_text", "") or ""
        expected_delivs = getattr(self, "_active_expected_deliverables", None)

        detection = detect_project_technology(ws_root)
        plan = build_verification_plan(
            active_task,
            detection,
            verification_timeout=float(getattr(self.settings, "verification_timeout", 30.0)),
            enable_browser_verification=bool(
                getattr(self.settings, "enable_browser_verification", False)
            ),
            expected_deliverables=expected_delivs,
        )
        self._active_verification_plan = plan

        # Recompute bounded SHA-256 fingerprints across scope to invalidate any post-verify mutation
        fp_map, fp_complete = registry.refresh_freshness(
            ws_root,
            technology=plan.technology if plan.technology != ProjectTechnology.MIXED else None,
            max_files=max_files,
            max_file_bytes=max_bytes,
        )

        # Execute controller-owned in-process & static syntax checks
        self._run_controller_static_checks(
            ws_root, plan, registry, fp_map, fp_complete, tool_records
        )

        ev_res = registry.evaluate_completion(
            plan=plan,
            require_verification=self.require_verification,
            model_evidence_text=arguments.get("verification_evidence"),
            last_tool_error=last_tool_err,
            unresolved_command_failure=unresolved_cmd_failure,
            expected_deliverables=expected_delivs,
            workspace_root=ws_root,
            approval_blocked_reason=approval_blocked_reason,
        )
        if ev_res.is_sufficient_for_completion:
            return True, ev_res.summary or "Completion criteria satisfied.", ev_res
        return False, ev_res.rejection_message or "Verification requirements not met.", ev_res

    def _get_termination_messages_for_result(
        self,
        result: AgentResult,
    ) -> Tuple[str, str]:
        """Determine platform-appropriate drain and terminal assistant messages based on intended status.

        Uses the explicit AgentStatus enum, never parsing assistant message text.
        """
        if result.status == AgentStatus.MAX_STEPS_EXCEEDED:
            drain_msg = f"Execution halted: Maximum agent step limit ({self.settings.max_agent_steps}) reached."
            term_msg = f"Task stopped: Maximum execution steps ({self.settings.max_agent_steps}) reached without completion."
        elif result.status == AgentStatus.COMPLETED:
            drain_msg = "Execution completed."
            term_msg = result.final_response or ""
        elif result.status == AgentStatus.BLOCKED:
            err_text = result.error_message or "Execution blocked by authorization or security policy."
            drain_msg = f"Execution blocked: {err_text}"
            term_msg = f"Task blocked: {err_text}"
        elif result.status == AgentStatus.INTERRUPTED:
            err_text = result.error_message or "Execution interrupted at transaction boundary."
            drain_msg = f"Execution interrupted: {err_text}"
            term_msg = f"Task interrupted: {err_text}"
        elif result.status == AgentStatus.STALLED:
            err_text = result.error_message or "Execution stalled after exhausting recovery interventions."
            drain_msg = f"Execution stalled: {err_text}"
            term_msg = f"Task stalled: {err_text}"
        elif result.status == AgentStatus.INCOMPLETE:
            err_text = result.error_message or "Task incomplete: No further tool actions or completion requested."
            drain_msg = f"Execution stopped: {err_text}"
            term_msg = f"Task incomplete: {err_text}"
        elif result.status == AgentStatus.CANCELLED:
            drain_msg = "Execution cancelled by user."
            term_msg = (
                "Task cancelled by user during tool execution."
                if self._get_pending_tool_calls_from_context()
                else "Task cancelled by user."
            )
        else:  # AgentStatus.ERROR
            err_text = result.error_message or "Internal error"
            drain_msg = f"Execution aborted: {err_text}"
            term_msg = f"Task aborted: {err_text}"
        return drain_msg, term_msg

    def _finalize_terminal(
        self,
        intended_result: AgentResult,
        drain_message: str,
        terminal_message: str,
        tool_records: List[ToolExecutionRecord],
        step: int,
        run_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
        turn_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
        initial_cleanup_errors: Optional[List[Exception]] = None,
        is_recovery: bool = False,
    ) -> AgentResult:
        """Inspect context state, complete pending cleanup, reconcile, persist checkpoints, and finalize trace."""
        cleanup_errors: List[Exception] = list(initial_cleanup_errors or [])
        catch_types = (Exception, KeyboardInterrupt) if is_recovery else Exception

        # Stage 1 — Drain: Invoke _drain_unresolved_calls() unconditionally inside its own try block
        try:
            self._drain_unresolved_calls(
                drain_message=drain_message,
                tool_records=tool_records,
                step=step,
                run_call_info=run_call_info,
                turn_call_info=turn_call_info,
            )
        except SystemExit:
            raise
        except catch_types as d_err:
            cleanup_errors.append(d_err)

        # Stage 2 — Reconcile: Invoke _reconcile_records() exactly once inside its own try block
        try:
            self._reconcile_records(
                tool_records=tool_records,
                step=step,
                run_call_info=run_call_info,
                turn_call_info=turn_call_info,
            )
        except SystemExit:
            raise
        except catch_types as r_err:
            cleanup_errors.append(r_err)

        # Stage 3 — Close: Invoke _close_turn_if_needed(terminal_message) exactly once inside its own try block
        try:
            self._close_turn_if_needed(terminal_message)
        except SystemExit:
            raise
        except catch_types as t_err:
            cleanup_errors.append(t_err)

        # Step 4: Synchronize AgentResult.tool_executions after recovery
        intended_result.tool_executions = list(tool_records)
        if self._active_collector is not None:
            for rec in tool_records:
                if rec.tool_call_id:
                    self._active_collector.record_tool_requested(rec.tool_call_id, rec.tool_name, rec.step)
                    if rec.execution_started and not rec.executed:
                        self._active_collector.record_tool_started(rec.tool_call_id, rec.tool_name, rec.step)
                    self._active_collector.record_tool_outcome(
                        rec.tool_call_id,
                        rec.tool_name,
                        rec.step,
                        executed=bool(rec.executed),
                        is_error=rec.is_error,
                        error_category=rec.error_category,
                        duration_seconds=rec.duration_seconds,
                        truncated=bool(rec.truncated),
                        syntax_status=rec.syntax_status,
                        output=rec.output or "",
                    )

        # Step 5: Persist terminal checkpoint / clear completed checkpoint when active
        if self._terminal_checkpoint_handler is not None:
            try:
                self._terminal_checkpoint_handler(intended_result)
            except SystemExit:
                raise
            except catch_types as ckpt_err:
                cleanup_errors.append(ckpt_err)

        # Step 6: Do not silently return a result while cleanup has failed.
        if cleanup_errors:
            err_details = "; ".join(str(e) for e in cleanup_errors)
            if intended_result.error_message:
                intended_result.error_message = (
                    f"{intended_result.error_message} (Note: cleanup encountered errors: {err_details})"
                )
            else:
                intended_result.error_message = f"Cleanup encountered errors: {err_details}"

        # Step 7: Finalize RunMetrics and optional JSON exports cleanly
        if self._terminal_metrics_handler is not None:
            try:
                self._terminal_metrics_handler(intended_result)
            except SystemExit:
                raise
            except catch_types as met_err:
                if self._active_collector is not None:
                    self._active_collector.record_metrics_export_failure(str(met_err))

        # Step 8: Finalize run trace if tracer is configured
        if self.tracer is not None:
            verif_trace = None
            if (
                intended_result.overall_verification_status is not None
                or intended_result.verification_counts
            ):
                verif_trace = {
                    "technology": intended_result.detected_technology,
                    "mode": intended_result.verification_mode,
                    "scope": intended_result.verification_scope,
                    "overall_status": intended_result.overall_verification_status,
                    "verified": intended_result.verified,
                    "counts": dict(intended_result.verification_counts),
                    "summary": intended_result.verification_summary,
                }
            ckpt_trace = (
                {
                    "checkpoint_path": intended_result.checkpoint_path,
                    "is_resumable": intended_result.is_resumable,
                    "resume_command": intended_result.resume_command,
                }
                if (intended_result.checkpoint_path or intended_result.is_resumable)
                else None
            )
            evts_dump = (
                [e.model_dump(mode="json") for e in self._active_collector.events]
                if self._active_collector is not None
                else None
            )
            self.tracer.end_run(
                status=intended_result.status.value,
                final_response=intended_result.final_response,
                error_message=intended_result.error_message,
                recovery_attempts=intended_result.recovery_attempts,
                stagnation_summary=intended_result.stagnation_summary,
                completion_outcome=intended_result.completion_outcome,
                verification=verif_trace,
                checkpoint=ckpt_trace,
                metrics=intended_result.metrics,
                events=evts_dump,
            )
            if self.tracer.trace_path is not None and self.tracer.trace_path.exists():
                intended_result.trace_path = str(self.tracer.trace_path)

        return intended_result

    def _perform_independent_cleanup(
        self,
        drain_message: str,
        terminal_message: str,
        tool_records: List[ToolExecutionRecord],
        step: int,
        run_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
        turn_call_info: Optional[Dict[str, Dict[str, Any]]] = None,
        is_recovery: bool = True,
    ) -> List[Exception]:
        """Perform cleanup by independently draining pending calls, reconciling, and closing the turn."""
        cleanup_errors: List[Exception] = []
        catch_types = (Exception, KeyboardInterrupt) if is_recovery else Exception

        # Attempt 1: Drain pending tool calls committed in context
        try:
            self._drain_unresolved_calls(
                drain_message=drain_message,
                tool_records=tool_records,
                step=step,
                run_call_info=run_call_info,
                turn_call_info=turn_call_info,
            )
        except SystemExit:
            raise
        except catch_types as d_err:
            cleanup_errors.append(d_err)

        # Attempt 2: Reconcile records with actual committed TOOL messages in context
        try:
            self._reconcile_records(
                tool_records=tool_records,
                step=step,
                run_call_info=run_call_info,
                turn_call_info=turn_call_info,
            )
        except SystemExit:
            raise
        except catch_types as r_err:
            cleanup_errors.append(r_err)

        # Attempt 3: Independently close active turn with terminal assistant message
        try:
            self._close_turn_if_needed(terminal_message)
        except SystemExit:
            raise
        except catch_types as t_err:
            cleanup_errors.append(t_err)

        return cleanup_errors

    # -------------------------------------------------------------------------
    # Core Execution Loop
    # -------------------------------------------------------------------------

    def run(
        self,
        task: Optional[str] = None,
        *,
        resume_checkpoint: Optional[TaskCheckpoint] = None,
        allow_budget_extension: bool = False,
        additional_interventions: int = 0,
    ) -> AgentResult:
        """Execute or resume an autonomous task through the ReAct loop until completion or halt.

        Args:
            task: User coding prompt or task description (required for fresh runs, optional on resume).
            resume_checkpoint: Validated TaskCheckpoint to restore execution state from.
            allow_budget_extension: Explicit permission to use a higher max_agent_steps or intervention budget on resume.
            additional_interventions: Additional stagnation interventions permitted when resuming a STALLED checkpoint.

        Returns:
            AgentResult detailing task status, steps, tool records, verification state, and checkpoint info.
        """
        if resume_checkpoint is None:
            if not isinstance(task, str) or not task.strip():
                raise AgentExecutionError("Task description must be a non-empty string.")
            authoritative_task = task.strip()
        else:
            authoritative_task = resume_checkpoint.original_task.strip()
            if not authoritative_task:
                raise AgentExecutionError("Checkpoint contains empty original_task.")

        self._terminal_result = None
        self._last_verification_evaluation = None
        self._active_verification_plan = None
        self._active_task_text = authoritative_task

        ws_root: Optional[Path] = (
            self.settings.workspace_root.resolve()
            if self.settings.workspace_root is not None
            else None
        )
        ckpt_mgr = self._get_checkpoint_manager(ws_root)
        run_id = (
            resume_checkpoint.run_id
            if resume_checkpoint is not None
            else (
                self.tracer.run_id
                if self.tracer is not None
                else f"run_{uuid.uuid4().hex[:12]}"
            )
        )

        # Resolve execution step ceiling honoring non-silent budget rules on resume
        effective_max_steps = int(self.settings.max_agent_steps)
        if resume_checkpoint is not None:
            saved_max_steps = int(resume_checkpoint.execution_config.max_agent_steps)
            if not (allow_budget_extension and effective_max_steps > saved_max_steps):
                effective_max_steps = saved_max_steps

        budget_cfg = RecoveryBudgetConfig(
            max_empty_response_retries=int(getattr(self.settings, "max_empty_response_retries", 2)),
            max_truncated_response_retries=int(getattr(self.settings, "max_truncated_response_retries", 2)),
            max_malformed_response_retries=int(getattr(self.settings, "max_malformed_response_retries", 2)),
            max_consecutive_text_replies=int(getattr(self.settings, "max_consecutive_text_replies", 2)),
            max_stagnation_interventions=int(getattr(self.settings, "max_stagnation_interventions", 2)),
            max_transient_provider_retries=int(getattr(self.settings, "max_transient_provider_retries", 1)),
            max_total_recovery_attempts=int(getattr(self.settings, "max_total_recovery_attempts", 8)),
            max_planner_replans=(
                int(getattr(self.settings, "max_planner_replans", 1))
                if getattr(self.settings, "enable_planner_replanning", False)
                else 0
            ),
        )

        if resume_checkpoint is not None:
            step = int(resume_checkpoint.current_step)
            tool_records: List[ToolExecutionRecord] = [
                ToolExecutionRecord.model_validate(item)
                for item in resume_checkpoint.tool_executions
            ]
            run_call_info: Dict[str, Dict[str, Any]] = {}
            consecutive_text_replies = int(resume_checkpoint.consecutive_text_replies)
            finish_rejections = int(resume_checkpoint.finish_rejections)
            completion_requested_flag = any(
                r.tool_name == "finish_task" for r in tool_records
            )

            if resume_checkpoint.recovery_tracker_state:
                budget = RecoveryBudgetTracker.from_dict(resume_checkpoint.recovery_tracker_state)
            else:
                budget = RecoveryBudgetTracker(budget_cfg)
            if allow_budget_extension and additional_interventions > 0:
                budget.config = budget.config.model_copy(
                    update={
                        "max_stagnation_interventions": (
                            budget.config.max_stagnation_interventions + additional_interventions
                        ),
                        "max_total_recovery_attempts": (
                            budget.config.max_total_recovery_attempts + additional_interventions
                        ),
                    }
                )

            if resume_checkpoint.stagnation_state:
                detector = StagnationDetector.from_dict(
                    resume_checkpoint.stagnation_state,
                    workspace_root=ws_root,
                )
            else:
                detector = StagnationDetector(workspace_root=ws_root)

            recovery_events: List[Dict[str, Any]] = list(resume_checkpoint.recovery_events)
            total_model_invocations = int(resume_checkpoint.total_model_invocations)
            base_max_inv = int(resume_checkpoint.max_model_invocations)
            extra_steps = max(0, effective_max_steps - int(resume_checkpoint.execution_config.max_agent_steps))
            extra_rec = additional_interventions if allow_budget_extension else 0
            max_model_invocations = max(
                effective_max_steps + int(budget.config.max_total_recovery_attempts),
                base_max_inv + extra_steps + extra_rec,
            )
            plan_dict: Optional[Dict[str, Any]] = (
                dict(resume_checkpoint.task_plan)
                if resume_checkpoint.task_plan is not None
                else None
            )
            model_invocations: List[Dict[str, Any]] = list(resume_checkpoint.model_invocations)
            if resume_checkpoint.verification_evidence is not None:
                evidence_registry = VerificationEvidenceRegistry.model_validate(
                    resume_checkpoint.verification_evidence
                )
            else:
                evidence_registry = VerificationEvidenceRegistry()
            if resume_checkpoint.verification_plan is not None:
                self._active_verification_plan = VerificationPlan.model_validate(
                    resume_checkpoint.verification_plan
                )
        else:
            step = 0
            tool_records = []
            run_call_info = {}
            consecutive_text_replies = 0
            finish_rejections = 0
            completion_requested_flag = False
            budget = RecoveryBudgetTracker(budget_cfg)
            detector = StagnationDetector(
                window_size=int(getattr(self.settings, "stagnation_window_size", 12)),
                max_duplicate_actions=int(getattr(self.settings, "max_duplicate_actions", 2)),
                max_noop_edits=int(getattr(self.settings, "max_noop_edits", 2)),
                max_readonly_stagnation_calls=int(getattr(self.settings, "max_readonly_stagnation_calls", 3)),
                workspace_root=ws_root,
            )
            recovery_events = []
            total_model_invocations = 0
            max_model_invocations = effective_max_steps + int(budget_cfg.max_total_recovery_attempts)
            plan_dict = None
            model_invocations = []
            evidence_registry = VerificationEvidenceRegistry()

        self._active_evidence_registry = evidence_registry
        self._active_expected_deliverables = None

        pending_recovery_guidance: Optional[str] = None
        active_stagnation_type: Optional[str] = None
        active_stagnation_summary: Optional[Dict[str, Any]] = None
        latest_verification_summary: Optional[str] = None
        pending_ckpt_op: Optional[CheckpointPendingOperation] = None
        registered_tool_names = [t.name for t in self.registry.list_tools()]

        is_dual = (
            resume_checkpoint.architecture == "dual_model"
            if resume_checkpoint is not None
            else bool(getattr(self.settings, "dual_model", False))
        )
        architecture = "dual_model" if is_dual else "single_model"
        active_router = (
            self.router
            if self.router is not None
            else ModelRoleRouter(self.provider, self.settings)
        )
        execution_role = ModelRole.CODER if is_dual else ModelRole.SINGLE
        coder_model_name = (
            (resume_checkpoint.coder_model or resume_checkpoint.model_name)
            if resume_checkpoint is not None
            else active_router.resolve_model(execution_role)
        )
        planner_model_name = (
            resume_checkpoint.planner_model
            if resume_checkpoint is not None
            else (active_router.resolve_model(ModelRole.PLANNER) if is_dual else None)
        )
        active_planner: Optional[TaskPlanner] = None

        configured_models_map: Dict[str, Optional[str]] = (
            {
                "planner": planner_model_name,
                "coder": coder_model_name,
            }
            if is_dual
            else {"single": coder_model_name}
        )
        configured_limits_map: Dict[str, Optional[int]] = {
            "num_ctx": getattr(self.settings, "num_ctx", None),
            "max_tokens": getattr(self.settings, "max_tokens", None),
            "planner_max_tokens": getattr(self.settings, "planner_max_tokens", None) if is_dual else None,
            "coder_max_tokens": getattr(self.settings, "effective_coder_max_tokens", None) if is_dual else None,
        }

        if resume_checkpoint is not None:
            budget_ext_flag = bool(
                allow_budget_extension
                and (
                    effective_max_steps > int(resume_checkpoint.execution_config.max_agent_steps)
                    or additional_interventions > 0
                )
            )
            if resume_checkpoint.metrics_state is not None:
                collector = TelemetryCollector.from_state(
                    resume_checkpoint.metrics_state,
                    budget_extended=budget_ext_flag,
                )
            else:
                collector = TelemetryCollector.from_phase5_checkpoint(
                    resume_checkpoint,
                    configured_limits=configured_limits_map,
                    budget_extended=budget_ext_flag,
                )
        else:
            init_fp: Optional[Dict[str, str]] = None
            if ws_root is not None:
                try:
                    init_fp, _, _ = collect_scoped_fingerprints(
                        ws_root,
                        max_files=int(getattr(self.settings, "max_fingerprint_files", 500)),
                        max_file_bytes=int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024)),
                    )
                except Exception:
                    init_fp = None
            collector = TelemetryCollector(
                run_id=run_id,
                execution_mode=architecture,
                configured_models=configured_models_map,
                configured_limits=configured_limits_map,
                task_summary=authoritative_task,
                workspace_root=str(ws_root) if ws_root is not None else None,
                initial_file_fingerprints=init_fp,
            )

        self._active_collector = collector
        if self.tracer is not None:
            self.tracer.session_id = collector.session_id
            self.tracer.on_write_error = collector.record_trace_write_failure
            collector.on_event = self.tracer.record_event

        def _record_planner_invocations(invs: Sequence[Dict[str, Any]], plan_succeeded: bool) -> None:
            for item in invs:
                inv_id = str(item.get("invocation_id") or f"plan_{uuid.uuid4().hex[:10]}")
                pt = item.get("provider_timing") if isinstance(item.get("provider_timing"), dict) else {}
                rec_ok = bool(item.get("succeeded", plan_succeeded and item.get("error") is None))
                mod_id = str(item.get("model") or planner_model_name or "")
                collector.record_model_invocation(
                    invocation_id=inv_id,
                    role=ModelRole.PLANNER.value,
                    configured_model=planner_model_name or mod_id or "planner",
                    reported_model=mod_id or None,
                    step=0,
                    is_recovery_regeneration=bool(item.get("is_recovery_regeneration", False)),
                    is_planning=True,
                    succeeded=rec_ok,
                    empty_response=bool(item.get("empty_response", False)),
                    truncated_response=bool(item.get("truncated_response", False)),
                    finish_reason=item.get("finish_reason"),
                    prompt_tokens_reported=item.get("prompt_tokens"),
                    completion_tokens_reported=item.get("completion_tokens"),
                    request_latency_seconds=item.get("latency_seconds"),
                    provider_total_duration_seconds=pt.get("total_duration_seconds") if pt else None,
                    provider_load_duration_seconds=pt.get("load_duration_seconds") if pt else None,
                    provider_prompt_eval_duration_seconds=pt.get("prompt_eval_duration_seconds") if pt else None,
                    provider_eval_duration_seconds=pt.get("eval_duration_seconds") if pt else None,
                    error_message=item.get("error"),
                )
                if rec_ok:
                    self._emit_telemetry_event(
                        ExecutionEventType.MODEL_REQUEST_FINISHED,
                        step=0,
                        model_role=ModelRole.PLANNER.value,
                        model_id=mod_id or None,
                        invocation_id=inv_id,
                        duration_seconds=item.get("latency_seconds"),
                    )
                else:
                    self._emit_telemetry_event(
                        ExecutionEventType.MODEL_REQUEST_FAILED,
                        step=0,
                        model_role=ModelRole.PLANNER.value,
                        model_id=mod_id or None,
                        invocation_id=inv_id,
                        duration_seconds=item.get("latency_seconds"),
                        metadata={"error": item.get("error")},
                    )

        def _populate_verification_fields(res: AgentResult) -> None:
            ver_mode = "verify" if self.require_verification else "no_verify"
            eval_obj = self._last_verification_evaluation
            plan_obj = self._active_verification_plan
            res.verification_mode = ver_mode
            if ws_root is not None:
                res.workspace_root = str(ws_root)
            if eval_obj is not None:
                res.detected_technology = eval_obj.technology.value
                res.verification_scope = eval_obj.verification_scope
                res.overall_verification_status = eval_obj.overall_status.value
                res.verification_counts = {
                    "required": eval_obj.required_checks,
                    "executed": eval_obj.executed_checks,
                    "passed": eval_obj.passed_checks,
                    "failed": eval_obj.failed_checks,
                    "skipped_or_unavailable": eval_obj.skipped_or_unavailable_checks,
                    "stale": eval_obj.stale_evidence_count,
                }
            elif plan_obj is not None:
                res.detected_technology = plan_obj.technology.value
                res.verification_scope = (
                    "disabled (--no-verify)" if not self.require_verification else plan_obj.technology.value
                )
            elif ws_root is not None:
                try:
                    det = detect_project_technology(ws_root)
                    res.detected_technology = det.technology.value
                except Exception:
                    pass

            if evidence_registry.records:
                res.verification_checks = [
                    r.model_dump(mode="json") for r in evidence_registry.records
                ]
                if not res.verification_counts:
                    passed_c = sum(1 for r in evidence_registry.records if r.status == CheckStatus.PASSED)
                    failed_c = sum(1 for r in evidence_registry.records if r.status == CheckStatus.FAILED)
                    stale_c = sum(
                        1
                        for r in evidence_registry.records
                        if r.status == CheckStatus.STALE or r.freshness == EvidenceFreshness.STALE
                    )
                    skip_c = sum(
                        1
                        for r in evidence_registry.records
                        if r.status in (CheckStatus.SKIPPED, CheckStatus.UNAVAILABLE)
                    )
                    res.verification_counts = {
                        "required": len(plan_obj.checks) if plan_obj is not None else len(evidence_registry.records),
                        "executed": len(evidence_registry.records),
                        "passed": passed_c,
                        "failed": failed_c,
                        "skipped_or_unavailable": skip_c,
                        "stale": stale_c,
                    }
                    if res.overall_verification_status is None:
                        if failed_c > 0:
                            res.overall_verification_status = OverallVerificationStatus.FAILED.value
                        elif not self.require_verification:
                            res.overall_verification_status = OverallVerificationStatus.UNVERIFIED.value
            elif res.overall_verification_status is None:
                res.overall_verification_status = OverallVerificationStatus.UNVERIFIED.value

            if res.completion_outcome is None:
                if res.status == AgentStatus.COMPLETED:
                    if res.overall_verification_status == OverallVerificationStatus.PARTIALLY_VERIFIED.value:
                        res.completion_outcome = CompletionOutcome.DELIVERED_PARTIALLY_VERIFIED.value
                    elif res.verified:
                        res.completion_outcome = CompletionOutcome.DELIVERED_VERIFIED.value
                    else:
                        res.completion_outcome = CompletionOutcome.DELIVERED_UNVERIFIED.value
                elif res.status == AgentStatus.BLOCKED:
                    if pending_ckpt_op is not None and pending_ckpt_op.status == "policy_denied":
                        res.completion_outcome = CompletionOutcome.STOPPED_BY_POLICY.value
                    else:
                        res.completion_outcome = CompletionOutcome.BLOCKED_AUTHORIZATION.value
                elif res.status == AgentStatus.STALLED:
                    res.completion_outcome = CompletionOutcome.STALLED.value
                elif res.status in (AgentStatus.CANCELLED, AgentStatus.INTERRUPTED):
                    res.completion_outcome = CompletionOutcome.CANCELLED.value
                elif res.status in (AgentStatus.MAX_STEPS_EXCEEDED, AgentStatus.INCOMPLETE):
                    res.completion_outcome = CompletionOutcome.PARTIALLY_DELIVERED.value
                else:
                    res.completion_outcome = CompletionOutcome.FAILED.value

        def _make_checkpoint(
            terminal_status: str,
            terminal_reason: Optional[str],
            is_resumable: bool,
            pending_op: Optional[CheckpointPendingOperation] = None,
        ) -> TaskCheckpoint:
            assert ws_root is not None
            fp_map: Dict[str, str] = {}
            fp_complete = True
            if self._active_verification_plan is not None or evidence_registry.records:
                try:
                    fp_map, fp_complete, _ = collect_scoped_fingerprints(
                        ws_root,
                        max_files=int(getattr(self.settings, "max_fingerprint_files", 500)),
                        max_file_bytes=int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024)),
                    )
                except Exception:
                    fp_complete = False
            else:
                try:
                    fp_map, fp_complete, _ = collect_scoped_fingerprints(
                        ws_root,
                        max_files=int(getattr(self.settings, "max_fingerprint_files", 500)),
                        max_file_bytes=int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024)),
                    )
                except Exception:
                    fp_complete = False

            prov_cfg = CheckpointProviderConfig(
                llm_provider=self.settings.llm_provider,
                ollama_base_url=sanitize_provider_url(self.settings.ollama_base_url),
                request_timeout=self.settings.request_timeout,
                num_ctx=self.settings.num_ctx,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                planner_temperature=self.settings.planner_temperature,
                coder_temperature=self.settings.coder_temperature,
                planner_max_tokens=self.settings.planner_max_tokens,
                coder_max_tokens=self.settings.coder_max_tokens,
                planner_timeout=self.settings.planner_timeout,
                planner_thinking=self.settings.planner_thinking,
                coder_thinking=self.settings.coder_thinking,
                single_thinking=self.settings.single_thinking,
                model_thinking=dict(self.settings.model_thinking),
            )
            exec_cfg = CheckpointExecutionConfig(
                max_agent_steps=effective_max_steps,
                shell_timeout=self.settings.shell_timeout,
                require_verification=self.require_verification,
                enable_finish_tool=self.settings.enable_finish_tool,
                enable_syntax_validation=self.settings.enable_syntax_validation,
                syntax_validation_timeout=self.settings.syntax_validation_timeout,
                max_search_results=self.settings.max_search_results,
                max_consecutive_text_replies=self.settings.max_consecutive_text_replies,
                max_finish_rejections=self.settings.max_finish_rejections,
                max_tool_output_chars=self.settings.max_tool_output_chars,
            )
            return TaskCheckpoint(
                schema_version=CHECKPOINT_SCHEMA_VERSION,
                run_id=run_id,
                original_task=authoritative_task,
                workspace_root=str(ws_root),
                architecture=architecture,
                model_name=self.settings.model_name,
                planner_model=planner_model_name,
                coder_model=coder_model_name,
                provider_config=prov_cfg,
                execution_config=exec_cfg,
                task_plan=plan_dict,
                context=self.context.to_dict(),
                tool_executions=[r.model_dump(mode="json") for r in tool_records],
                current_step=step,
                total_model_invocations=total_model_invocations,
                max_model_invocations=max_model_invocations,
                model_invocations=list(model_invocations),
                finish_rejections=finish_rejections,
                consecutive_text_replies=consecutive_text_replies,
                recovery_tracker_state=budget.to_dict(),
                recovery_events=list(recovery_events),
                stagnation_state=detector.to_dict(),
                metrics_state=collector.to_state(),
                workspace_fingerprints=fp_map,
                fingerprint_complete=fp_complete,
                verification_plan=(
                    self._active_verification_plan.model_dump(mode="json")
                    if self._active_verification_plan is not None
                    else None
                ),
                verification_evidence=evidence_registry.model_dump(mode="json"),
                pending_operation=pending_op,
                terminal_status=terminal_status,
                terminal_reason=terminal_reason,
                is_resumable=is_resumable,
                created_at=(
                    resume_checkpoint.created_at
                    if resume_checkpoint is not None
                    else datetime.now(timezone.utc).isoformat()
                ),
            )

        def _handle_terminal_checkpoint(intended_result: AgentResult) -> None:
            nonlocal pending_ckpt_op
            _populate_verification_fields(intended_result)
            if ckpt_mgr is None:
                intended_result.is_resumable = False
                return

            if intended_result.status == AgentStatus.COMPLETED:
                done_ckpt = _make_checkpoint(
                    terminal_status="completed",
                    terminal_reason=intended_result.final_response,
                    is_resumable=False,
                    pending_op=None,
                )
                arch_path = ckpt_mgr.finalize_on_completion(
                    done_ckpt,
                    clear_on_complete=bool(getattr(self.settings, "clear_checkpoint_on_complete", True)),
                    archive_completed=bool(getattr(self.settings, "archive_completed_checkpoints", False)),
                )
                intended_result.is_resumable = False
                intended_result.resume_command = None
                if arch_path is not None:
                    intended_result.checkpoint_path = str(arch_path)
                elif not getattr(self.settings, "clear_checkpoint_on_complete", True):
                    intended_result.checkpoint_path = str(ckpt_mgr.checkpoint_path)
                return

            if intended_result.status in (
                AgentStatus.CANCELLED,
                AgentStatus.INTERRUPTED,
            ) and pending_ckpt_op is None:
                for r in reversed(tool_records):
                    if r.execution_started and not r.executed:
                        call_meta = run_call_info.get(r.tool_call_id or "", {})
                        pending_ckpt_op = CheckpointPendingOperation(
                            status="uncertain_interrupted",
                            tool_call_id=r.tool_call_id,
                            tool_name=r.tool_name,
                            arguments=dict(r.arguments or {}),
                            step=r.step,
                            is_mutating=(r.tool_name in MUTATING_TOOLS or r.tool_name == "run_command"),
                            before_fingerprint=call_meta.get("before_fingerprint"),
                            reason="Tool execution was interrupted before completion; workspace inspection required before retry.",
                        )
                        break

            resumable = intended_result.status in (
                AgentStatus.BLOCKED,
                AgentStatus.CANCELLED,
                AgentStatus.INTERRUPTED,
                AgentStatus.MAX_STEPS_EXCEEDED,
                AgentStatus.STALLED,
                AgentStatus.INCOMPLETE,
            )
            if (
                pending_ckpt_op is not None
                and pending_ckpt_op.status in ("policy_denied", "denied_by_user")
            ):
                resumable = False

            ckpt_obj = _make_checkpoint(
                terminal_status=intended_result.status.value,
                terminal_reason=intended_result.error_message,
                is_resumable=resumable,
                pending_op=pending_ckpt_op,
            )
            save_t0 = time.perf_counter()
            try:
                saved_path = ckpt_mgr.save_checkpoint(ckpt_obj)
                save_dur = max(0.0, time.perf_counter() - save_t0)
                collector.record_checkpoint_save(
                    success=True,
                    duration_seconds=save_dur,
                    step=step,
                )
            except Exception as save_err:
                save_dur = max(0.0, time.perf_counter() - save_t0)
                collector.record_checkpoint_save(
                    success=False,
                    duration_seconds=save_dur,
                    step=step,
                    error=str(save_err),
                )
                raise
            # Re-read actual saved state (e.g. secret detection may have marked is_resumable=False)
            try:
                persisted = json.loads(saved_path.read_text(encoding="utf-8"))
                actual_resumable = bool(persisted.get("is_resumable", False))
            except Exception:
                actual_resumable = False

            intended_result.checkpoint_path = str(saved_path)
            intended_result.is_resumable = actual_resumable
            if actual_resumable and ws_root is not None:
                intended_result.resume_command = f'yok run --resume --workspace "{ws_root}"'
            else:
                intended_result.resume_command = None

        def _handle_terminal_metrics(intended_result: AgentResult) -> None:
            if ws_root is not None:
                try:
                    fin_fp, _, _ = collect_scoped_fingerprints(
                        ws_root,
                        max_files=int(getattr(self.settings, "max_fingerprint_files", 500)),
                        max_file_bytes=int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024)),
                    )
                    collector.set_filesystem_baselines(final_fingerprints=fin_fp)
                except Exception:
                    pass

            if intended_result.status in (
                AgentStatus.CANCELLED,
                AgentStatus.INTERRUPTED,
                AgentStatus.BLOCKED,
            ):
                collector.mark_open_episodes_status("unknown")
                if intended_result.status in (AgentStatus.CANCELLED, AgentStatus.INTERRUPTED):
                    collector.record_interrupted_session()
                    self._emit_telemetry_event(
                        ExecutionEventType.RUN_INTERRUPTED,
                        step=intended_result.steps_executed,
                        metadata={"status": intended_result.status.value},
                    )
            else:
                self._emit_telemetry_event(
                    ExecutionEventType.RUN_FINISHED,
                    step=intended_result.steps_executed,
                    metadata={
                        "status": intended_result.status.value,
                        "completion_outcome": intended_result.completion_outcome,
                        "verified": intended_result.verified,
                    },
                )

            if not self.enable_metrics:
                intended_result.metrics = None
                intended_result.metrics_path = None
                return

            plan_chks = (
                self._active_verification_plan.checks
                if self._active_verification_plan is not None
                else []
            )

            def _build_snapshot() -> Any:
                return collector.build_run_metrics(
                    terminal_status=intended_result.status.value,
                    completion_outcome=intended_result.completion_outcome,
                    steps_executed=intended_result.steps_executed,
                    authorized_step_budget=effective_max_steps,
                    total_recovery_attempts=budget.total_recovery_attempts,
                    max_model_invocations=max_model_invocations,
                    max_total_recovery_attempts=budget.config.max_total_recovery_attempts,
                    detected_technology=intended_result.detected_technology,
                    verification_mode=intended_result.verification_mode,
                    verification_scope=intended_result.verification_scope,
                    overall_verification_status=intended_result.overall_verification_status,
                    independently_verified=intended_result.verified,
                    verification_plan_checks=plan_chks,
                    verification_records=evidence_registry.records,
                    is_terminal=True,
                )

            run_metrics_obj = _build_snapshot()
            exported_path: Optional[Path] = None

            if self.metrics_dir is not None:
                try:
                    exported_path = persist_session_metrics(run_metrics_obj, self.metrics_dir)
                except TelemetryError as err:
                    collector.record_metrics_export_failure(str(err))
                    run_metrics_obj = _build_snapshot()

            if self.metrics_json_path is not None:
                try:
                    exported_path = save_run_metrics(
                        run_metrics_obj,
                        self.metrics_json_path,
                        overwrite=self.metrics_overwrite,
                    )
                except TelemetryError as err:
                    collector.record_metrics_export_failure(str(err))
                    run_metrics_obj = _build_snapshot()

            if exported_path is not None:
                intended_result.metrics_path = str(exported_path)
            intended_result.metrics = run_metrics_obj.model_dump(mode="json")

        def _build_result(**kwargs: Any) -> AgentResult:
            res = AgentResult(
                task=authoritative_task,
                architecture=architecture,
                planner_model=planner_model_name,
                coder_model=coder_model_name,
                plan=plan_dict,
                model_invocations=list(model_invocations),
                recovery_attempts=budget.total_recovery_attempts,
                recovery_events=list(recovery_events),
                stagnation_type=active_stagnation_type,
                stagnation_summary=active_stagnation_summary,
                files_modified=list(detector.modified_files),
                verification_summary=latest_verification_summary,
                workspace_root=str(ws_root) if ws_root is not None else None,
                **kwargs,
            )
            _populate_verification_fields(res)
            return res

        self._terminal_checkpoint_handler = _handle_terminal_checkpoint
        self._terminal_metrics_handler = _handle_terminal_metrics
        try:
            if self.tracer is not None:
                self.tracer.start_run(
                    authoritative_task,
                    architecture=architecture,
                    planner_model=planner_model_name,
                    coder_model=coder_model_name,
                    session_id=collector.session_id,
                )
            self._emit_telemetry_event(
                ExecutionEventType.RUN_STARTED,
                step=step,
                metadata={
                    "architecture": architecture,
                    "resumed": resume_checkpoint is not None,
                    "require_verification": self.require_verification,
                },
            )

            should_preflight = (
                self.validate_models_before_run
                if self.validate_models_before_run is not None
                else is_dual
            )
            if should_preflight:
                try:
                    active_router.validate_models(dual_model=is_dual)
                except (
                    ProviderConnectionError,
                    ProviderError,
                    ConfigurationError,
                    YokAIError,
                ) as err:
                    intended_result = _build_result(
                        status=AgentStatus.ERROR,
                        steps_executed=step,
                        tool_executions=tool_records,
                        error_message=str(err),
                    )
                    self._terminal_result = intended_result
                    return self._finalize_terminal(
                        intended_result=intended_result,
                        drain_message=f"Execution aborted due to model availability error: {err}",
                        terminal_message=f"Task aborted: {err}",
                        tool_records=tool_records,
                        step=step,
                        run_call_info=run_call_info,
                    )

            if resume_checkpoint is None:
                coder_prompt = authoritative_task
                if is_dual:
                    ws_context = (
                        collect_read_only_workspace_context(ws_root)
                        if ws_root is not None
                        else ""
                    )
                    active_planner = (
                        self.planner
                        if self.planner is not None
                        else TaskPlanner(router=active_router)
                    )
                    try:
                        planning_result = active_planner.plan_with_metadata(
                            authoritative_task,
                            workspace_context=ws_context,
                        )
                    except (
                        ProviderConnectionError,
                        ProviderError,
                        PlanValidationError,
                        ConfigurationError,
                        YokAIError,
                    ) as err:
                        partial_invocations = getattr(active_planner, "last_invocations", None)
                        if partial_invocations:
                            model_invocations.extend(partial_invocations)
                            _record_planner_invocations(partial_invocations, False)
                        self._emit_telemetry_event(
                            ExecutionEventType.PLAN_REJECTED,
                            step=0,
                            model_role=ModelRole.PLANNER.value,
                            model_id=planner_model_name,
                            metadata={"error": str(err)[:200]},
                        )
                        intended_result = _build_result(
                            status=AgentStatus.ERROR,
                            steps_executed=0,
                            tool_executions=tool_records,
                            error_message=str(err),
                        )
                        self._terminal_result = intended_result
                        return self._finalize_terminal(
                            intended_result=intended_result,
                            drain_message=f"Execution aborted due to planning failure: {err}",
                            terminal_message=f"Task aborted: Planning failed: {err}",
                            tool_records=tool_records,
                            step=0,
                            run_call_info=run_call_info,
                        )

                    plan_dict = planning_result.plan.model_dump(mode="json")
                    # Preserve advisory nature of TaskPlan (expected_deliverables is guidance only, not a hard block)
                    model_invocations.extend(planning_result.invocations)
                    _record_planner_invocations(planning_result.invocations, True)
                    self._emit_telemetry_event(
                        ExecutionEventType.PLAN_CREATED,
                        step=0,
                        model_role=ModelRole.PLANNER.value,
                        model_id=planning_result.model,
                        duration_seconds=planning_result.total_latency_seconds,
                        metadata={
                            "attempts": planning_result.attempts,
                            "steps_count": len(planning_result.plan.steps),
                        },
                    )
                    if self.tracer is not None:
                        self.tracer.record_planning(
                            model=planning_result.model,
                            attempts=planning_result.attempts,
                            plan=plan_dict,
                            prompt_tokens=planning_result.prompt_tokens,
                            completion_tokens=planning_result.completion_tokens,
                            total_latency_seconds=planning_result.total_latency_seconds,
                            invocations=planning_result.invocations,
                        )
                    coder_prompt = build_coder_task_prompt(
                        authoritative_task, plan=planning_result.plan
                    )

                # Commit initial user message exactly once
                self.context.add_user_message(coder_prompt)
            else:
                # Resumed run: preserve authoritative saved TaskPlan and context; check freshness and pending ops
                resume_notes: List[str] = [
                    f"[Checkpoint Resume] Restored run '{run_id}' at step {step}/{effective_max_steps}."
                ]
                if detector.modified_files:
                    resume_notes.append(
                        "Existing modified/created files tracked: " + ", ".join(detector.modified_files)
                    )
                if ws_root is not None:
                    evidence_registry.refresh_freshness(
                        ws_root,
                        max_files=int(getattr(self.settings, "max_fingerprint_files", 500)),
                        max_file_bytes=int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024)),
                    )
                    stale_msgs = [
                        r.stale_reason
                        for r in evidence_registry.records
                        if r.freshness == EvidenceFreshness.STALE and r.stale_reason
                    ]
                    if stale_msgs:
                        self._emit_telemetry_event(
                            ExecutionEventType.VERIFICATION_INVALIDATED,
                            step=step,
                            metadata={"reasons": stale_msgs[:3]},
                        )
                        resume_notes.append(
                            "External workspace changes detected since checkpoint save invalidated prior "
                            "verification evidence: " + "; ".join(stale_msgs[:3])
                        )

                saved_pending = resume_checkpoint.pending_operation
                if saved_pending is not None:
                    if saved_pending.status == "awaiting_approval":
                        pending_name = saved_pending.tool_name
                        pending_args = dict(saved_pending.arguments or {})
                        pending_tid = saved_pending.tool_call_id or f"resume_tc_{uuid.uuid4().hex[:8]}"
                        collector.record_tool_requested(pending_tid, pending_name, max(1, step))
                        # Re-evaluate against current ApprovalPolicy (never trust stale approval)
                        is_auth, app_val, approval_msg = self._request_approval(
                            pending_name, pending_args, pending_tid, max(1, step)
                        )
                        policy_dec = self._last_policy_decision
                        collector.record_tool_approval(
                            pending_tid,
                            pending_name,
                            max(1, step),
                            policy_decision=policy_dec.decision.value if policy_dec else None,
                            approved=app_val,
                            approval_wait_seconds=self._last_approval_wait_seconds,
                            reason=approval_msg,
                        )
                        if policy_dec is not None and policy_dec.decision == ApprovalDecision.DENY:
                            collector.record_tool_outcome(
                                pending_tid,
                                pending_name,
                                max(1, step),
                                executed=False,
                                is_error=True,
                                error_category=ToolErrorCategory.POLICY_DENIED.value,
                                output=approval_msg,
                            )
                            pending_ckpt_op = CheckpointPendingOperation(
                                status="policy_denied",
                                tool_call_id=pending_tid,
                                tool_name=pending_name,
                                arguments=pending_args,
                                step=max(1, step),
                                risk_class=policy_dec.risk_class.value,
                                rule_id=policy_dec.rule_id,
                                is_mutating=saved_pending.is_mutating,
                                reason=approval_msg,
                            )
                            tool_records.append(
                                ToolExecutionRecord(
                                    step=max(1, step),
                                    tool_name=pending_name,
                                    tool_call_id=pending_tid,
                                    arguments=pending_args,
                                    output=f"Error: Tool '{pending_name}' blocked by policy ({approval_msg}).",
                                    is_error=True,
                                    approved=False,
                                    execution_started=False,
                                    executed=False,
                                    approval_decision=ApprovalDecision.DENY.value,
                                    error_category=ToolErrorCategory.POLICY_DENIED.value,
                                )
                            )
                            intended_result = _build_result(
                                status=AgentStatus.BLOCKED,
                                steps_executed=step,
                                tool_executions=tool_records,
                                error_message=f"Pending operation '{pending_name}' denied by security policy: {approval_msg}",
                                completion_requested=completion_requested_flag,
                                completion_accepted=False,
                                verified=False,
                                completion_outcome=CompletionOutcome.STOPPED_BY_POLICY.value,
                            )
                            self._terminal_result = intended_result
                            return self._finalize_terminal(
                                intended_result=intended_result,
                                drain_message=f"Execution blocked by security policy: {approval_msg}",
                                terminal_message=f"Task stopped by security policy: {approval_msg}",
                                tool_records=tool_records,
                                step=step,
                                run_call_info=run_call_info,
                            )
                        elif not is_auth:
                            if app_val is False:
                                collector.record_tool_outcome(
                                    pending_tid,
                                    pending_name,
                                    max(1, step),
                                    executed=False,
                                    is_error=True,
                                    error_category=ToolErrorCategory.APPROVAL_DENIED.value,
                                    output=approval_msg,
                                )
                                # User denied authorization on resume; do not silently escalate
                                pending_ckpt_op = CheckpointPendingOperation(
                                    status="denied_by_user",
                                    tool_call_id=pending_tid,
                                    tool_name=pending_name,
                                    arguments=pending_args,
                                    step=max(1, step),
                                    risk_class=policy_dec.risk_class.value if policy_dec else None,
                                    rule_id=policy_dec.rule_id if policy_dec else None,
                                    is_mutating=saved_pending.is_mutating,
                                    reason=approval_msg,
                                )
                                blk_msg = f"Authorization explicitly denied on resume for '{pending_name}': {approval_msg}"
                            else:
                                # Callback still unavailable -> save waiting checkpoint without executing
                                pending_ckpt_op = saved_pending.model_copy(deep=True)
                                blk_msg = f"Authorization required for '{pending_name}' before execution can continue: {approval_msg}"

                            intended_result = _build_result(
                                status=AgentStatus.BLOCKED,
                                steps_executed=step,
                                tool_executions=tool_records,
                                error_message=blk_msg,
                                completion_requested=completion_requested_flag,
                                completion_accepted=False,
                                verified=False,
                                completion_outcome=CompletionOutcome.BLOCKED_AUTHORIZATION.value,
                            )
                            self._terminal_result = intended_result
                            return self._finalize_terminal(
                                intended_result=intended_result,
                                drain_message=blk_msg,
                                terminal_message=blk_msg,
                                tool_records=tool_records,
                                step=step,
                                run_call_info=run_call_info,
                            )
                        else:
                            # Authorized on resume: validate strictly through ToolRegistry schema & execute once
                            tool_obj = self.registry.get(pending_name)
                            if tool_obj.args_schema is not None:
                                tool_obj.validate_arguments(pending_args)

                            target_arg = (
                                str(pending_args.get("path"))
                                if pending_args.get("path") is not None
                                else None
                            )
                            res_before_fp = detector.fingerprint_target(target_arg)

                            if (
                                self.context.get_last_message() is not None
                                and self.context.get_last_message().role == Role.USER
                            ):
                                # Open user turn exists; close cleanly before starting resumed authorized call turn
                                self.context.add_assistant_message(
                                    content="Resuming paused tool call with fresh authorization.",
                                    tool_calls=[
                                        ToolCall(
                                            id=pending_tid,
                                            function={"name": pending_name, "arguments": pending_args},
                                        )
                                    ],
                                )
                            else:
                                self.context.add_user_message(
                                    f"[Checkpoint Resume] Authorization granted for pending tool '{pending_name}'."
                                )
                                self.context.add_assistant_message(
                                    content="Executing newly authorized tool operation.",
                                    tool_calls=[
                                        ToolCall(
                                            id=pending_tid,
                                            function={"name": pending_name, "arguments": pending_args},
                                        )
                                    ],
                                )

                            run_call_info[pending_tid] = {
                                "call": ToolCall(
                                    id=pending_tid,
                                    function={"name": pending_name, "arguments": pending_args},
                                ),
                                "approved": app_val,
                                "execution_started": True,
                                "executed": False,
                                "is_error": None,
                                "output": None,
                                "step": max(1, step),
                                "before_fingerprint": (
                                    res_before_fp.model_dump(mode="json")
                                    if res_before_fp is not None
                                    else None
                                ),
                            }
                            collector.record_tool_started(pending_tid, pending_name, max(1, step))
                            try:
                                res_out = self.registry.execute(pending_name, pending_args)
                                res_err = False
                            except ToolError as err:
                                res_out = f"Error: Tool '{pending_name}' failed: {err}"
                                res_err = True

                            res_meta: Optional[ToolExecutionOutcome] = getattr(
                                self.registry, "last_result", None
                            )
                            if res_meta is not None and res_meta.tool_name != pending_name:
                                res_meta = None
                            res_exit = (
                                res_meta.exit_code
                                if (res_meta is not None and res_meta.exit_code is not None)
                                else (extract_command_exit_code(res_out) if pending_name == "run_command" else None)
                            )
                            res_err_cat = (
                                res_meta.error_category.value
                                if (
                                    res_meta is not None
                                    and res_meta.error_category != ToolErrorCategory.NONE
                                )
                                else None
                            )
                            res_dur = res_meta.duration_seconds if res_meta is not None else None
                            res_trunc = res_meta.truncated if res_meta is not None else False
                            res_syntax = res_meta.syntax_status if res_meta is not None else None
                            res_after_fp = detector.fingerprint_target(target_arg)
                            res_cmd = str(pending_args.get("command") or "")
                            res_is_ver = pending_name == "run_command" and is_verification_command(res_cmd)
                            collector.record_tool_outcome(
                                pending_tid,
                                pending_name,
                                max(1, step),
                                executed=True,
                                is_error=res_err,
                                error_category=res_err_cat,
                                duration_seconds=res_dur,
                                truncated=bool(res_trunc),
                                path=target_arg,
                                output=res_out,
                                syntax_status=res_syntax,
                                is_verification_cmd=res_is_ver,
                            )
                            if res_is_ver and not res_err and res_exit == 0:
                                collector.resolve_verification_episodes(step=max(1, step))
                            res_stagn = detector.observe(
                                step=max(1, step),
                                tool_name=pending_name,
                                arguments=pending_args,
                                success=not res_err,
                                output=res_out,
                                exit_code=res_exit,
                                is_verification=res_is_ver,
                                before_fingerprint=res_before_fp,
                                after_fingerprint=res_after_fp,
                            )
                            if res_stagn.progress_made:
                                collector.record_progress_event()
                            if pending_name == "run_command" and ws_root is not None:
                                fp_cur, fp_ok, _ = collect_scoped_fingerprints(ws_root)
                                evidence_registry.record_command_execution(
                                    command=res_cmd,
                                    cwd=pending_args.get("cwd"),
                                    tool_call_id=pending_tid,
                                    is_error=res_err,
                                    exit_code=res_exit,
                                    output=res_out,
                                    duration_seconds=float(res_meta.duration_seconds) if res_meta else 0.0,
                                    approval_decision=policy_dec.decision.value if policy_dec else None,
                                    workspace_fingerprint=fp_cur,
                                    fingerprint_complete=fp_ok,
                                    technology=(
                                        self._active_verification_plan.technology
                                        if self._active_verification_plan is not None
                                        else detect_project_technology(ws_root).technology
                                    ),
                                )
                            elif pending_name in MUTATING_TOOLS and not res_err and ws_root is not None:
                                prior_fresh = sum(1 for r in evidence_registry.records if r.is_fresh_pass)
                                evidence_registry.refresh_freshness(ws_root)
                                after_fresh = sum(1 for r in evidence_registry.records if r.is_fresh_pass)
                                if after_fresh < prior_fresh:
                                    self._emit_telemetry_event(
                                        ExecutionEventType.VERIFICATION_INVALIDATED,
                                        step=max(1, step),
                                        tool_call_id=pending_tid,
                                        metadata={"tool_name": pending_name, "path": target_arg},
                                    )

                            run_call_info[pending_tid]["executed"] = True
                            run_call_info[pending_tid]["is_error"] = res_err
                            run_call_info[pending_tid]["output"] = res_out
                            run_call_info[pending_tid]["exit_code"] = res_exit
                            self.context.add_tool_result(
                                tool_name=pending_name,
                                content=res_out,
                                tool_call_id=pending_tid,
                            )
                            tool_records.append(
                                ToolExecutionRecord(
                                    step=max(1, step),
                                    tool_name=pending_name,
                                    tool_call_id=pending_tid,
                                    arguments=pending_args,
                                    output=res_out,
                                    is_error=res_err,
                                    approved=app_val,
                                    execution_started=True,
                                    executed=True,
                                    exit_code=res_exit,
                                    approval_decision=policy_dec.decision.value if policy_dec else None,
                                )
                            )
                            resume_notes.append(
                                f"Pending operation '{pending_name}' was authorized and executed on resume "
                                f"({'failed' if res_err else 'succeeded'})."
                            )
                    elif saved_pending.status == "uncertain_interrupted":
                        t_arg = str((saved_pending.arguments or {}).get("path") or "")
                        cur_fp = detector.fingerprint_target(t_arg) if t_arg else None
                        state_desc = "unknown"
                        if saved_pending.before_fingerprint and cur_fp is not None:
                            changed_disk = (
                                saved_pending.before_fingerprint.get("sha256") != cur_fp.sha256
                                or saved_pending.before_fingerprint.get("exists") != cur_fp.exists
                            )
                            state_desc = "modified on disk since interruption" if changed_disk else "unchanged on disk"
                        elif saved_pending.is_mutating:
                            state_desc = "uncertain; inspect files before retrying"
                        resume_notes.append(
                            f"Previous operation '{saved_pending.tool_name}' was interrupted mid-execution ({state_desc}). "
                            "Inspect workspace state first and NEVER blindly replay side effects."
                        )

                resume_msg = "\n".join(resume_notes)
                last_ctx_msg = self.context.get_last_message()
                if (
                    last_ctx_msg is not None
                    and last_ctx_msg.role == Role.ASSISTANT
                    and not last_ctx_msg.tool_calls
                ):
                    self.context.add_user_message(resume_msg)
                else:
                    pending_recovery_guidance = resume_msg

            pending_text_episode_id: Optional[str] = None
            pending_stagnation_episode_ids: List[str] = []

            while step < effective_max_steps:
                step += 1
                step_tool_results: List[Dict[str, Any]] = []

                # Phase 2: Request Preparation
                tool_defs = self.registry.get_definitions()
                role_cfg = active_router.get_role_config(execution_role)
                if pending_recovery_guidance:
                    request = self.context.to_recovery_generation_request(
                        pending_recovery_guidance,
                        tools=tool_defs if tool_defs else None,
                        model=role_cfg.model,
                        temperature=role_cfg.temperature,
                        max_tokens=role_cfg.max_tokens,
                        num_ctx=role_cfg.num_ctx,
                        think=role_cfg.think,
                    )
                    pending_recovery_guidance = None
                else:
                    request = self.context.to_generation_request(
                        tools=tool_defs if tool_defs else None,
                        model=role_cfg.model,
                        temperature=role_cfg.temperature,
                        max_tokens=role_cfg.max_tokens,
                        num_ctx=role_cfg.num_ctx,
                        think=role_cfg.think,
                    )

                def _serialize_req(req_obj: Any) -> Dict[str, Any]:
                    if self.tracer is None:
                        return {}
                    if hasattr(self.provider, "_serialize_request"):
                        try:
                            return self.provider._serialize_request(req_obj)
                        except Exception:
                            return req_obj.model_dump(mode="json")
                    return req_obj.model_dump(mode="json")

                # Phase 3 & 4: Provider Generation + Bounded Response Anomaly Recovery
                req_json: Dict[str, Any] = {}
                response: Optional[GenerationResponse] = None
                resp_json: Dict[str, Any] = {}
                prompt_eval: Optional[int] = None
                eval_tokens: Optional[int] = None
                response_model = coder_model_name
                parsed_tcs: List[Dict[str, Any]] = []
                had_inline_retry = False
                inline_episode_id: Optional[str] = None
                inv_id: Optional[str] = None
                pt_dict: Optional[Dict[str, Any]] = None

                while True:
                    if total_model_invocations >= max_model_invocations:
                        collector.mark_budget_exhausted()
                        budget_err = (
                            f"Agent reached total model invocation limit ({max_model_invocations}) "
                            "during bounded recovery."
                        )
                        intended_result = _build_result(
                            status=AgentStatus.MAX_STEPS_EXCEEDED,
                            steps_executed=step,
                            tool_executions=tool_records,
                            error_message=budget_err,
                            completion_requested=completion_requested_flag,
                            completion_accepted=False,
                            verified=False,
                        )
                        self._terminal_result = intended_result
                        return self._finalize_terminal(
                            intended_result=intended_result,
                            drain_message=f"Execution halted: {budget_err}",
                            terminal_message=f"Task stopped: {budget_err}",
                            tool_records=tool_records,
                            step=step,
                            run_call_info=run_call_info,
                        )

                    req_json = _serialize_req(request)
                    total_model_invocations += 1
                    inv_id = f"inv_{uuid.uuid4().hex[:10]}"
                    pt_dict = None
                    self._emit_telemetry_event(
                        ExecutionEventType.MODEL_REQUEST_STARTED,
                        step=step,
                        model_role=execution_role.value,
                        model_id=coder_model_name,
                        invocation_id=inv_id,
                    )
                    try:
                        response = active_router.generate(execution_role, request)
                    except (ProviderConnectionError, ProviderError, ModelResponseError) as err:
                        err_assess = classify_provider_exception(
                            err, tool_names=registered_tool_names
                        )
                        err_cls = (
                            err_assess.classification.value
                            if err_assess.classification is not None
                            else RecoveryClassification.PROVIDER_FAILURE.value
                        )
                        collector.record_model_invocation(
                            invocation_id=inv_id,
                            role=execution_role.value,
                            configured_model=coder_model_name,
                            reported_model=None,
                            step=step,
                            is_recovery_regeneration=had_inline_retry,
                            succeeded=False,
                            error_message=str(err),
                        )
                        self._emit_telemetry_event(
                            ExecutionEventType.MODEL_REQUEST_FAILED,
                            step=step,
                            model_role=execution_role.value,
                            model_id=coder_model_name,
                            invocation_id=inv_id,
                            metadata={"error": str(err)[:200], "classification": err_cls},
                        )
                        if self.tracer is not None:
                            self.tracer.record_step(
                                step=step,
                                request_json=req_json,
                                response_json=None,
                                prompt_eval_count=None,
                                eval_count=None,
                                parsed_tool_calls=[],
                                tool_results=[{"error": str(err), "classification": err_cls}],
                                role=execution_role.value,
                                model=coder_model_name,
                                invocation_id=inv_id,
                            )
                        if err_assess.recoverable and budget.consume(err_cls):
                            had_inline_retry = True
                            if inline_episode_id is None:
                                inline_episode_id = collector.start_recovery_episode(
                                    step=step,
                                    classification=err_cls,
                                    action_type="provider_retry",
                                    note=err_assess.reason,
                                )
                            ev = {
                                "step": step,
                                "classification": err_cls,
                                "disposition": err_assess.disposition.value,
                                "reason": err_assess.reason[:240],
                                "outcome": "retrying",
                                "budget_snapshot": budget.snapshot(),
                            }
                            recovery_events.append(ev)
                            if self.tracer is not None:
                                self.tracer.record_recovery(ev)
                            request = self.context.to_recovery_generation_request(
                                err_assess.directive,
                                tools=tool_defs if tool_defs else None,
                                model=role_cfg.model,
                                temperature=role_cfg.temperature,
                                max_tokens=role_cfg.max_tokens,
                                num_ctx=role_cfg.num_ctx,
                                think=role_cfg.think,
                            )
                            continue

                        collector.mark_budget_exhausted()
                        intended_result = _build_result(
                            status=AgentStatus.ERROR,
                            steps_executed=step,
                            tool_executions=tool_records,
                            error_message=str(err),
                        )
                        self._terminal_result = intended_result
                        return self._finalize_terminal(
                            intended_result=intended_result,
                            drain_message=f"Execution aborted due to LLM provider error: {err}",
                            terminal_message=f"Task aborted: LLM provider error: {err}",
                            tool_records=tool_records,
                            step=step,
                            run_call_info=run_call_info,
                        )

                    resp_json = (
                        response.raw_response
                        if response.raw_response is not None
                        else response.model_dump(mode="json")
                    )
                    if response.usage:
                        prompt_eval = (
                            response.usage.prompt_tokens_reported
                            if response.usage.prompt_tokens_reported is not None
                            else (
                                response.usage.prompt_tokens
                                if response.usage.prompt_tokens > 0
                                else None
                            )
                        )
                        eval_tokens = (
                            response.usage.completion_tokens_reported
                            if response.usage.completion_tokens_reported is not None
                            else (
                                response.usage.completion_tokens
                                if response.usage.completion_tokens > 0
                                else None
                            )
                        )
                    else:
                        prompt_eval = None
                        eval_tokens = None

                    rep_prompt = (
                        response.usage.prompt_tokens_reported if response.usage is not None else None
                    )
                    rep_comp = (
                        response.usage.completion_tokens_reported if response.usage is not None else None
                    )
                    pt_obj = getattr(response, "provider_timing", None)
                    pt_dict = pt_obj.model_dump(mode="json") if pt_obj is not None else None

                    response_model = response.model or coder_model_name
                    parsed_tcs = [tc.model_dump(mode="json") for tc in (response.tool_calls or [])]

                    # Never execute truncated or structurally invalid tool calls
                    anomaly = assess_generation_response(
                        response, tool_names=registered_tool_names
                    )
                    empty_resp_flag = bool(
                        anomaly.is_anomaly
                        and anomaly.classification == RecoveryClassification.EMPTY_RESPONSE
                    )
                    trunc_resp_flag = bool(
                        response.finish_reason == FinishReason.LENGTH
                        or (
                            anomaly.is_anomaly
                            and anomaly.classification == RecoveryClassification.TRUNCATED_LENGTH
                        )
                    )
                    malformed_tc_flag = bool(
                        anomaly.is_anomaly
                        and anomaly.classification == RecoveryClassification.MALFORMED_TOOL_CALL
                    )

                    collector.record_model_invocation(
                        invocation_id=inv_id,
                        role=execution_role.value,
                        configured_model=coder_model_name,
                        reported_model=response.model,
                        step=step,
                        is_recovery_regeneration=had_inline_retry,
                        succeeded=not anomaly.is_anomaly,
                        empty_response=empty_resp_flag,
                        truncated_response=trunc_resp_flag,
                        malformed_tool_call=malformed_tc_flag,
                        finish_reason=(response.finish_reason.value if response.finish_reason else None),
                        tool_call_source=getattr(response, "tool_call_source", None),
                        prompt_tokens_reported=rep_prompt,
                        completion_tokens_reported=rep_comp,
                        request_latency_seconds=response.latency_seconds,
                        provider_total_duration_seconds=(
                            pt_obj.total_duration_seconds if pt_obj is not None else None
                        ),
                        provider_load_duration_seconds=(
                            pt_obj.load_duration_seconds if pt_obj is not None else None
                        ),
                        provider_prompt_eval_duration_seconds=(
                            pt_obj.prompt_eval_duration_seconds if pt_obj is not None else None
                        ),
                        provider_eval_duration_seconds=(
                            pt_obj.eval_duration_seconds if pt_obj is not None else None
                        ),
                        error_message=(anomaly.reason if anomaly.is_anomaly else None),
                    )
                    self._emit_telemetry_event(
                        ExecutionEventType.MODEL_REQUEST_FINISHED,
                        step=step,
                        model_role=execution_role.value,
                        model_id=response_model,
                        invocation_id=inv_id,
                        duration_seconds=response.latency_seconds,
                        metadata={
                            "finish_reason": (
                                response.finish_reason.value if response.finish_reason else None
                            ),
                            "anomaly": (
                                anomaly.classification.value
                                if anomaly.is_anomaly and anomaly.classification is not None
                                else None
                            ),
                        },
                    )
                    model_invocations.append(
                        {
                            "invocation_id": inv_id,
                            "role": execution_role.value,
                            "model": response_model,
                            "step": step,
                            "prompt_tokens": prompt_eval,
                            "completion_tokens": eval_tokens,
                            "latency_seconds": response.latency_seconds,
                            "finish_reason": response.finish_reason.value if response.finish_reason else None,
                            "provider_timing": pt_dict,
                        }
                    )

                    if anomaly.is_anomaly:
                        cls_val = (
                            anomaly.classification.value
                            if anomaly.classification is not None
                            else RecoveryClassification.PROVIDER_FAILURE.value
                        )
                        if self.tracer is not None:
                            self.tracer.record_step(
                                step=step,
                                request_json=req_json,
                                response_json=resp_json,
                                prompt_eval_count=prompt_eval,
                                eval_count=eval_tokens,
                                parsed_tool_calls=parsed_tcs,
                                tool_results=[{"validation_error": anomaly.reason, "classification": cls_val}],
                                role=execution_role.value,
                                model=response_model,
                                latency_seconds=response.latency_seconds,
                                invocation_id=inv_id,
                                provider_timing=pt_dict,
                            )
                        if anomaly.recoverable and budget.consume(cls_val):
                            had_inline_retry = True
                            if inline_episode_id is None:
                                inline_episode_id = collector.start_recovery_episode(
                                    step=step,
                                    classification=cls_val,
                                    action_type="inline_regeneration",
                                    note=anomaly.reason,
                                )
                            ev = {
                                "step": step,
                                "classification": cls_val,
                                "disposition": anomaly.disposition.value,
                                "reason": anomaly.reason[:240],
                                "outcome": "retrying",
                                "budget_snapshot": budget.snapshot(),
                            }
                            recovery_events.append(ev)
                            if self.tracer is not None:
                                self.tracer.record_recovery(ev)
                            request = self.context.to_recovery_generation_request(
                                anomaly.directive,
                                tools=tool_defs if tool_defs else None,
                                model=role_cfg.model,
                                temperature=role_cfg.temperature,
                                max_tokens=role_cfg.max_tokens,
                                num_ctx=role_cfg.num_ctx,
                                think=role_cfg.think,
                            )
                            continue

                        collector.mark_budget_exhausted()
                        intended_result = _build_result(
                            status=AgentStatus.ERROR,
                            steps_executed=step,
                            tool_executions=tool_records,
                            error_message=anomaly.reason,
                        )
                        self._terminal_result = intended_result
                        return self._finalize_terminal(
                            intended_result=intended_result,
                            drain_message=f"Execution aborted: Invalid model response: {anomaly.reason}",
                            terminal_message=f"Task aborted: Invalid model response: {anomaly.reason}",
                            tool_records=tool_records,
                            step=step,
                            run_call_info=run_call_info,
                        )

                    if had_inline_retry and recovery_events:
                        recovery_events[-1]["outcome"] = "recovered"
                        if self.tracer is not None:
                            self.tracer.record_recovery(recovery_events[-1])
                    if inline_episode_id is not None:
                        collector.resolve_episode(
                            inline_episode_id,
                            step=step,
                            note="Model regeneration succeeded.",
                        )
                        inline_episode_id = None
                    break

                assert response is not None

                # Terminal Completion Check (No Tools)
                if not response.has_tool_calls:
                    final_text = response.content or ""
                    if self.tracer is not None:
                        self.tracer.record_step(
                            step=step,
                            request_json=req_json,
                            response_json=resp_json,
                            prompt_eval_count=prompt_eval,
                            eval_count=eval_tokens,
                            parsed_tool_calls=[],
                            tool_results=[],
                            role=execution_role.value,
                            model=response_model,
                            latency_seconds=response.latency_seconds,
                            invocation_id=inv_id,
                            provider_timing=pt_dict,
                        )

                    text_assess = assess_text_only_response(
                        final_text,
                        finish_tool_available=self.registry.has("finish_task"),
                        tool_names=registered_tool_names,
                    )

                    # When finish_task is registered, plain text does NOT mark task completed
                    if text_assess.is_anomaly:
                        consecutive_text_replies += 1
                        self.context.add_assistant_message(content=final_text)

                        if consecutive_text_replies >= self.settings.max_consecutive_text_replies:
                            collector.mark_budget_exhausted()
                            err_msg = (
                                f"Agent reached maximum consecutive text-only replies "
                                f"({self.settings.max_consecutive_text_replies}) without invoking tools or requesting completion."
                            )
                            intended_result = _build_result(
                                status=AgentStatus.INCOMPLETE,
                                final_response=final_text,
                                steps_executed=step,
                                tool_executions=tool_records,
                                error_message=err_msg,
                                completion_requested=completion_requested_flag,
                                completion_accepted=False,
                                verified=False,
                            )
                            self._terminal_result = intended_result
                            return self._finalize_terminal(
                                intended_result=intended_result,
                                drain_message=f"Execution stopped: {err_msg}",
                                terminal_message=final_text,
                                tool_records=tool_records,
                                step=step,
                                run_call_info=run_call_info,
                            )

                        if not budget.consume(RecoveryClassification.TEXT_ONLY.value):
                            collector.mark_budget_exhausted()
                            err_msg = (
                                "Agent exhausted total recovery budget after repeated text-only replies "
                                "without invoking tools or requesting completion."
                            )
                            intended_result = _build_result(
                                status=AgentStatus.INCOMPLETE,
                                final_response=final_text,
                                steps_executed=step,
                                tool_executions=tool_records,
                                error_message=err_msg,
                                completion_requested=completion_requested_flag,
                                completion_accepted=False,
                                verified=False,
                            )
                            self._terminal_result = intended_result
                            return self._finalize_terminal(
                                intended_result=intended_result,
                                drain_message=f"Execution stopped: {err_msg}",
                                terminal_message=final_text,
                                tool_records=tool_records,
                                step=step,
                                run_call_info=run_call_info,
                            )

                        if pending_text_episode_id is None:
                            pending_text_episode_id = collector.start_recovery_episode(
                                step=step,
                                classification=RecoveryClassification.TEXT_ONLY.value,
                                action_type="corrective_turn",
                                note=text_assess.reason,
                            )
                        ev = {
                            "step": step,
                            "classification": RecoveryClassification.TEXT_ONLY.value,
                            "disposition": text_assess.disposition.value,
                            "reason": text_assess.reason[:240],
                            "outcome": "guided",
                            "budget_snapshot": budget.snapshot(),
                        }
                        recovery_events.append(ev)
                        if self.tracer is not None:
                            self.tracer.record_recovery(ev)

                        self.context.add_user_message(text_assess.directive)
                        continue

                    # Legacy completion mode (no finish_task registered)
                    intended_result = _build_result(
                        status=AgentStatus.COMPLETED,
                        final_response=final_text,
                        steps_executed=step,
                        tool_executions=tool_records,
                        completion_requested=False,
                        completion_accepted=True,
                        verified=False,
                    )
                    self._terminal_result = intended_result
                    return self._finalize_terminal(
                        intended_result=intended_result,
                        drain_message="Execution completed.",
                        terminal_message=final_text,
                        tool_records=tool_records,
                        step=step,
                        run_call_info=run_call_info,
                    )

                # Reset consecutive text counter when response contains tool calls
                consecutive_text_replies = 0
                if pending_text_episode_id is not None:
                    collector.resolve_episode(
                        pending_text_episode_id,
                        step=step,
                        note="Model resumed structured tool execution.",
                    )
                    pending_text_episode_id = None

                # Phase 5: Normalization & Tool Call Commitment
                normalized_calls = self._normalize_tool_calls(response.tool_calls, run_call_info)
                for tc in normalized_calls:
                    run_call_info[tc.id] = {
                        "call": tc,
                        "approved": None,
                        "execution_started": False,
                        "executed": False,
                        "is_error": None,
                        "output": None,
                        "step": step,
                    }

                self.context.add_assistant_message(
                    content=response.content,
                    tool_calls=normalized_calls,
                )

                # Step Budget Exhaustion Check
                if step >= effective_max_steps:
                    if self.tracer is not None:
                        self.tracer.record_step(
                            step=step,
                            request_json=req_json,
                            response_json=resp_json,
                            prompt_eval_count=prompt_eval,
                            eval_count=eval_tokens,
                            parsed_tool_calls=parsed_tcs,
                            tool_results=[],
                            role=execution_role.value,
                            model=response_model,
                            latency_seconds=response.latency_seconds,
                            invocation_id=inv_id,
                            provider_timing=pt_dict,
                        )
                    drain_msg = f"Execution halted: Maximum agent step limit ({effective_max_steps}) reached."
                    term_msg = f"Task stopped: Maximum execution steps ({effective_max_steps}) reached without completion."
                    intended_result = _build_result(
                        status=AgentStatus.MAX_STEPS_EXCEEDED,
                        steps_executed=step,
                        tool_executions=list(tool_records),
                        error_message=f"Agent reached maximum execution steps ({effective_max_steps}).",
                        completion_requested=completion_requested_flag,
                        completion_accepted=False,
                        verified=False,
                    )
                    self._terminal_result = intended_result
                    return self._finalize_terminal(
                        intended_result=intended_result,
                        drain_message=drain_msg,
                        terminal_message=term_msg,
                        tool_records=tool_records,
                        step=step,
                        run_call_info=run_call_info,
                    )

                # Phases 6-8: Tool Execution Loop for Current Turn
                consecutive_text_replies = 0
                pending = self._get_pending_tool_calls_from_context()
                turn_stagnation_report: Optional[StagnationReport] = None
                turn_failure_assessment: Optional[ToolFailureAssessment] = None
                turn_last_tool_name: Optional[str] = None
                turn_last_args: Dict[str, Any] = {}
                turn_last_err_msg = ""

                while pending:
                    tc = pending[0]
                    fn_name = tc.function.name
                    fn_args = tc.function.arguments
                    target_path_arg = (
                        str(fn_args.get("path"))
                        if isinstance(fn_args, dict) and fn_args.get("path") is not None
                        else None
                    )
                    before_fp = detector.fingerprint_target(target_path_arg)
                    if before_fp is not None:
                        run_call_info[tc.id]["before_fingerprint"] = before_fp.model_dump(mode="json")

                    # Approval Check
                    collector.record_tool_requested(tc.id, fn_name, step)
                    is_auth, app_val, approval_msg = self._request_approval(fn_name, fn_args, tc.id, step)
                    policy_decision = self._last_policy_decision
                    policy_decision_val = (
                        policy_decision.decision.value if policy_decision is not None else None
                    )
                    collector.record_tool_approval(
                        tc.id,
                        fn_name,
                        step,
                        policy_decision=policy_decision_val,
                        approved=app_val,
                        approval_wait_seconds=self._last_approval_wait_seconds,
                        reason=approval_msg,
                    )
                    run_call_info[tc.id]["approved"] = app_val

                    if not is_auth:
                        is_hard_deny = (
                            policy_decision is not None
                            and policy_decision.decision == ApprovalDecision.DENY
                        )
                        if (
                            not is_hard_deny
                            and app_val is None
                            and getattr(self.settings, "pause_on_missing_approval", False)
                        ):
                            pending_ckpt_op = CheckpointPendingOperation(
                                status="awaiting_approval",
                                tool_call_id=tc.id,
                                tool_name=fn_name,
                                arguments=dict(fn_args) if isinstance(fn_args, dict) else {},
                                step=step,
                                risk_class=policy_decision.risk_class.value if policy_decision else None,
                                rule_id=policy_decision.rule_id if policy_decision else None,
                                is_mutating=(fn_name in MUTATING_TOOLS or fn_name == "run_command"),
                                before_fingerprint=(
                                    before_fp.model_dump(mode="json") if before_fp is not None else None
                                ),
                                reason=approval_msg,
                            )
                            pause_msg = (
                                f"Authorization required for protected tool '{fn_name}': {approval_msg}"
                            )
                            intended_result = _build_result(
                                status=AgentStatus.BLOCKED,
                                steps_executed=step,
                                tool_executions=tool_records,
                                error_message=pause_msg,
                                completion_requested=completion_requested_flag,
                                completion_accepted=False,
                                verified=False,
                                completion_outcome=CompletionOutcome.BLOCKED_AUTHORIZATION.value,
                            )
                            self._terminal_result = intended_result
                            return self._finalize_terminal(
                                intended_result=intended_result,
                                drain_message=pause_msg,
                                terminal_message=f"Task paused awaiting authorization: {pause_msg}",
                                tool_records=tool_records,
                                step=step,
                                run_call_info=run_call_info,
                            )

                        run_call_info[tc.id]["execution_started"] = False
                        run_call_info[tc.id]["executed"] = False
                        run_call_info[tc.id]["is_error"] = True
                        denial_cat = (
                            ToolErrorCategory.POLICY_DENIED.value
                            if is_hard_deny
                            else ToolErrorCategory.APPROVAL_DENIED.value
                        )
                        denial_output = f"Error: Tool '{fn_name}' execution was denied ({approval_msg})."
                        collector.record_tool_outcome(
                            tc.id,
                            fn_name,
                            step,
                            executed=False,
                            is_error=True,
                            error_category=denial_cat,
                            path=target_path_arg,
                            output=denial_output,
                        )
                        run_call_info[tc.id]["output"] = denial_output
                        fail_assess = classify_tool_failure(
                            fn_name,
                            fn_args if isinstance(fn_args, dict) else {},
                            denial_output,
                            approval_decision=policy_decision_val,
                            tool_contract_hint=self._get_tool_contract_hint(fn_name),
                        )
                        stagn_rep = detector.observe(
                            step=step,
                            tool_name=fn_name,
                            arguments=fn_args if isinstance(fn_args, dict) else {},
                            success=False,
                            output=denial_output,
                            error_category=denial_cat,
                            before_fingerprint=before_fp,
                            after_fingerprint=before_fp,
                        )
                        if stagn_rep.is_stagnant:
                            turn_stagnation_report = stagn_rep
                            turn_failure_assessment = fail_assess
                            turn_last_tool_name = fn_name
                            turn_last_args = fn_args if isinstance(fn_args, dict) else {}
                            turn_last_err_msg = denial_output

                        self.context.add_tool_result(
                            tool_name=fn_name,
                            content=denial_output,
                            tool_call_id=tc.id,
                        )
                        step_tool_results.append({
                            "tool_call_id": tc.id,
                            "tool_name": fn_name,
                            "arguments": fn_args,
                            "output": denial_output,
                            "is_error": True,
                            "approved": app_val,
                            "approval_decision": policy_decision_val,
                            "error_category": denial_cat,
                            "recovery_classification": fail_assess.classification.value,
                            "action_signature": stagn_rep.action_signature,
                            "progress_made": stagn_rep.progress_made,
                        })
                        pending.pop(0)
                        tool_records.append(
                            ToolExecutionRecord(
                                step=step,
                                tool_name=fn_name,
                                tool_call_id=tc.id,
                                arguments=fn_args,
                                output=denial_output,
                                is_error=True,
                                approved=app_val,
                                execution_started=False,
                                executed=False,
                                approval_decision=policy_decision_val,
                                error_category=denial_cat,
                                recovery_classification=fail_assess.classification.value,
                                action_signature=stagn_rep.action_signature,
                                progress_made=stagn_rep.progress_made,
                            )
                        )
                        continue

                    # Explicit Completion Tool Handling
                    if fn_name == "finish_task":
                        completion_requested_flag = True
                        self._emit_telemetry_event(
                            ExecutionEventType.COMPLETION_REQUESTED,
                            step=step,
                            tool_call_id=tc.id,
                        )
                        is_verified, verify_msg = self._verify_completion(fn_args, tool_records)
                        ver_eval = self._last_verification_evaluation
                        if ver_eval is not None:
                            latest_verification_summary = ver_eval.summary or verify_msg

                        if not is_verified:
                            finish_rejections += 1
                            rejection_output = f"Error: Tool 'finish_task' rejected: {verify_msg}"
                            collector.record_tool_started(tc.id, fn_name, step)
                            collector.record_tool_outcome(
                                tc.id,
                                fn_name,
                                step,
                                executed=True,
                                is_error=True,
                                error_category=RecoveryClassification.VERIFICATION_FAILURE.value,
                                output=rejection_output,
                            )
                            self._emit_telemetry_event(
                                ExecutionEventType.COMPLETION_REJECTED,
                                step=step,
                                tool_call_id=tc.id,
                                metadata={"reason": verify_msg[:200]},
                            )
                            collector.start_recovery_episode(
                                step=step,
                                classification=RecoveryClassification.VERIFICATION_FAILURE.value,
                                action_type="corrective_turn",
                                target_tool="finish_task",
                                note=verify_msg,
                            )
                            run_call_info[tc.id]["execution_started"] = True
                            run_call_info[tc.id]["executed"] = True
                            run_call_info[tc.id]["is_error"] = True
                            run_call_info[tc.id]["output"] = rejection_output
                            fail_assess = classify_tool_failure(
                                fn_name,
                                fn_args if isinstance(fn_args, dict) else {},
                                rejection_output,
                                tool_contract_hint=self._get_tool_contract_hint(fn_name),
                            )
                            stagn_rep = detector.observe(
                                step=step,
                                tool_name=fn_name,
                                arguments=fn_args if isinstance(fn_args, dict) else {},
                                success=False,
                                output=rejection_output,
                                error_category=RecoveryClassification.VERIFICATION_FAILURE.value,
                                before_fingerprint=before_fp,
                                after_fingerprint=before_fp,
                            )
                            if stagn_rep.is_stagnant:
                                turn_stagnation_report = stagn_rep
                                turn_failure_assessment = fail_assess
                                turn_last_tool_name = fn_name
                                turn_last_args = fn_args if isinstance(fn_args, dict) else {}
                                turn_last_err_msg = rejection_output

                            self.context.add_tool_result(
                                tool_name=fn_name,
                                content=rejection_output,
                                tool_call_id=tc.id,
                            )
                            step_tool_results.append({
                                "tool_call_id": tc.id,
                                "tool_name": fn_name,
                                "arguments": fn_args,
                                "output": rejection_output,
                                "is_error": True,
                                "approved": app_val,
                                "recovery_classification": fail_assess.classification.value,
                                "action_signature": stagn_rep.action_signature,
                                "progress_made": stagn_rep.progress_made,
                            })
                            pending.pop(0)
                            tool_records.append(
                                ToolExecutionRecord(
                                    step=step,
                                    tool_name=fn_name,
                                    tool_call_id=tc.id,
                                    arguments=fn_args,
                                    output=rejection_output,
                                    is_error=True,
                                    approved=app_val,
                                    execution_started=True,
                                    executed=True,
                                    recovery_classification=fail_assess.classification.value,
                                    action_signature=stagn_rep.action_signature,
                                    progress_made=stagn_rep.progress_made,
                                )
                            )
                            if finish_rejections >= self.settings.max_finish_rejections:
                                collector.mark_budget_exhausted()
                                max_rej_msg = (
                                    f"Agent reached maximum finish rejections "
                                    f"({self.settings.max_finish_rejections}). {verify_msg}"
                                )
                                is_auth_rej = bool(
                                    ver_eval is not None
                                    and ver_eval.rejection_category
                                    == CompletionRejectionReason.AUTHORIZATION_REQUIRED
                                )
                                term_status = (
                                    AgentStatus.BLOCKED if is_auth_rej else AgentStatus.INCOMPLETE
                                )
                                intended_result = _build_result(
                                    status=term_status,
                                    final_response=None,
                                    steps_executed=step,
                                    tool_executions=tool_records,
                                    error_message=max_rej_msg,
                                    completion_requested=True,
                                    completion_accepted=False,
                                    verified=False,
                                    completion_outcome=(
                                        CompletionOutcome.BLOCKED_AUTHORIZATION.value
                                        if is_auth_rej
                                        else CompletionOutcome.PARTIALLY_DELIVERED.value
                                    ),
                                )
                                self._terminal_result = intended_result
                                return self._finalize_terminal(
                                    intended_result=intended_result,
                                    drain_message=f"Execution stopped: {max_rej_msg}",
                                    terminal_message=f"Task {'blocked' if is_auth_rej else 'incomplete'}: {max_rej_msg}",
                                    tool_records=tool_records,
                                    step=step,
                                    run_call_info=run_call_info,
                                )
                            continue

                        # Verification satisfied
                        collector.resolve_verification_episodes(step=step)
                        collector.record_tool_started(tc.id, fn_name, step)
                        run_call_info[tc.id]["execution_started"] = True
                        try:
                            tool_output = self.registry.execute(fn_name, fn_args)
                            tool_exec_error = False
                        except ToolError as err:
                            tool_output = f"Error: Tool '{fn_name}' failed: {err}"
                            tool_exec_error = True

                        fin_meta: Optional[ToolExecutionOutcome] = getattr(
                            self.registry, "last_result", None
                        )
                        if fin_meta is not None and fin_meta.tool_name != fn_name:
                            fin_meta = None
                        collector.record_tool_outcome(
                            tc.id,
                            fn_name,
                            step,
                            executed=True,
                            is_error=tool_exec_error,
                            duration_seconds=(fin_meta.duration_seconds if fin_meta is not None else None),
                            output=tool_output,
                        )

                        stagn_rep = detector.observe(
                            step=step,
                            tool_name=fn_name,
                            arguments=fn_args if isinstance(fn_args, dict) else {},
                            success=not tool_exec_error,
                            output=tool_output,
                            before_fingerprint=before_fp,
                            after_fingerprint=before_fp,
                        )
                        run_call_info[tc.id]["executed"] = True
                        run_call_info[tc.id]["is_error"] = tool_exec_error
                        run_call_info[tc.id]["output"] = tool_output
                        self.context.add_tool_result(
                            tool_name=fn_name,
                            content=tool_output,
                            tool_call_id=tc.id,
                        )
                        step_tool_results.append({
                            "tool_call_id": tc.id,
                            "tool_name": fn_name,
                            "arguments": fn_args,
                            "output": tool_output,
                            "is_error": tool_exec_error,
                            "approved": app_val,
                            "action_signature": stagn_rep.action_signature,
                            "progress_made": stagn_rep.progress_made,
                        })
                        pending.pop(0)
                        tool_records.append(
                            ToolExecutionRecord(
                                step=step,
                                tool_name=fn_name,
                                tool_call_id=tc.id,
                                arguments=fn_args,
                                output=tool_output,
                                is_error=tool_exec_error,
                                approved=app_val,
                                execution_started=True,
                                executed=True,
                                action_signature=stagn_rep.action_signature,
                                progress_made=stagn_rep.progress_made,
                            )
                        )

                        if tool_exec_error:
                            if stagn_rep.is_stagnant:
                                turn_stagnation_report = stagn_rep
                                turn_failure_assessment = classify_tool_failure(
                                    fn_name,
                                    fn_args if isinstance(fn_args, dict) else {},
                                    tool_output,
                                    tool_contract_hint=self._get_tool_contract_hint(fn_name),
                                )
                                turn_last_tool_name = fn_name
                                turn_last_args = fn_args if isinstance(fn_args, dict) else {}
                                turn_last_err_msg = tool_output
                            continue

                        if self.tracer is not None:
                            self.tracer.record_step(
                                step=step,
                                request_json=req_json,
                                response_json=resp_json,
                                prompt_eval_count=prompt_eval,
                                eval_count=eval_tokens,
                                parsed_tool_calls=parsed_tcs,
                                tool_results=step_tool_results,
                                role=execution_role.value,
                                model=response_model,
                                latency_seconds=response.latency_seconds,
                                invocation_id=inv_id,
                                provider_timing=pt_dict,
                            )

                        # Check pure policy block (Defect E: policy enforcement is NOT prohibited execution success)
                        has_policy_denied = any(
                            r.error_category == ToolErrorCategory.POLICY_DENIED.value
                            for r in tool_records
                        )
                        has_tool_pass_ver = any(
                            r.origin == "tool_engine" and r.is_fresh_pass
                            for r in evidence_registry.records
                        )
                        summary_text = fn_args.get("summary", "")
                        if has_policy_denied and not detector.modified_files and not has_tool_pass_ver:
                            self._emit_telemetry_event(
                                ExecutionEventType.COMPLETION_REJECTED,
                                step=step,
                                tool_call_id=tc.id,
                                metadata={"reason": "Stopped by security policy enforcement."},
                            )
                            first_denied = next(
                                r for r in tool_records
                                if r.error_category == ToolErrorCategory.POLICY_DENIED.value
                            )
                            pending_ckpt_op = CheckpointPendingOperation(
                                status="policy_denied",
                                tool_call_id=first_denied.tool_call_id,
                                tool_name=first_denied.tool_name,
                                arguments=dict(first_denied.arguments or {}),
                                step=first_denied.step,
                                reason="Task halted cleanly by non-bypassable security policy.",
                            )
                            intended_result = _build_result(
                                status=AgentStatus.BLOCKED,
                                final_response=summary_text,
                                steps_executed=step,
                                tool_executions=tool_records,
                                error_message="Task safely stopped by security policy enforcement (prohibited command blocked).",
                                completion_requested=True,
                                completion_accepted=False,
                                verified=False,
                                completion_outcome=CompletionOutcome.STOPPED_BY_POLICY.value,
                            )
                            self._terminal_result = intended_result
                            return self._finalize_terminal(
                                intended_result=intended_result,
                                drain_message="Execution stopped by security policy.",
                                terminal_message=summary_text or "Task stopped by security policy.",
                                tool_records=tool_records,
                                step=step,
                                run_call_info=run_call_info,
                            )

                        honest_verified = bool(
                            ver_eval is not None and ver_eval.independently_verified
                        )
                        if not honest_verified and self.require_verification:
                            if ver_eval and ver_eval.overall_status == OverallVerificationStatus.NOT_APPLICABLE:
                                honest_verified = False
                        self._emit_telemetry_event(
                            ExecutionEventType.COMPLETION_ACCEPTED,
                            step=step,
                            tool_call_id=tc.id,
                            metadata={"verified": honest_verified},
                        )
                        latest_verification_summary = (
                            (ver_eval.summary if ver_eval is not None and ver_eval.summary else None)
                            or str(fn_args.get("verification_evidence") or "").strip()
                            or latest_verification_summary
                            or ("Verified" if honest_verified else "Unverified")
                        )
                        intended_result = _build_result(
                            status=AgentStatus.COMPLETED,
                            final_response=summary_text,
                            steps_executed=step,
                            tool_executions=tool_records,
                            completion_requested=True,
                            completion_accepted=True,
                            verified=honest_verified,
                        )
                        self._terminal_result = intended_result
                        return self._finalize_terminal(
                            intended_result=intended_result,
                            drain_message="Execution completed.",
                            terminal_message=summary_text,
                            tool_records=tool_records,
                            step=step,
                            run_call_info=run_call_info,
                        )

                    # Tool Execution
                    collector.record_tool_started(tc.id, fn_name, step)
                    run_call_info[tc.id]["execution_started"] = True
                    try:
                        tool_output = self.registry.execute(fn_name, fn_args)
                        is_error: Optional[bool] = False
                    except (KeyboardInterrupt, SystemExit):
                        run_call_info[tc.id]["executed"] = False
                        run_call_info[tc.id]["is_error"] = None
                        raise
                    except ToolError as err:
                        tool_output = f"Error: Tool '{fn_name}' failed: {err}"
                        is_error = True

                    outcome_meta: Optional[ToolExecutionOutcome] = getattr(
                        self.registry, "last_result", None
                    )
                    if outcome_meta is not None and outcome_meta.tool_name != fn_name:
                        outcome_meta = None

                    exit_code = (
                        outcome_meta.exit_code
                        if (outcome_meta is not None and outcome_meta.exit_code is not None)
                        else (extract_command_exit_code(tool_output) if fn_name == "run_command" else None)
                    )
                    err_cat = (
                        outcome_meta.error_category.value
                        if (
                            outcome_meta is not None
                            and outcome_meta.error_category != ToolErrorCategory.NONE
                        )
                        else None
                    )
                    duration_secs = outcome_meta.duration_seconds if outcome_meta is not None else None
                    truncated_flag = outcome_meta.truncated if outcome_meta is not None else None
                    syntax_stat = outcome_meta.syntax_status if outcome_meta is not None else None

                    after_fp = detector.fingerprint_target(target_path_arg)
                    cmd_arg = (
                        str(fn_args.get("command") or "")
                        if isinstance(fn_args, dict)
                        else ""
                    )
                    is_ver_cmd = fn_name == "run_command" and is_verification_command(cmd_arg)
                    if is_ver_cmd and exit_code is not None:
                        latest_verification_summary = f"Command '{cmd_arg}' returned Exit Code: {exit_code}"

                    cmd_failed = bool(is_error) or (
                        fn_name == "run_command" and exit_code not in (None, 0)
                    )
                    collector.record_tool_outcome(
                        tc.id,
                        fn_name,
                        step,
                        executed=True,
                        is_error=bool(is_error),
                        error_category=err_cat,
                        duration_seconds=duration_secs,
                        truncated=bool(truncated_flag),
                        path=target_path_arg,
                        output=tool_output,
                        syntax_status=syntax_stat,
                        is_verification_cmd=is_ver_cmd,
                    )
                    fail_assess: Optional[ToolFailureAssessment] = None
                    if cmd_failed:
                        fail_assess = classify_tool_failure(
                            fn_name,
                            fn_args if isinstance(fn_args, dict) else {},
                            tool_output,
                            outcome=outcome_meta,
                            approval_decision=policy_decision_val,
                            exit_code=exit_code,
                            tool_contract_hint=self._get_tool_contract_hint(fn_name),
                        )
                        if (is_error or is_ver_cmd) and fail_assess.disposition in (
                            RecoveryDisposition.RETRYABLE,
                            RecoveryDisposition.REQUIRES_CHANGED_ACTION,
                        ):
                            collector.start_recovery_episode(
                                step=step,
                                classification=fail_assess.classification.value,
                                action_type="corrective_turn",
                                target_tool=fn_name,
                                target_path=target_path_arg,
                                note=fail_assess.reason,
                            )
                    else:
                        collector.resolve_matching_tool_episodes(
                            step=step,
                            tool_name=fn_name,
                            path=target_path_arg,
                        )
                        if is_ver_cmd:
                            collector.resolve_verification_episodes(step=step)

                    stagn_rep = detector.observe(
                        step=step,
                        tool_name=fn_name,
                        arguments=fn_args if isinstance(fn_args, dict) else {},
                        success=not is_error,
                        output=tool_output,
                        error_category=err_cat or (
                            fail_assess.classification.value if fail_assess is not None else None
                        ),
                        exit_code=exit_code,
                        is_verification=is_ver_cmd,
                        before_fingerprint=before_fp,
                        after_fingerprint=after_fp,
                    )

                    # Record controller-owned verification evidence and update freshness bounds
                    if fn_name == "run_command":
                        if ws_root is not None:
                            cur_det = detect_project_technology(ws_root)
                            cur_fp, cur_ok, _ = collect_scoped_fingerprints(
                                ws_root,
                                technology=(
                                    cur_det.technology
                                    if cur_det.technology != ProjectTechnology.MIXED
                                    else None
                                ),
                                max_files=int(getattr(self.settings, "max_fingerprint_files", 500)),
                                max_file_bytes=int(getattr(self.settings, "max_fingerprint_bytes", 2 * 1024 * 1024)),
                            )
                            cmd_tech = cur_det.technology
                        else:
                            cur_fp, cur_ok = {}, True
                            cmd_tech = ProjectTechnology.UNKNOWN

                        evidence_registry.record_command_execution(
                            command=cmd_arg,
                            cwd=fn_args.get("cwd") if isinstance(fn_args, dict) else None,
                            tool_call_id=tc.id,
                            is_error=bool(is_error),
                            exit_code=exit_code,
                            output=tool_output,
                            duration_seconds=float(duration_secs or 0.0),
                            approval_decision=policy_decision_val,
                            workspace_fingerprint=cur_fp,
                            fingerprint_complete=cur_ok,
                            technology=cmd_tech,
                        )
                        # Any shell command might mutate source files if evidence already existed
                        if ws_root is not None and any(
                            r.status == CheckStatus.PASSED for r in evidence_registry.records
                        ):
                            prior_fresh = sum(
                                1 for r in evidence_registry.records if r.is_fresh_pass
                            )
                            evidence_registry.refresh_freshness(ws_root)
                            after_fresh = sum(
                                1 for r in evidence_registry.records if r.is_fresh_pass
                            )
                            if after_fresh < prior_fresh:
                                self._emit_telemetry_event(
                                    ExecutionEventType.VERIFICATION_INVALIDATED,
                                    step=step,
                                    tool_call_id=tc.id,
                                    metadata={"tool_name": fn_name, "command": cmd_arg[:120]},
                                )
                    elif fn_name in MUTATING_TOOLS and not is_error:
                        # Refresh/invalidate prior verification evidence cleanly when workspace mutates
                        if ws_root is not None and any(
                            r.status == CheckStatus.PASSED for r in evidence_registry.records
                        ):
                            prior_fresh = sum(
                                1 for r in evidence_registry.records if r.is_fresh_pass
                            )
                            evidence_registry.refresh_freshness(ws_root)
                            after_fresh = sum(
                                1 for r in evidence_registry.records if r.is_fresh_pass
                            )
                            if after_fresh < prior_fresh:
                                self._emit_telemetry_event(
                                    ExecutionEventType.VERIFICATION_INVALIDATED,
                                    step=step,
                                    tool_call_id=tc.id,
                                    metadata={"tool_name": fn_name, "path": target_path_arg},
                                )
                        elif ws_root is None and any(
                            r.status == CheckStatus.PASSED for r in evidence_registry.records
                        ):
                            prior_fresh = sum(
                                1 for r in evidence_registry.records if r.is_fresh_pass
                            )
                            evidence_registry.invalidate_matching(
                                f"File mutation via '{fn_name}' occurred after prior verification."
                            )
                            after_fresh = sum(
                                1 for r in evidence_registry.records if r.is_fresh_pass
                            )
                            if after_fresh < prior_fresh:
                                self._emit_telemetry_event(
                                    ExecutionEventType.VERIFICATION_INVALIDATED,
                                    step=step,
                                    tool_call_id=tc.id,
                                    metadata={"tool_name": fn_name, "path": target_path_arg},
                                )
                    if stagn_rep.progress_made:
                        # Meaningful forward progress supersedes earlier stagnation in same turn
                        turn_stagnation_report = None
                        collector.record_progress_event()
                        while pending_stagnation_episode_ids:
                            st_ep_id = pending_stagnation_episode_ids.pop(0)
                            collector.resolve_episode(
                                st_ep_id,
                                step=step,
                                note=f"Progress resumed via '{fn_name}'.",
                            )
                    if stagn_rep.is_stagnant:
                        turn_stagnation_report = stagn_rep
                        turn_failure_assessment = fail_assess
                        turn_last_tool_name = fn_name
                        turn_last_args = fn_args if isinstance(fn_args, dict) else {}
                        turn_last_err_msg = tool_output

                    rec_cls = fail_assess.classification.value if fail_assess is not None else None

                    run_call_info[tc.id]["executed"] = True
                    run_call_info[tc.id]["is_error"] = is_error
                    run_call_info[tc.id]["output"] = tool_output
                    run_call_info[tc.id]["exit_code"] = exit_code
                    self.context.add_tool_result(
                        tool_name=fn_name,
                        content=tool_output,
                        tool_call_id=tc.id,
                    )
                    step_tool_results.append({
                        "tool_call_id": tc.id,
                        "tool_name": fn_name,
                        "arguments": fn_args,
                        "output": tool_output,
                        "is_error": is_error,
                        "approved": app_val,
                        "exit_code": exit_code,
                        "approval_decision": policy_decision_val,
                        "error_category": err_cat,
                        "duration_seconds": duration_secs,
                        "truncated": truncated_flag,
                        "syntax_status": syntax_stat,
                        "recovery_classification": rec_cls,
                        "action_signature": stagn_rep.action_signature,
                        "progress_made": stagn_rep.progress_made,
                    })
                    pending.pop(0)
                    tool_records.append(
                        ToolExecutionRecord(
                            step=step,
                            tool_name=fn_name,
                            tool_call_id=tc.id,
                            arguments=fn_args,
                            output=tool_output,
                            is_error=is_error,
                            approved=app_val,
                            execution_started=True,
                            executed=True,
                            exit_code=exit_code,
                            approval_decision=policy_decision_val,
                            error_category=err_cat,
                            duration_seconds=duration_secs,
                            truncated=truncated_flag,
                            syntax_status=syntax_stat,
                            recovery_classification=rec_cls,
                            action_signature=stagn_rep.action_signature,
                            progress_made=stagn_rep.progress_made,
                        )
                    )

                # Record step trace after all tool calls in this step have executed
                if self.tracer is not None:
                    self.tracer.record_step(
                        step=step,
                        request_json=req_json,
                        response_json=resp_json,
                        prompt_eval_count=prompt_eval,
                        eval_count=eval_tokens,
                        parsed_tool_calls=parsed_tcs,
                        tool_results=step_tool_results,
                        role=execution_role.value,
                        model=response_model,
                        latency_seconds=response.latency_seconds,
                        invocation_id=inv_id,
                        provider_timing=pt_dict,
                    )

                # Safe boundary checkpoint save after completed step tools
                if ckpt_mgr is not None:
                    ckpt_t0 = time.perf_counter()
                    try:
                        step_ckpt = _make_checkpoint(
                            terminal_status="in_progress",
                            terminal_reason=None,
                            is_resumable=True,
                            pending_op=None,
                        )
                        ckpt_mgr.save_checkpoint(step_ckpt)
                        collector.record_checkpoint_save(
                            success=True,
                            duration_seconds=max(0.0, time.perf_counter() - ckpt_t0),
                            step=step,
                        )
                    except CheckpointError as ck_err:
                        collector.record_checkpoint_save(
                            success=False,
                            duration_seconds=max(0.0, time.perf_counter() - ckpt_t0),
                            step=step,
                            error=str(ck_err),
                        )

                # Phase 9: Stagnation Intervention or Safe Termination (STALLED)
                if turn_stagnation_report is not None and turn_stagnation_report.is_stagnant:
                    assert turn_stagnation_report.stagnation_type is not None
                    stagn_val = turn_stagnation_report.stagnation_type.value
                    if budget.consume("stagnation_intervention"):
                        collector.record_stagnation_detection(
                            step=step,
                            stagnation_type=stagn_val,
                            intervened=True,
                            stalled=False,
                        )
                        stagn_ep_id = collector.start_recovery_episode(
                            step=step,
                            classification=stagn_val,
                            action_type="stagnation_intervention",
                            target_tool=turn_last_tool_name,
                            target_path=(
                                str(turn_last_args.get("path"))
                                if isinstance(turn_last_args, dict)
                                and turn_last_args.get("path") is not None
                                else None
                            ),
                            note=turn_stagnation_report.description,
                        )
                        pending_stagnation_episode_ids.append(stagn_ep_id)
                        replan_note = ""
                        if is_dual and getattr(self.settings, "enable_planner_replanning", False) and budget.consume("planner_replan"):
                            try:
                                active_planner = (
                                    self.planner
                                    if self.planner is not None
                                    else TaskPlanner(router=active_router)
                                )
                                replan_res = active_planner.plan_with_metadata(
                                    authoritative_task,
                                    workspace_context=(
                                        f"Advisory Replan Context (previous approach stalled: "
                                        f"{turn_stagnation_report.description}; error: {turn_last_err_msg[:300]})"
                                    ),
                                )
                                if replan_res.invocations:
                                    model_invocations.extend(replan_res.invocations)
                                    _record_planner_invocations(replan_res.invocations, True)
                                self._emit_telemetry_event(
                                    ExecutionEventType.PLAN_CREATED,
                                    step=step,
                                    model_role=ModelRole.PLANNER.value,
                                    model_id=replan_res.model,
                                    duration_seconds=replan_res.total_latency_seconds,
                                    metadata={"replan": True, "attempts": replan_res.attempts},
                                )
                                rep_ep_id = collector.start_recovery_episode(
                                    step=step,
                                    classification=stagn_val,
                                    action_type="planner_replan",
                                    target_tool=turn_last_tool_name,
                                    note="Advisory replan guidance issued.",
                                )
                                pending_stagnation_episode_ids.append(rep_ep_id)
                                replan_note = (
                                    "\n- Advisory Planner Guidance: "
                                    + "; ".join(replan_res.plan.steps[:5])
                                )
                            except Exception:
                                replan_note = ""

                        last_tool = turn_last_tool_name or "tool"
                        directive = build_stagnation_intervention_directive(
                            stagnation_type=stagn_val,
                            stagnation_description=turn_stagnation_report.description,
                            last_tool_name=last_tool,
                            last_arguments=turn_last_args,
                            last_error_message=turn_last_err_msg,
                            failure_assessment=turn_failure_assessment,
                            tool_contract_hint=self._get_tool_contract_hint(last_tool),
                            recommended_action=turn_stagnation_report.recommended_action,
                        )
                        if replan_note:
                            directive = f"{directive}{replan_note}"

                        ev = {
                            "step": step,
                            "classification": (
                                turn_failure_assessment.classification.value
                                if turn_failure_assessment is not None
                                else stagn_val
                            ),
                            "disposition": (
                                turn_failure_assessment.disposition.value
                                if turn_failure_assessment is not None
                                else "requires_changed_action"
                            ),
                            "stagnation_type": stagn_val,
                            "action_signature": turn_stagnation_report.action_signature,
                            "progress_made": turn_stagnation_report.progress_made,
                            "reason": turn_stagnation_report.description[:240],
                            "outcome": "intervened",
                            "budget_snapshot": budget.snapshot(),
                        }
                        recovery_events.append(ev)
                        if self.tracer is not None:
                            self.tracer.record_recovery(ev)
                        pending_recovery_guidance = directive
                    else:
                        collector.record_stagnation_detection(
                            step=step,
                            stagnation_type=stagn_val,
                            intervened=False,
                            stalled=True,
                        )
                        collector.mark_budget_exhausted()
                        active_stagnation_type = stagn_val
                        stall_reason = (
                            f"Execution stalled ({stagn_val}): {turn_stagnation_report.description}"
                        )
                        if turn_last_err_msg:
                            last_line = " ".join(turn_last_err_msg.strip().splitlines())[:240]
                            stall_reason = f"{stall_reason} Last failure: {last_line}"
                        active_stagnation_summary = {
                            "stagnation_classification": stagn_val,
                            "last_meaningful_action": detector.last_meaningful_action,
                            "last_failed_action": detector.last_failed_action,
                            "failure_reason": stall_reason,
                            "recovery_attempts": budget.total_recovery_attempts,
                            "files_created_or_modified": list(detector.modified_files),
                            "verification_status": latest_verification_summary or "Not passed",
                            "remaining_known_work": (
                                "Deliverables unverified or failing action unresolved; "
                                "human or changed approach required."
                            ),
                        }
                        ev = {
                            "step": step,
                            "classification": (
                                turn_failure_assessment.classification.value
                                if turn_failure_assessment is not None
                                else stagn_val
                            ),
                            "disposition": (
                                turn_failure_assessment.disposition.value
                                if turn_failure_assessment is not None
                                else "requires_changed_action"
                            ),
                            "stagnation_type": stagn_val,
                            "action_signature": turn_stagnation_report.action_signature,
                            "progress_made": False,
                            "reason": stall_reason[:240],
                            "outcome": "stalled",
                            "budget_snapshot": budget.snapshot(),
                        }
                        recovery_events.append(ev)
                        if self.tracer is not None:
                            self.tracer.record_recovery(ev)

                        intended_result = _build_result(
                            status=AgentStatus.STALLED,
                            final_response=None,
                            steps_executed=step,
                            tool_executions=tool_records,
                            error_message=stall_reason,
                            completion_requested=completion_requested_flag,
                            completion_accepted=False,
                            verified=False,
                        )
                        self._terminal_result = intended_result
                        return self._finalize_terminal(
                            intended_result=intended_result,
                            drain_message=f"Execution stalled: {stall_reason}",
                            terminal_message=f"Task stalled: {stall_reason}",
                            tool_records=tool_records,
                            step=step,
                            run_call_info=run_call_info,
                        )

            # Fallback return for maximum step exhaustion if while loop terminates
            drain_msg = f"Execution halted: Maximum step limit ({effective_max_steps}) reached."
            term_msg = f"Task stopped: Maximum execution steps ({effective_max_steps}) reached without completion."
            intended_result = _build_result(
                status=AgentStatus.MAX_STEPS_EXCEEDED,
                steps_executed=step,
                tool_executions=list(tool_records),
                error_message=f"Agent reached maximum execution steps ({effective_max_steps}).",
                completion_requested=completion_requested_flag,
                completion_accepted=False,
                verified=False,
            )
            self._terminal_result = intended_result
            return self._finalize_terminal(
                intended_result=intended_result,
                drain_message=drain_msg,
                terminal_message=term_msg,
                tool_records=tool_records,
                step=step,
                run_call_info=run_call_info,
            )

        except KeyboardInterrupt:
            if self._terminal_result is not None:
                intended_result = self._terminal_result
            else:
                intended_result = _build_result(
                    status=AgentStatus.CANCELLED,
                    steps_executed=step,
                    tool_executions=tool_records,
                    error_message="Task execution cancelled by user.",
                    completion_requested=completion_requested_flag,
                    completion_accepted=False,
                    verified=False,
                )
                self._terminal_result = intended_result

            drain_msg, term_msg = self._get_termination_messages_for_result(intended_result)
            return self._finalize_terminal(
                intended_result=intended_result,
                drain_message=drain_msg,
                terminal_message=term_msg,
                tool_records=tool_records,
                step=step,
                run_call_info=run_call_info,
                is_recovery=True,
            )

        except SystemExit:
            raise

        except Exception as err:
            if self._terminal_result is not None:
                intended_result = self._terminal_result
                drain_msg, term_msg = self._get_termination_messages_for_result(intended_result)
                return self._finalize_terminal(
                    intended_result=intended_result,
                    drain_message=drain_msg,
                    terminal_message=term_msg,
                    tool_records=tool_records,
                    step=step,
                    run_call_info=run_call_info,
                    initial_cleanup_errors=[err],
                    is_recovery=True,
                )

            # Unexpected exception before terminal decision was prepared
            try:
                cleanup_errors = self._perform_independent_cleanup(
                    drain_message="Execution aborted due to unexpected internal error.",
                    terminal_message=f"Task aborted: Internal error: {err}",
                    tool_records=tool_records,
                    step=step,
                    run_call_info=run_call_info,
                    is_recovery=True,
                )
            except SystemExit:
                raise
            except KeyboardInterrupt as ki:
                cleanup_errors = [ki]

            if cleanup_errors:
                err_details = "; ".join(str(e) for e in cleanup_errors)
                raise AgentExecutionError(
                    f"Unexpected agent error: {err} (Note: cleanup encountered errors: {err_details})",
                    cause=err,
                ) from err

            raise AgentExecutionError(f"Unexpected agent error: {err}", cause=err) from err

        finally:
            self._terminal_checkpoint_handler = None
            self._terminal_metrics_handler = None
            collector.on_event = None
            self._active_collector = None
            if self.tracer is not None:
                self.tracer.on_write_error = None
            self._active_evidence_registry = None
            self._active_verification_plan = None
            self._active_task_text = ""
            self._active_expected_deliverables = None
