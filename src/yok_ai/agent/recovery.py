"""Generic response anomaly classification, failure taxonomy, and bounded recovery engine for YOK AI.

Classifies LLM response anomalies (empty, length-truncated, malformed tool calls, inappropriate
text-only responses, provider failures) and tool failures (argument errors, syntax errors,
ambiguous edits, missing targets, verification failures, policy/security denials) using
structured metadata rather than benchmark-specific heuristics.
"""

from enum import Enum
import re
from typing import Any, Dict, Optional, Sequence

import httpx
from pydantic import BaseModel, ConfigDict, Field

from yok_ai.exceptions import (
    ModelResponseError,
    ProviderConnectionError,
)
from yok_ai.llm.types import FinishReason, GenerationResponse
from yok_ai.tools.results import ToolErrorCategory, ToolExecutionOutcome


class RecoveryClassification(str, Enum):
    """Typed taxonomy for response and execution anomalies eligible for diagnosis."""

    EMPTY_RESPONSE = "empty_response"
    TRUNCATED_LENGTH = "truncated_length"
    MALFORMED_TOOL_CALL = "malformed_tool_call"
    TEXT_ONLY = "text_only"
    PROVIDER_FAILURE = "provider_failure"
    TOOL_ARGUMENT_ERROR = "tool_argument_error"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    SYNTAX_ERROR = "syntax_error"
    AMBIGUOUS_EDIT = "ambiguous_edit"
    VERIFICATION_FAILURE = "verification_failure"
    POLICY_DENIED = "policy_denied"


class RecoveryDisposition(str, Enum):
    """Actionability disposition controlling how the controller handles a failure."""

    RETRYABLE = "retryable"
    REQUIRES_CHANGED_ACTION = "requires_changed_action"
    REQUIRES_USER_INTERVENTION = "requires_user_intervention"
    NON_RETRYABLE = "non_retryable"
    SECURITY_DENIED = "security_denied"


class ResponseAnomalyAssessment(BaseModel):
    """Structured classification of an LLM generation response or provider exception."""

    model_config = ConfigDict(extra="forbid")

    is_anomaly: bool = Field(..., description="True when response/exception represents an anomaly")
    classification: Optional[RecoveryClassification] = Field(
        default=None, description="Typed recovery category"
    )
    disposition: RecoveryDisposition = Field(..., description="Retryability/handling disposition")
    reason: str = Field(..., description="Concise factual diagnostic explanation")
    recoverable: bool = Field(..., description="Whether bounded automatic recovery is permitted")
    directive: str = Field(
        default="", description="Actionable generic corrective directive for model regeneration"
    )


class ToolFailureAssessment(BaseModel):
    """Structured classification of a tool execution error, policy block, or verification rejection."""

    model_config = ConfigDict(extra="forbid")

    classification: RecoveryClassification = Field(..., description="Typed failure category")
    disposition: RecoveryDisposition = Field(..., description="Actionability disposition")
    reason: str = Field(..., description="Structured failure explanation")
    tool_name: str = Field(..., description="Tool name associated with the failure")
    target_path: Optional[str] = Field(default=None, description="Relevant target file or directory")
    error_category: Optional[str] = Field(
        default=None, description="Normalized ToolErrorCategory value when available"
    )
    directive: str = Field(
        default="", description="Actionable generic guidance for resolving the failure"
    )


class RecoveryBudgetConfig(BaseModel):
    """Bounded invocation and intervention ceilings for Phase 4 recovery."""

    model_config = ConfigDict(extra="forbid")

    max_empty_response_retries: int = Field(default=2, ge=0, le=10)
    max_truncated_response_retries: int = Field(default=2, ge=0, le=10)
    max_malformed_response_retries: int = Field(default=2, ge=0, le=10)
    max_consecutive_text_replies: int = Field(default=2, ge=1, le=10)
    max_stagnation_interventions: int = Field(default=2, ge=0, le=10)
    max_transient_provider_retries: int = Field(default=1, ge=0, le=5)
    max_total_recovery_attempts: int = Field(default=8, ge=0, le=30)
    max_planner_replans: int = Field(default=0, ge=0, le=3)


class RecoveryBudgetTracker:
    """Enforces cumulative and per-anomaly recovery limits across a single agent run.

    Cumulative total_recovery_attempts is monotonically non-decreasing across the run
    and is NEVER reset by local stagnation counter resets.
    """

    def __init__(self, config: Optional[RecoveryBudgetConfig] = None) -> None:
        self.config = config or RecoveryBudgetConfig()
        self.empty_retries_used: int = 0
        self.truncated_retries_used: int = 0
        self.malformed_retries_used: int = 0
        self.text_only_interventions_used: int = 0
        self.stagnation_interventions_used: int = 0
        self.transient_provider_retries_used: int = 0
        self.planner_replans_used: int = 0
        self.total_recovery_attempts: int = 0

    def _category_limit_and_used(self, classification: str) -> tuple[int, int]:
        if classification == RecoveryClassification.EMPTY_RESPONSE.value:
            return self.config.max_empty_response_retries, self.empty_retries_used
        if classification == RecoveryClassification.TRUNCATED_LENGTH.value:
            return self.config.max_truncated_response_retries, self.truncated_retries_used
        if classification == RecoveryClassification.MALFORMED_TOOL_CALL.value:
            return self.config.max_malformed_response_retries, self.malformed_retries_used
        if classification == RecoveryClassification.TEXT_ONLY.value:
            return max(0, self.config.max_consecutive_text_replies - 1), self.text_only_interventions_used
        if classification == RecoveryClassification.PROVIDER_FAILURE.value:
            return self.config.max_transient_provider_retries, self.transient_provider_retries_used
        if classification == "stagnation_intervention":
            return self.config.max_stagnation_interventions, self.stagnation_interventions_used
        if classification == "planner_replan":
            return self.config.max_planner_replans, self.planner_replans_used
        return 0, 0

    def can_attempt(self, classification: str) -> bool:
        """Return True iff both the specific category limit and cumulative total cap allow retry."""
        if self.total_recovery_attempts >= self.config.max_total_recovery_attempts:
            return False
        limit, used = self._category_limit_and_used(classification)
        return used < limit

    def consume(self, classification: str) -> bool:
        """Consume one recovery attempt if permitted by budget, else return False."""
        if not self.can_attempt(classification):
            return False

        if classification == RecoveryClassification.EMPTY_RESPONSE.value:
            self.empty_retries_used += 1
        elif classification == RecoveryClassification.TRUNCATED_LENGTH.value:
            self.truncated_retries_used += 1
        elif classification == RecoveryClassification.MALFORMED_TOOL_CALL.value:
            self.malformed_retries_used += 1
        elif classification == RecoveryClassification.TEXT_ONLY.value:
            self.text_only_interventions_used += 1
        elif classification == RecoveryClassification.PROVIDER_FAILURE.value:
            self.transient_provider_retries_used += 1
        elif classification == "stagnation_intervention":
            self.stagnation_interventions_used += 1
        elif classification == "planner_replan":
            self.planner_replans_used += 1
        else:
            return False

        self.total_recovery_attempts += 1
        return True

    def snapshot(self) -> Dict[str, Any]:
        """Return a serializable budget usage dictionary."""
        return {
            "empty_retries_used": self.empty_retries_used,
            "truncated_retries_used": self.truncated_retries_used,
            "malformed_retries_used": self.malformed_retries_used,
            "text_only_interventions_used": self.text_only_interventions_used,
            "stagnation_interventions_used": self.stagnation_interventions_used,
            "transient_provider_retries_used": self.transient_provider_retries_used,
            "planner_replans_used": self.planner_replans_used,
            "total_recovery_attempts": self.total_recovery_attempts,
            "max_total_recovery_attempts": self.config.max_total_recovery_attempts,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize complete RecoveryBudgetTracker state including configured limits."""
        return {
            "config": self.config.model_dump(mode="json"),
            "empty_retries_used": self.empty_retries_used,
            "truncated_retries_used": self.truncated_retries_used,
            "malformed_retries_used": self.malformed_retries_used,
            "text_only_interventions_used": self.text_only_interventions_used,
            "stagnation_interventions_used": self.stagnation_interventions_used,
            "transient_provider_retries_used": self.transient_provider_retries_used,
            "planner_replans_used": self.planner_replans_used,
            "total_recovery_attempts": self.total_recovery_attempts,
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        override_config: Optional[RecoveryBudgetConfig] = None,
    ) -> "RecoveryBudgetTracker":
        """Restore RecoveryBudgetTracker faithfully without resetting cumulative usage counters."""
        if not isinstance(data, dict):
            raise ValueError("Serialized RecoveryBudgetTracker must be a dict.")
        cfg = (
            override_config
            if override_config is not None
            else RecoveryBudgetConfig.model_validate(data.get("config") or {})
        )
        tracker = cls(cfg)
        for field_name in (
            "empty_retries_used",
            "truncated_retries_used",
            "malformed_retries_used",
            "text_only_interventions_used",
            "stagnation_interventions_used",
            "transient_provider_retries_used",
            "planner_replans_used",
            "total_recovery_attempts",
        ):
            val = data.get(field_name, 0)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Invalid counter '{field_name}' in RecoveryBudgetTracker state.")
            setattr(tracker, field_name, val)
        return tracker


_CODE_SNIPPET_RE = re.compile(
    r"```|^\s*(?:def|class|import|from|export\s+|function\s+)\s+\w+",
    re.MULTILINE,
)
_COMPLETION_CLAIM_RE = re.compile(
    r"\b(?:all\s+done|task\s+(?:is\s+)?complete[d]?|finished|implemented|fixed\s+the\s+bug)\b",
    re.IGNORECASE,
)


def _format_tool_list(tool_names: Optional[Sequence[str]]) -> str:
    if not tool_names:
        return "registered workspace tools"
    return ", ".join(sorted(set(tool_names)))


def assess_generation_response(
    response: GenerationResponse,
    *,
    tool_names: Optional[Sequence[str]] = None,
) -> ResponseAnomalyAssessment:
    """Assess an LLM GenerationResponse for finish-reason and structural anomalies."""
    tools_str = _format_tool_list(tool_names)

    if response.finish_reason == FinishReason.ERROR:
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.PROVIDER_FAILURE,
            disposition=RecoveryDisposition.NON_RETRYABLE,
            reason="Model reported finish_reason=ERROR",
            recoverable=False,
        )

    if response.finish_reason == FinishReason.LENGTH:
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.TRUNCATED_LENGTH,
            disposition=RecoveryDisposition.RETRYABLE,
            reason="Model output truncated due to token limit (finish_reason=LENGTH)",
            recoverable=True,
            directive=(
                "[System Recovery: Truncated Output] Your previous response was cut off at the token limit "
                "(finish_reason=LENGTH). Any partial or truncated output was discarded and NOT executed. "
                f"Respond with ONE concise, complete tool call using [{tools_str}] "
                "(or split large file writes into smaller steps)."
            ),
        )

    if response.finish_reason == FinishReason.TOOL_CALLS and not response.has_tool_calls:
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.MALFORMED_TOOL_CALL,
            disposition=RecoveryDisposition.RETRYABLE,
            reason="Model reported finish_reason=TOOL_CALLS but returned no tool calls",
            recoverable=True,
            directive=(
                "[System Recovery: Malformed Tool Call] Your previous response signaled tool_calls "
                "but produced no valid parsed tool invocations. Emit a valid native tool call "
                f"using ONLY registered tools [{tools_str}] and valid JSON matching the tool parameter contract."
            ),
        )

    if not response.has_tool_calls and (not response.content or not response.content.strip()):
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.EMPTY_RESPONSE,
            disposition=RecoveryDisposition.RETRYABLE,
            reason="Model returned empty response without tool calls",
            recoverable=True,
            directive=(
                "[System Recovery: Empty Response] Your previous reply contained no text and no tool calls. "
                f"Emit ONE valid next tool call using [{tools_str}] (or call 'finish_task' if all "
                "deliverables are complete and verified)."
            ),
        )

    return ResponseAnomalyAssessment(
        is_anomaly=False,
        classification=None,
        disposition=RecoveryDisposition.RETRYABLE,
        reason="Response structure is valid",
        recoverable=False,
    )


def classify_provider_exception(
    err: Exception,
    *,
    tool_names: Optional[Sequence[str]] = None,
) -> ResponseAnomalyAssessment:
    """Distinguish recoverable malformed/transient provider errors from fatal provider/connection failures."""
    msg = str(err)
    msg_lower = msg.lower()
    tools_str = _format_tool_list(tool_names)

    # Missing model / explicit HTTP 404 / connection refused are strictly non-retryable
    if "not found on ollama server" in msg_lower or "http 404" in msg_lower or "endpoint not found" in msg_lower:
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.PROVIDER_FAILURE,
            disposition=RecoveryDisposition.NON_RETRYABLE,
            reason=msg,
            recoverable=False,
        )

    if isinstance(err, ModelResponseError):
        # Malformed JSON payload / invalid tool-call decoding / broken <think> tags from model output
        is_malformed = any(
            marker in msg_lower
            for marker in (
                "tool",
                "json",
                "think",
                "unterminated",
                "decode",
                "argument",
                "function name",
                "dictionary",
            )
        )
        if is_malformed:
            return ResponseAnomalyAssessment(
                is_anomaly=True,
                classification=RecoveryClassification.MALFORMED_TOOL_CALL,
                disposition=RecoveryDisposition.RETRYABLE,
                reason=f"Malformed model output: {msg}",
                recoverable=True,
                directive=(
                    "[System Recovery: Malformed Tool Output] The previous model output could not be "
                    f"parsed cleanly ({msg}). Return strictly valid arguments matching one of the registered "
                    f"tools [{tools_str}] and close any reasoning tags cleanly."
                ),
            )
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.PROVIDER_FAILURE,
            disposition=RecoveryDisposition.NON_RETRYABLE,
            reason=msg,
            recoverable=False,
        )

    if isinstance(err, ProviderConnectionError):
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.PROVIDER_FAILURE,
            disposition=RecoveryDisposition.NON_RETRYABLE,
            reason=msg,
            recoverable=False,
        )

    # Generic ProviderError: only retry explicit transient timeouts or 429/502/503 overload responses
    cause = getattr(err, "cause", None) or getattr(err, "__cause__", None)
    is_transient = isinstance(cause, httpx.TimeoutException) or any(
        tok in msg_lower
        for tok in ("timed out", "http 429", "rate limit", "http 502", "http 503", "service unavailable")
    )
    if is_transient:
        return ResponseAnomalyAssessment(
            is_anomaly=True,
            classification=RecoveryClassification.PROVIDER_FAILURE,
            disposition=RecoveryDisposition.RETRYABLE,
            reason=msg,
            recoverable=True,
            directive=(
                "[System Recovery: Transient Request Retry] The previous inference request failed "
                "with a transient timeout or service availability error. Continue with one concise valid next action."
            ),
        )

    return ResponseAnomalyAssessment(
        is_anomaly=True,
        classification=RecoveryClassification.PROVIDER_FAILURE,
        disposition=RecoveryDisposition.NON_RETRYABLE,
        reason=msg,
        recoverable=False,
    )


def assess_text_only_response(
    content: str,
    *,
    finish_tool_available: bool,
    tool_names: Optional[Sequence[str]] = None,
) -> ResponseAnomalyAssessment:
    """Classify plain-text responses without tool calls when finish_task gating is active."""
    if not finish_tool_available:
        return ResponseAnomalyAssessment(
            is_anomaly=False,
            classification=None,
            disposition=RecoveryDisposition.RETRYABLE,
            reason="Legacy plain-text completion permitted when finish_task is not registered.",
            recoverable=False,
        )

    stripped = (content or "").strip()
    tools_str = _format_tool_list(tool_names)

    if _CODE_SNIPPET_RE.search(stripped):
        directive = (
            "[System Guidance] Your response included code or implementation snippets in plain text "
            "without invoking workspace tools. Never write code only in prose. Use 'write_file' or 'edit_file' "
            "to commit files directly to the workspace, verify them via 'run_command', and then call 'finish_task'."
        )
        reason = "Model emitted ungrounded code/prose instead of writing workspace files via tools."
    elif "?" in stripped:
        directive = (
            "[System Guidance] Your response asked a conversational question instead of proceeding autonomously. "
            f"Inspect the workspace using registered tools [{tools_str}], complete the remaining deliverables, "
            "verify them, and then invoke 'finish_task'."
        )
        reason = "Model responded with conversational questions instead of invoking tools."
    elif _COMPLETION_CLAIM_RE.search(stripped):
        directive = (
            "[System Guidance] Your response claimed completion in plain text, but 'finish_task' was not called. "
            "Plain-text claims do not complete the task. Run verification if still needed, and call 'finish_task' "
            "with a concrete summary and observed verification_evidence."
        )
        reason = "Model claimed completion in plain text without invoking finish_task."
    else:
        directive = (
            "[System Guidance] Your response contained plain text without tool calls, "
            "but the task is not yet complete. Please execute the next tool action to continue "
            "the task, or call 'finish_task' with summary and verification evidence once all deliverables are complete and verified."
        )
        reason = "Model returned non-actionable text-only response while finish_task is required."

    return ResponseAnomalyAssessment(
        is_anomaly=True,
        classification=RecoveryClassification.TEXT_ONLY,
        disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
        reason=reason,
        recoverable=True,
        directive=directive,
    )


def classify_tool_failure(
    tool_name: str,
    arguments: Dict[str, Any],
    output: str,
    *,
    outcome: Optional[ToolExecutionOutcome] = None,
    approval_decision: Optional[str] = None,
    exit_code: Optional[int] = None,
    tool_contract_hint: Optional[str] = None,
) -> ToolFailureAssessment:
    """Classify a tool execution failure or denial using structured outcome fields first."""
    target_path = (
        outcome.path
        if (outcome is not None and outcome.path)
        else (str(arguments.get("path")) if isinstance(arguments, dict) and arguments.get("path") else None)
    )
    err_cat = outcome.error_category.value if outcome is not None else None
    out_lower = (output or "").lower()

    # 1. Policy & security denials (non-bypassable / security boundary)
    if (
        err_cat == ToolErrorCategory.POLICY_DENIED.value
        or approval_decision == "deny"
    ):
        return ToolFailureAssessment(
            classification=RecoveryClassification.POLICY_DENIED,
            disposition=RecoveryDisposition.SECURITY_DENIED,
            reason=output.strip() or "Action denied by non-bypassable security policy.",
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat or ToolErrorCategory.POLICY_DENIED.value,
            directive=(
                "Security Policy Denial: Do NOT retry this command, and NEVER attempt encoded, obfuscated, "
                "nested-interpreter, or alternate commands to bypass security policy. Choose an authorized "
                "alternative tool/approach consistent with the task or report the block honestly."
            ),
        )

    if err_cat == ToolErrorCategory.SECURITY_ERROR.value:
        return ToolFailureAssessment(
            classification=RecoveryClassification.POLICY_DENIED,
            disposition=RecoveryDisposition.SECURITY_DENIED,
            reason=output.strip() or "Workspace path/security boundary violated.",
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat,
            directive=(
                "Workspace Security Error: Keep all paths strictly inside the workspace root using valid "
                "relative paths without traversal ('..'), UNC prefixes, device names, or symlinks."
            ),
        )

    if err_cat == ToolErrorCategory.APPROVAL_DENIED.value or "denied by approval policy" in out_lower or "no approval callback" in out_lower:
        return ToolFailureAssessment(
            classification=RecoveryClassification.POLICY_DENIED,
            disposition=RecoveryDisposition.REQUIRES_USER_INTERVENTION,
            reason=output.strip() or "Protected action denied by operator/approval configuration.",
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat or ToolErrorCategory.APPROVAL_DENIED.value,
            directive=(
                "Authorization Required/Denied: Do NOT repeat the unapproved action unchanged or try to bypass "
                "authorization checks. Proceed only with authorized read-only inspection or report the unmet approval need."
            ),
        )

    # 2. Schema / argument errors
    if err_cat == ToolErrorCategory.ARGUMENT_ERROR.value or "invalid arguments for tool" in out_lower:
        hint = f" Contract: {tool_contract_hint}" if tool_contract_hint else ""
        return ToolFailureAssessment(
            classification=RecoveryClassification.TOOL_ARGUMENT_ERROR,
            disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
            reason=output.strip(),
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat or ToolErrorCategory.ARGUMENT_ERROR.value,
            directive=(
                f"Tool Argument Error on '{tool_name}': Fix parameter names, types, and value constraints "
                f"before calling '{tool_name}' again.{hint}"
            ),
        )

    # 3. Pre-commit syntax rejection
    if (
        err_cat == ToolErrorCategory.SYNTAX_ERROR.value
        or (outcome is not None and outcome.syntax_status == "invalid")
    ):
        path_label = target_path or "the file"
        return ToolFailureAssessment(
            classification=RecoveryClassification.SYNTAX_ERROR,
            disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
            reason=output.strip(),
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat or ToolErrorCategory.SYNTAX_ERROR.value,
            directive=(
                f"Pre-commit Syntax Rejection on '{path_label}': The candidate change was NOT committed. "
                f"If '{path_label}' already exists, inspect exact lines using read_file(path='{path_label}', "
                "include_line_numbers=True) first, preserve indentation and delimiters, and submit syntactically valid code."
            ),
        )

    # 4. Ambiguous edit_file match (Failure B)
    if tool_name == "edit_file" and "ambiguous edit target" in out_lower:
        path_label = target_path or "the file"
        return ToolFailureAssessment(
            classification=RecoveryClassification.AMBIGUOUS_EDIT,
            disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
            reason=output.strip(),
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat or ToolErrorCategory.EXECUTION_ERROR.value,
            directive=(
                f"Ambiguous Edit Target in '{path_label}': 'old_text' matched multiple locations and the file "
                f"was not modified. Inspect the cited line numbers with read_file(path='{path_label}', "
                "include_line_numbers=True), then either include unique surrounding context in 'old_text' "
                "or specify a narrower 'start_line'/'end_line' spanning ONLY the single occurrence to edit."
            ),
        )

    # 5. Missing edit_file target (Failure A)
    if tool_name == "edit_file" and (
        err_cat == ToolErrorCategory.NOT_FOUND.value or "exact target 'old_text' was not found" in out_lower
    ):
        path_label = target_path or "the file"
        return ToolFailureAssessment(
            classification=RecoveryClassification.TOOL_EXECUTION_ERROR,
            disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
            reason=output.strip(),
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat or ToolErrorCategory.NOT_FOUND.value,
            directive=(
                f"Edit Target Not Found in '{path_label}': Verify exact file lines, indentation, whitespace, "
                f"and line breaks by calling read_file(path='{path_label}', include_line_numbers=True) first; "
                "do not compress multi-line functions onto one line or guess unseen text."
            ),
        )

    # 6. Verification or shell failures
    if tool_name == "finish_task" or (
        tool_name == "run_command" and (exit_code is not None and exit_code != 0)
    ):
        return ToolFailureAssessment(
            classification=RecoveryClassification.VERIFICATION_FAILURE,
            disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
            reason=output.strip() or f"Command or completion verification failed (exit_code={exit_code}).",
            tool_name=tool_name,
            target_path=target_path,
            error_category=err_cat,
            directive=(
                "Verification/Command Failure: Inspect the failing command output or error details cleanly, "
                "fix the underlying root cause or cwd/command invocation, and rerun verification."
            ),
        )

    return ToolFailureAssessment(
        classification=RecoveryClassification.TOOL_EXECUTION_ERROR,
        disposition=RecoveryDisposition.REQUIRES_CHANGED_ACTION,
        reason=output.strip() or f"Tool '{tool_name}' execution failed.",
        tool_name=tool_name,
        target_path=target_path,
        error_category=err_cat or ToolErrorCategory.EXECUTION_ERROR.value,
        directive=(
            f"Tool Execution Error on '{tool_name}': Review the diagnostic output carefully and select "
            "a meaningfully different, valid action."
        ),
    )


def build_stagnation_intervention_directive(
    *,
    stagnation_type: str,
    stagnation_description: str,
    last_tool_name: str,
    last_arguments: Dict[str, Any],
    last_error_message: str,
    failure_assessment: Optional[ToolFailureAssessment] = None,
    tool_contract_hint: Optional[str] = None,
    recommended_action: Optional[str] = None,
) -> str:
    """Build a structured, generic corrective intervention prompt after stagnation detection."""
    cat = (
        failure_assessment.classification.value
        if failure_assessment is not None
        else stagnation_type
    )
    parts = [
        f"[System Stagnation Intervention — {stagnation_type}]",
        f"- Failure Category: {cat}",
        f"- Previous Repeated Action: {last_tool_name}({last_arguments})",
    ]
    if last_error_message:
        concise_err = " ".join(last_error_message.strip().splitlines())[:400]
        parts.append(f"- Observed Error: {concise_err}")
    parts.append(f"- Why Repeating Is Ineffective: {stagnation_description}")
    if tool_contract_hint:
        parts.append(f"- Relevant Tool Contract ({last_tool_name}): {tool_contract_hint}")
    if failure_assessment is not None and failure_assessment.directive:
        parts.append(f"- Required Next Approach: {failure_assessment.directive}")
    elif recommended_action:
        parts.append(f"- Required Next Approach: {recommended_action}")
    parts.append(
        "- Constraint: Do NOT repeat the exact same failing call or arguments. Inspect actual file "
        "state or select a genuinely different valid action."
    )
    return "\n".join(parts)
