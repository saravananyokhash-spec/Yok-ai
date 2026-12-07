"""Authoritative runtime telemetry collector synchronized across controller and resume."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set
import uuid

from yok_ai.metrics.aggregation import (
    aggregate_model_role_metrics,
    aggregate_token_metrics,
    safe_rate,
)
from yok_ai.metrics.events import ExecutionEvent, ExecutionEventType
from yok_ai.metrics.redaction import redact_payload_with_stats, redact_text
from yok_ai.metrics.types import (
    BudgetMetrics,
    CheckpointMetrics,
    FilesystemMetrics,
    ModelInvocationRecord,
    PerToolMetrics,
    RecoveryEpisode,
    RecoveryMetrics,
    RunMetrics,
    StagnationMetrics,
    TelemetryCompleteness,
    TimingMetrics,
    ToolExecutionMetrics,
    VerificationMetrics,
)

CANONICAL_TOOL_NAMES: tuple[str, ...] = (
    "list_directory",
    "read_file",
    "write_file",
    "edit_file",
    "search_files",
    "run_command",
    "create_directory",
    "validate_project",
    "finish_task",
)

_MAX_RETAINED_EVENTS = 1000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso_seconds_diff(start_iso: str, end_iso: Optional[str]) -> Optional[float]:
    if not start_iso or not end_iso:
        return None
    try:
        dt_start = datetime.fromisoformat(start_iso)
        dt_end = datetime.fromisoformat(end_iso)
        delta = (dt_end - dt_start).total_seconds()
        return round(max(0.0, delta), 6)
    except Exception:
        return None


class TelemetryCollector:
    """Single source of truth collecting typed events and building RunMetrics without double-counting."""

    def __init__(
        self,
        *,
        run_id: str,
        execution_mode: str,
        configured_models: Dict[str, Optional[str]],
        configured_limits: Optional[Dict[str, Optional[int]]] = None,
        task_summary: Optional[str] = None,
        workspace_root: Optional[str] = None,
        initial_file_fingerprints: Optional[Dict[str, str]] = None,
        session_id: Optional[str] = None,
        started_at: Optional[str] = None,
        monotonic_clock: Any = None,
    ) -> None:
        self.run_id = run_id
        self.execution_mode = execution_mode
        self.configured_models = dict(configured_models)
        self.configured_limits = dict(configured_limits or {})
        self.task_summary = redact_text(task_summary or "")[:240] or None
        self.workspace_root = workspace_root

        self._clock = monotonic_clock or time.perf_counter
        self.session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        self.session_ids: List[str] = [self.session_id]
        self.started_at = started_at or _utc_now_iso()
        self.finished_at: Optional[str] = None
        self._session_start_mono: float = float(self._clock())
        self._prior_active_seconds: float = 0.0

        self._next_seq: int = 1
        self.events: List[ExecutionEvent] = []
        self.on_event: Optional[Callable[[ExecutionEvent], None]] = None

        # Deduplicated model invocations keyed by invocation_id
        self._invocations: List[ModelInvocationRecord] = []
        self._seen_invocation_ids: Set[str] = set()

        # Deduplicated tool lifecycle state keyed by logical tool_call_id
        self._tool_states: Dict[str, Dict[str, Any]] = {}
        self._tool_order: List[str] = []

        # Recovery episodes and counters
        self._episodes: List[RecoveryEpisode] = []
        self._recovery_counts: Dict[str, int] = {
            "inline_response_regenerations": 0,
            "corrective_react_turns": 0,
            "provider_retries": 0,
            "tool_argument_repair_attempts": 0,
            "syntax_repair_attempts": 0,
            "verification_repair_attempts": 0,
            "stagnation_interventions": 0,
            "planner_replanning_attempts": 0,
            "exhausted_recovery_budgets": 0,
        }
        self._recovery_class_dist: Dict[str, int] = {}

        # Stagnation counters
        self._stagnation_counts: Dict[str, int] = {
            "duplicate_action_detections": 0,
            "repeated_failure_detections": 0,
            "noop_edits": 0,
            "read_without_progress_detections": 0,
            "circular_loop_detections": 0,
            "unchanged_verification_failures": 0,
            "repeated_finish_rejections": 0,
            "intervention_attempts": 0,
            "stalled_terminations": 0,
            "measurable_progress_events": 0,
        }

        # Verification timing & counters
        self._verification_static_seconds: float = 0.0
        self._reverification_attempts: int = 0
        self._has_prior_verification_run: bool = False

        # Checkpoint stats & timing
        self._checkpoint_counts: Dict[str, int] = {
            "save_attempts": 0,
            "successful_saves": 0,
            "failed_saves": 0,
            "resume_attempts": 0,
            "successful_restorations": 0,
            "rejected_restorations": 0,
            "interrupted_sessions": 0,
            "resumed_sessions": 0,
            "explicit_budget_extensions": 0,
        }
        self._checkpoint_persistence_seconds: float = 0.0
        self._approval_waiting_seconds: Optional[float] = None

        # Filesystem baseline and observed deltas
        self._initial_fingerprints: Optional[Dict[str, str]] = (
            dict(initial_file_fingerprints) if initial_file_fingerprints is not None else None
        )
        self._final_fingerprints: Optional[Dict[str, str]] = None
        self._created_dirs: Set[str] = set()
        self._fs_counts: Dict[str, int] = {
            "directories_created": 0,
            "noop_writes": 0,
            "rejected_writes": 0,
            "syntax_rejected_mutations": 0,
            "mutation_operations_count": 0,
        }
        self._unique_affected_paths: List[str] = []

        # Completeness, failures, and warnings
        self._checkpoint_restored: bool = False
        self._trace_write_failures: int = 0
        self._metrics_export_failures: int = 0
        self._redaction_count: int = 0
        self._warnings: List[str] = []

    def add_warning(self, warning: str) -> None:
        clean = redact_text(warning).strip()
        if clean and clean not in self._warnings:
            self._warnings.append(clean)

    def current_session_elapsed_seconds(self) -> float:
        return max(0.0, float(self._clock()) - self._session_start_mono)

    def active_execution_seconds(self) -> float:
        return round(self._prior_active_seconds + self.current_session_elapsed_seconds(), 6)

    def emit_event(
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
    ) -> ExecutionEvent:
        seq = self._next_seq
        self._next_seq += 1
        evt = ExecutionEvent(
            run_id=self.run_id,
            session_id=self.session_id,
            sequence=seq,
            event_type=event_type,
            step=step,
            model_role=model_role,
            model_id=model_id,
            invocation_id=invocation_id,
            tool_call_id=tool_call_id,
            duration_seconds=(
                round(max(0.0, float(duration_seconds)), 6)
                if duration_seconds is not None
                else None
            ),
            metadata=metadata or {},
        )
        self.events.append(evt)
        if len(self.events) > _MAX_RETAINED_EVENTS:
            self.events = self.events[-_MAX_RETAINED_EVENTS:]
        if self.on_event is not None:
            try:
                self.on_event(evt)
            except Exception as err:
                self.record_trace_write_failure(str(err))
        return evt

    def record_model_invocation(
        self,
        *,
        invocation_id: str,
        role: str,
        configured_model: str,
        reported_model: Optional[str] = None,
        step: int = 0,
        is_recovery_regeneration: bool = False,
        is_planning: bool = False,
        succeeded: bool = True,
        empty_response: bool = False,
        truncated_response: bool = False,
        malformed_tool_call: bool = False,
        finish_reason: Optional[str] = None,
        tool_call_source: Optional[str] = None,
        prompt_tokens_reported: Optional[int] = None,
        completion_tokens_reported: Optional[int] = None,
        request_latency_seconds: Optional[float] = None,
        provider_total_duration_seconds: Optional[float] = None,
        provider_load_duration_seconds: Optional[float] = None,
        provider_prompt_eval_duration_seconds: Optional[float] = None,
        provider_eval_duration_seconds: Optional[float] = None,
        error_message: Optional[str] = None,
    ) -> ModelInvocationRecord:
        if invocation_id in self._seen_invocation_ids:
            for existing in self._invocations:
                if existing.invocation_id == invocation_id:
                    return existing

        safe_err = redact_text(error_message) if error_message else None
        rec = ModelInvocationRecord(
            invocation_id=invocation_id,
            session_id=self.session_id,
            role=role,
            configured_model=configured_model,
            reported_model=reported_model,
            step=step,
            is_recovery_regeneration=is_recovery_regeneration,
            is_planning=is_planning,
            succeeded=succeeded,
            empty_response=empty_response,
            truncated_response=truncated_response,
            malformed_tool_call=malformed_tool_call,
            finish_reason=finish_reason,
            tool_call_source=tool_call_source,
            prompt_tokens_reported=prompt_tokens_reported,
            completion_tokens_reported=completion_tokens_reported,
            request_latency_seconds=(
                round(max(0.0, float(request_latency_seconds)), 6)
                if request_latency_seconds is not None
                else None
            ),
            provider_total_duration_seconds=provider_total_duration_seconds,
            provider_load_duration_seconds=provider_load_duration_seconds,
            provider_prompt_eval_duration_seconds=provider_prompt_eval_duration_seconds,
            provider_eval_duration_seconds=provider_eval_duration_seconds,
            error_message=safe_err,
        )
        self._seen_invocation_ids.add(invocation_id)
        self._invocations.append(rec)
        return rec

    def _ensure_tool_state(self, call_id: str, tool_name: str, step: int) -> Dict[str, Any]:
        if call_id not in self._tool_states:
            self._tool_states[call_id] = {
                "tool_call_id": call_id,
                "tool_name": tool_name,
                "step": step,
                "requested": False,
                "arg_rejected": False,
                "policy_evaluated": False,
                "approval_required": False,
                "approved": None,
                "user_denied": False,
                "policy_denied": False,
                "execution_started": False,
                "executed": False,
                "is_error": None,
                "error_category": None,
                "duration_seconds": None,
                "truncated": False,
                "outcome_recorded": False,
                "is_verification_cmd": False,
            }
            self._tool_order.append(call_id)
        return self._tool_states[call_id]

    def record_tool_requested(self, call_id: str, tool_name: str, step: int) -> None:
        st = self._ensure_tool_state(call_id, tool_name, step)
        if not st["requested"]:
            st["requested"] = True
            self.emit_event(
                ExecutionEventType.TOOL_REQUESTED,
                step=step,
                tool_call_id=call_id,
                metadata={"tool_name": tool_name},
            )

    def record_tool_approval(
        self,
        call_id: str,
        tool_name: str,
        step: int,
        *,
        policy_decision: Optional[str],
        approved: Optional[bool],
        approval_wait_seconds: Optional[float] = None,
        reason: str = "",
    ) -> None:
        st = self._ensure_tool_state(call_id, tool_name, step)
        if approval_wait_seconds is not None and approval_wait_seconds >= 0.0:
            self._approval_waiting_seconds = round(
                (self._approval_waiting_seconds or 0.0) + approval_wait_seconds, 6
            )

        if policy_decision is not None:
            st["policy_evaluated"] = True
            if policy_decision == "require_approval":
                st["approval_required"] = True

        if policy_decision == "deny":
            st["policy_denied"] = True
            st["approved"] = False
            self.emit_event(
                ExecutionEventType.TOOL_DENIED,
                step=step,
                tool_call_id=call_id,
                metadata={"tool_name": tool_name, "policy_decision": "deny", "reason": reason[:200]},
            )
        elif approved is False:
            st["user_denied"] = True
            st["approved"] = False
            self.emit_event(
                ExecutionEventType.TOOL_DENIED,
                step=step,
                tool_call_id=call_id,
                metadata={"tool_name": tool_name, "policy_decision": policy_decision, "reason": reason[:200]},
            )
        else:
            st["approved"] = approved
            if st["approval_required"]:
                self.emit_event(
                    ExecutionEventType.TOOL_APPROVED,
                    step=step,
                    tool_call_id=call_id,
                    metadata={"tool_name": tool_name, "approved": approved},
                )

    def record_tool_started(self, call_id: str, tool_name: str, step: int) -> None:
        st = self._ensure_tool_state(call_id, tool_name, step)
        st["execution_started"] = True
        self.emit_event(
            ExecutionEventType.TOOL_EXECUTION_STARTED,
            step=step,
            tool_call_id=call_id,
            metadata={"tool_name": tool_name},
        )

    def record_tool_outcome(
        self,
        call_id: str,
        tool_name: str,
        step: int,
        *,
        executed: bool,
        is_error: Optional[bool],
        error_category: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        truncated: bool = False,
        path: Optional[str] = None,
        output: str = "",
        syntax_status: Optional[str] = None,
        is_verification_cmd: bool = False,
    ) -> None:
        st = self._ensure_tool_state(call_id, tool_name, step)
        st["executed"] = bool(executed)
        st["is_error"] = is_error
        st["error_category"] = error_category
        if duration_seconds is not None and duration_seconds >= 0.0:
            st["duration_seconds"] = round(float(duration_seconds), 6)
        st["truncated"] = bool(truncated)

        if error_category == "argument_error" and not executed:
            st["arg_rejected"] = True

        # Emit finished/failed event
        if executed and is_error is False:
            self.emit_event(
                ExecutionEventType.TOOL_EXECUTION_FINISHED,
                step=step,
                tool_call_id=call_id,
                duration_seconds=st["duration_seconds"],
                metadata={
                    "tool_name": tool_name,
                    "path": path,
                    "syntax_status": syntax_status,
                },
            )
        elif executed and is_error is True:
            self.emit_event(
                ExecutionEventType.TOOL_EXECUTION_FAILED,
                step=step,
                tool_call_id=call_id,
                duration_seconds=st["duration_seconds"],
                metadata={
                    "tool_name": tool_name,
                    "path": path,
                    "error_category": error_category,
                    "syntax_status": syntax_status,
                },
            )

        first_outcome = not st.get("outcome_recorded", False)
        st["outcome_recorded"] = True
        if is_verification_cmd:
            st["is_verification_cmd"] = True

        # Verification command re-run counting (only once per tool call ID)
        if first_outcome and is_verification_cmd and executed:
            if self._has_prior_verification_run:
                self._reverification_attempts += 1
            self._has_prior_verification_run = True

        # Filesystem outcome attribution (only once per tool call ID)
        norm_path = str(path).replace("\\", "/").lstrip("./") if path else None
        if first_outcome and tool_name == "create_directory" and executed and is_error is False:
            if norm_path and norm_path not in self._created_dirs:
                self._created_dirs.add(norm_path)
                self._fs_counts["directories_created"] += 1
            elif not norm_path:
                self._fs_counts["directories_created"] += 1
        elif first_outcome and tool_name in ("write_file", "edit_file"):
            if executed and is_error is False:
                self._fs_counts["mutation_operations_count"] += 1
                if norm_path and norm_path not in self._unique_affected_paths:
                    self._unique_affected_paths.append(norm_path)
            elif is_error is True:
                if error_category == "syntax_error":
                    self._fs_counts["syntax_rejected_mutations"] += 1
                elif tool_name == "edit_file" and "identical" in (output or "").lower():
                    self._fs_counts["noop_writes"] += 1
                elif executed:
                    self._fs_counts["rejected_writes"] += 1

    def start_recovery_episode(
        self,
        *,
        step: int,
        classification: str,
        action_type: str,
        target_tool: Optional[str] = None,
        target_path: Optional[str] = None,
        note: str = "",
    ) -> str:
        ep_id = f"rec_{len(self._episodes) + 1}_{uuid.uuid4().hex[:6]}"
        self._recovery_class_dist[classification] = self._recovery_class_dist.get(classification, 0) + 1

        if action_type == "inline_regeneration":
            self._recovery_counts["inline_response_regenerations"] += 1
        elif action_type == "provider_retry":
            self._recovery_counts["provider_retries"] += 1
        elif action_type == "stagnation_intervention":
            self._recovery_counts["stagnation_interventions"] += 1
        elif action_type == "planner_replan":
            self._recovery_counts["planner_replanning_attempts"] += 1
        elif action_type == "corrective_turn":
            self._recovery_counts["corrective_react_turns"] += 1

        if classification == "tool_argument_error":
            self._recovery_counts["tool_argument_repair_attempts"] += 1
        elif classification == "syntax_error":
            self._recovery_counts["syntax_repair_attempts"] += 1
        elif classification == "verification_failure":
            self._recovery_counts["verification_repair_attempts"] += 1

        self._episodes.append(
            RecoveryEpisode(
                episode_id=ep_id,
                step_started=step,
                classification=classification,
                action_type=action_type,
                status="unresolved",
                target_tool=target_tool,
                target_path=target_path,
                note=redact_text(note)[:200],
            )
        )
        self.emit_event(
            ExecutionEventType.RECOVERY_STARTED,
            step=step,
            metadata={
                "episode_id": ep_id,
                "classification": classification,
                "action_type": action_type,
                "target_tool": target_tool,
                "target_path": target_path,
            },
        )
        return ep_id

    def resolve_episode(self, episode_id: str, *, step: int, note: str = "") -> None:
        for ep in self._episodes:
            if ep.episode_id == episode_id and ep.status != "resolved":
                ep.status = "resolved"
                ep.step_ended = step
                if note:
                    ep.note = redact_text(note)[:200]
                self.emit_event(
                    ExecutionEventType.RECOVERY_FINISHED,
                    step=step,
                    metadata={"episode_id": episode_id, "outcome": "resolved", "note": ep.note},
                )
                return

    def resolve_matching_tool_episodes(
        self,
        *,
        step: int,
        tool_name: str,
        path: Optional[str] = None,
    ) -> None:
        """Mark only unresolved episodes tied to the exact recovered (tool_name, path) as resolved."""
        norm_path = str(path).replace("\\", "/").lstrip("./") if path else None
        for ep in self._episodes:
            if ep.status != "unresolved":
                continue
            same_tool = bool(ep.target_tool and ep.target_tool == tool_name)
            same_file_mutation_pair = bool(
                ep.target_tool in ("write_file", "edit_file")
                and tool_name in ("write_file", "edit_file")
            )
            if same_tool or same_file_mutation_pair:
                ep_path = (
                    str(ep.target_path).replace("\\", "/").lstrip("./")
                    if ep.target_path
                    else None
                )
                if same_file_mutation_pair and (ep_path is None or norm_path is None or ep_path != norm_path):
                    continue
                if ep_path is not None and norm_path is not None and ep_path != norm_path:
                    continue
                ep.status = "resolved"
                ep.step_ended = step
                self.emit_event(
                    ExecutionEventType.RECOVERY_FINISHED,
                    step=step,
                    metadata={
                        "episode_id": ep.episode_id,
                        "outcome": "resolved",
                        "target_tool": tool_name,
                        "target_path": norm_path,
                    },
                )

    def resolve_verification_episodes(self, *, step: int) -> None:
        for ep in self._episodes:
            if ep.status == "unresolved" and ep.classification in (
                "verification_failure",
                "unchanged_verification_failure",
                "repeated_finish_rejection",
            ):
                ep.status = "resolved"
                ep.step_ended = step
                self.emit_event(
                    ExecutionEventType.RECOVERY_FINISHED,
                    step=step,
                    metadata={"episode_id": ep.episode_id, "outcome": "resolved"},
                )

    def mark_budget_exhausted(self) -> None:
        self._recovery_counts["exhausted_recovery_budgets"] += 1

    def mark_open_episodes_status(self, status: str) -> None:
        """Finalize open episodes cleanly as 'unresolved' or 'unknown' without false success."""
        if status not in ("unresolved", "unknown"):
            return
        for ep in self._episodes:
            if ep.status == "unresolved" and status == "unknown":
                ep.status = "unknown"

    def record_stagnation_detection(
        self,
        *,
        step: int,
        stagnation_type: str,
        intervened: bool = False,
        stalled: bool = False,
    ) -> None:
        mapping = {
            "duplicate_action": "duplicate_action_detections",
            "repeated_failure": "repeated_failure_detections",
            "noop_edit": "noop_edits",
            "read_without_progress": "read_without_progress_detections",
            "circular_loop": "circular_loop_detections",
            "unchanged_verification_failure": "unchanged_verification_failures",
            "repeated_finish_rejection": "repeated_finish_rejections",
        }
        key = mapping.get(stagnation_type)
        if key:
            self._stagnation_counts[key] += 1
        if intervened:
            self._stagnation_counts["intervention_attempts"] += 1
        if stalled:
            self._stagnation_counts["stalled_terminations"] += 1

        self.emit_event(
            ExecutionEventType.STAGNATION_INTERVENTION if intervened else ExecutionEventType.STAGNATION_DETECTED,
            step=step,
            metadata={"stagnation_type": stagnation_type, "intervened": intervened, "stalled": stalled},
        )

    def record_progress_event(self) -> None:
        self._stagnation_counts["measurable_progress_events"] += 1

    def record_verification_static_duration(self, duration_seconds: float) -> None:
        if duration_seconds >= 0.0:
            self._verification_static_seconds = round(
                self._verification_static_seconds + float(duration_seconds), 6
            )

    def record_checkpoint_save(self, *, success: bool, duration_seconds: float, step: int, error: str = "") -> None:
        self._checkpoint_counts["save_attempts"] += 1
        if duration_seconds >= 0.0:
            self._checkpoint_persistence_seconds = round(
                self._checkpoint_persistence_seconds + float(duration_seconds), 6
            )
        if success:
            self._checkpoint_counts["successful_saves"] += 1
            self.emit_event(
                ExecutionEventType.CHECKPOINT_SAVED,
                step=step,
                duration_seconds=duration_seconds,
            )
        else:
            self._checkpoint_counts["failed_saves"] += 1
            self.add_warning(f"Checkpoint save failed: {error}")
            self.emit_event(
                ExecutionEventType.CHECKPOINT_SAVE_FAILED,
                step=step,
                duration_seconds=duration_seconds,
                metadata={"error": redact_text(error)[:240]},
            )

    def record_checkpoint_resume_attempt(
        self,
        *,
        accepted: bool,
        budget_extended: bool = False,
        step: int = 0,
    ) -> None:
        self._checkpoint_counts["resume_attempts"] += 1
        if accepted:
            self._checkpoint_counts["successful_restorations"] += 1
            self._checkpoint_counts["resumed_sessions"] += 1
            self._checkpoint_restored = True
            if budget_extended:
                self._checkpoint_counts["explicit_budget_extensions"] += 1
            self.emit_event(
                ExecutionEventType.CHECKPOINT_RESTORED,
                step=step,
                metadata={"budget_extended": budget_extended},
            )
        else:
            self._checkpoint_counts["rejected_restorations"] += 1

    def record_interrupted_session(self) -> None:
        self._checkpoint_counts["interrupted_sessions"] += 1

    def record_trace_write_failure(self, err: str) -> None:
        self._trace_write_failures += 1
        self.add_warning(f"Trace write failed: {err}")

    def record_metrics_export_failure(self, err: str) -> None:
        self._metrics_export_failures += 1
        self.add_warning(f"Metrics export failed: {err}")

    def set_filesystem_baselines(
        self,
        *,
        initial_fingerprints: Optional[Dict[str, str]] = None,
        final_fingerprints: Optional[Dict[str, str]] = None,
    ) -> None:
        if initial_fingerprints is not None and self._initial_fingerprints is None:
            self._initial_fingerprints = dict(initial_fingerprints)
        if final_fingerprints is not None:
            self._final_fingerprints = dict(final_fingerprints)

    def _compute_tool_metrics(self) -> ToolExecutionMetrics:
        per_tool: Dict[str, PerToolMetrics] = {
            name: PerToolMetrics(tool_name=name) for name in CANONICAL_TOOL_NAMES
        }
        req_total = 0
        arg_rej_total = 0
        app_req_total = 0
        app_ok_total = 0
        user_den_total = 0
        pol_den_total = 0
        pol_eval_total = 0
        exec_started_total = 0
        executed_total = 0
        completed_exec_total = 0
        succ_total = 0
        fail_total = 0
        timeout_total = 0
        launch_total = 0
        uncertain_total = 0
        trunc_total = 0
        dur_sum = 0.0
        dur_max: Optional[float] = None
        dur_count = 0
        global_err_dist: Dict[str, int] = {}

        for cid in self._tool_order:
            st = self._tool_states[cid]
            tname = st["tool_name"]
            pt = per_tool.setdefault(tname, PerToolMetrics(tool_name=tname))

            if st["requested"]:
                pt.requested_calls += 1
                req_total += 1
            if st["arg_rejected"]:
                pt.argument_validation_rejections += 1
                arg_rej_total += 1
            if st["policy_evaluated"]:
                pol_eval_total += 1
            if st["approval_required"]:
                pt.approval_required_calls += 1
                app_req_total += 1
            if st["approved"] is True and st["approval_required"]:
                pt.approved_calls += 1
                app_ok_total += 1
            if st["user_denied"]:
                pt.user_denied_calls += 1
                pt.denial_count += 1
                user_den_total += 1
            if st["policy_denied"]:
                pt.policy_denied_calls += 1
                pt.denial_count += 1
                pol_den_total += 1
            if st["execution_started"]:
                exec_started_total += 1
                if st["executed"]:
                    pt.executed_calls += 1
                    executed_total += 1
                    if st["is_error"] is False:
                        completed_exec_total += 1
                        pt.successful_executions += 1
                        succ_total += 1
                    elif st["is_error"] is True:
                        completed_exec_total += 1
                        pt.failed_executions += 1
                        fail_total += 1
                    else:
                        pt.cancelled_or_uncertain_executions += 1
                        uncertain_total += 1
                else:
                    pt.cancelled_or_uncertain_executions += 1
                    uncertain_total += 1
            elif st["arg_rejected"]:
                # Track error category for validation rejections without counting as executed
                pass

            cat = st["error_category"]
            if cat and cat != "none":
                pt.error_category_distribution[cat] = pt.error_category_distribution.get(cat, 0) + 1
                global_err_dist[cat] = global_err_dist.get(cat, 0) + 1
                if cat == "timeout":
                    pt.timed_out_executions += 1
                    timeout_total += 1
                elif cat == "launch_failure":
                    pt.launch_failures += 1
                    launch_total += 1

            if st["truncated"]:
                pt.truncated_output_count += 1
                trunc_total += 1

            dur = st["duration_seconds"]
            if dur is not None and dur >= 0.0 and st["executed"]:
                pt.duration_sample_count += 1
                pt.total_duration_seconds = round(pt.total_duration_seconds + dur, 6)
                if pt.max_duration_seconds is None or dur > pt.max_duration_seconds:
                    pt.max_duration_seconds = dur
                pt.mean_duration_seconds = round(pt.total_duration_seconds / pt.duration_sample_count, 6)
                dur_sum = round(dur_sum + dur, 6)
                dur_count += 1
                if dur_max is None or dur > dur_max:
                    dur_max = dur

        mean_dur = round(dur_sum / dur_count, 6) if dur_count > 0 else None
        return ToolExecutionMetrics(
            requested_calls=req_total,
            argument_validation_rejections=arg_rej_total,
            approval_required_calls=app_req_total,
            approved_calls=app_ok_total,
            user_denied_calls=user_den_total,
            policy_denied_calls=pol_den_total,
            policy_evaluated_calls=pol_eval_total,
            executed_calls=executed_total,
            completed_executed_calls=completed_exec_total,
            successful_executions=succ_total,
            failed_executions=fail_total,
            timed_out_executions=timeout_total,
            launch_failures=launch_total,
            cancelled_or_uncertain_executions=uncertain_total,
            truncated_output_count=trunc_total,
            total_duration_seconds=dur_sum,
            mean_duration_seconds=mean_dur,
            max_duration_seconds=dur_max,
            error_category_distribution=global_err_dist,
            execution_success_rate=safe_rate(succ_total, completed_exec_total),
            request_fulfillment_rate=safe_rate(succ_total, req_total),
            policy_denial_rate=safe_rate(pol_den_total, pol_eval_total),
            by_tool=per_tool,
        )

    def _compute_filesystem_metrics(self) -> FilesystemMetrics:
        created = 0
        modified = 0
        deleted = 0
        net_changed: List[str] = []

        if self._initial_fingerprints is not None and self._final_fingerprints is not None:
            init_keys = set(self._initial_fingerprints.keys())
            final_keys = set(self._final_fingerprints.keys())
            for k in sorted(final_keys - init_keys):
                created += 1
                net_changed.append(k)
            for k in sorted(init_keys & final_keys):
                if self._initial_fingerprints[k] != self._final_fingerprints[k]:
                    modified += 1
                    net_changed.append(k)
            for k in sorted(init_keys - final_keys):
                deleted += 1
                net_changed.append(k)

        return FilesystemMetrics(
            files_created=created,
            files_modified=modified,
            files_deleted=deleted,
            directories_created=self._fs_counts["directories_created"],
            noop_writes=self._fs_counts["noop_writes"],
            rejected_writes=self._fs_counts["rejected_writes"],
            syntax_rejected_mutations=self._fs_counts["syntax_rejected_mutations"],
            mutation_operations_count=self._fs_counts["mutation_operations_count"],
            unique_affected_paths=sorted(set(self._unique_affected_paths)),
            unique_affected_path_count=len(set(self._unique_affected_paths)),
            net_changed_paths=net_changed,
        )

    def build_run_metrics(
        self,
        *,
        terminal_status: str,
        completion_outcome: Optional[str] = None,
        steps_executed: int,
        authorized_step_budget: int,
        total_recovery_attempts: int,
        max_model_invocations: Optional[int] = None,
        max_total_recovery_attempts: Optional[int] = None,
        detected_technology: Optional[str] = None,
        verification_mode: Optional[str] = None,
        verification_scope: Optional[str] = None,
        overall_verification_status: Optional[str] = None,
        independently_verified: bool = False,
        verification_plan_checks: Optional[Sequence[Any]] = None,
        verification_records: Optional[Sequence[Any]] = None,
        is_terminal: bool = True,
    ) -> RunMetrics:
        """Assemble, validate, and redact the authoritative RunMetrics object."""
        if is_terminal and self.finished_at is None:
            self.finished_at = _utc_now_iso()

        # Group model invocations by role preserving exact active configured models
        role_buckets: Dict[str, List[ModelInvocationRecord]] = {}
        for inv in self._invocations:
            role_buckets.setdefault(inv.role, []).append(inv)

        active_roles = (
            ["planner", "coder"] if self.execution_mode == "dual_model" else ["single"]
        )
        for rname in active_roles:
            role_buckets.setdefault(rname, [])

        model_metrics = {
            rname: aggregate_model_role_metrics(
                rname,
                self.configured_models.get(rname) or "unknown",
                recs,
            )
            for rname, recs in role_buckets.items()
        }
        token_metrics = aggregate_token_metrics(
            self._invocations, configured_limits=self.configured_limits
        )
        tool_metrics = self._compute_tool_metrics()
        fs_metrics = self._compute_filesystem_metrics()

        # Recovery metrics
        resolved_cnt = sum(1 for ep in self._episodes if ep.status == "resolved")
        unresolved_cnt = sum(1 for ep in self._episodes if ep.status == "unresolved")
        unknown_cnt = sum(1 for ep in self._episodes if ep.status == "unknown")
        recovery_metrics = RecoveryMetrics(
            total_recovery_attempts=max(0, int(total_recovery_attempts)),
            classification_distribution=dict(self._recovery_class_dist),
            inline_response_regenerations=self._recovery_counts["inline_response_regenerations"],
            corrective_react_turns=self._recovery_counts["corrective_react_turns"],
            provider_retries=self._recovery_counts["provider_retries"],
            tool_argument_repair_attempts=self._recovery_counts["tool_argument_repair_attempts"],
            syntax_repair_attempts=self._recovery_counts["syntax_repair_attempts"],
            verification_repair_attempts=self._recovery_counts["verification_repair_attempts"],
            stagnation_interventions=self._recovery_counts["stagnation_interventions"],
            planner_replanning_attempts=self._recovery_counts["planner_replanning_attempts"],
            exhausted_recovery_budgets=self._recovery_counts["exhausted_recovery_budgets"],
            episodes_started=len(self._episodes),
            episodes_resolved=resolved_cnt,
            episodes_unresolved=unresolved_cnt,
            episodes_unknown=unknown_cnt,
            episodes=list(self._episodes),
        )

        # Verification metrics
        planned = list(verification_plan_checks or [])
        ev_recs = list(verification_records or [])
        latest_by_id: Dict[str, Any] = {}
        hist_passed = 0
        cmd_ver_seconds = 0.0
        for rec in ev_recs:
            cid = getattr(rec, "check_id", None) or (rec.get("check_id") if isinstance(rec, dict) else None)
            st_val = getattr(rec, "status", None) or (rec.get("status") if isinstance(rec, dict) else None)
            st_str = st_val.value if hasattr(st_val, "value") else str(st_val or "")
            if st_str == "passed":
                hist_passed += 1
            origin_val = getattr(rec, "origin", None) or (rec.get("origin") if isinstance(rec, dict) else None)
            dur_v = getattr(rec, "duration_seconds", 0.0) if not isinstance(rec, dict) else rec.get("duration_seconds", 0.0)
            if origin_val == "tool_engine" and dur_v:
                cmd_ver_seconds += float(dur_v)
            if cid:
                latest_by_id[str(cid)] = rec

        fresh_passed = 0
        failed_cnt = 0
        unavailable_cnt = 0
        skipped_cnt = 0
        stale_cnt = 0
        not_run_cnt = 0
        executed_cnt = 0
        req_cnt = 0

        if planned:
            for chk in planned:
                chk_id = getattr(chk, "check_id", None) or (chk.get("check_id") if isinstance(chk, dict) else "")
                is_req = getattr(chk, "required", False) if not isinstance(chk, dict) else bool(chk.get("required", False))
                if is_req:
                    req_cnt += 1
                rec = latest_by_id.get(chk_id)
                if rec is None:
                    if chk_id == "py_execution":
                        for cand in reversed(ev_recs):
                            c_orig = getattr(cand, "origin", None) if not isinstance(cand, dict) else cand.get("origin")
                            if c_orig == "tool_engine":
                                rec = cand
                                break
                if rec is None:
                    not_run_cnt += 1
                    continue
                executed_cnt += 1
                st_val = getattr(rec, "status", None) if not isinstance(rec, dict) else rec.get("status")
                fr_val = getattr(rec, "freshness", None) if not isinstance(rec, dict) else rec.get("freshness")
                st_str = st_val.value if hasattr(st_val, "value") else str(st_val or "")
                fr_str = fr_val.value if hasattr(fr_val, "value") else str(fr_val or "")
                if st_str == "passed" and fr_str == "fresh":
                    fresh_passed += 1
                elif st_str == "stale" or fr_str == "stale":
                    stale_cnt += 1
                elif st_str == "failed":
                    failed_cnt += 1
                elif st_str == "unavailable":
                    unavailable_cnt += 1
                elif st_str == "skipped":
                    skipped_cnt += 1
        elif ev_recs:
            for rec in ev_recs:
                executed_cnt += 1
                st_val = getattr(rec, "status", None) if not isinstance(rec, dict) else rec.get("status")
                fr_val = getattr(rec, "freshness", None) if not isinstance(rec, dict) else rec.get("freshness")
                st_str = st_val.value if hasattr(st_val, "value") else str(st_val or "")
                fr_str = fr_val.value if hasattr(fr_val, "value") else str(fr_val or "")
                if st_str == "passed" and fr_str == "fresh":
                    fresh_passed += 1
                elif st_str == "stale" or fr_str == "stale":
                    stale_cnt += 1
                elif st_str == "failed":
                    failed_cnt += 1
                elif st_str == "unavailable":
                    unavailable_cnt += 1
                elif st_str == "skipped":
                    skipped_cnt += 1

        ver_cmd_tool_secs = sum(
            float(st.get("duration_seconds") or 0.0)
            for st in self._tool_states.values()
            if st.get("is_verification_cmd") and st.get("executed")
        )
        ver_dur = round(
            self._verification_static_seconds + max(cmd_ver_seconds, ver_cmd_tool_secs),
            6,
        )
        ver_metrics = VerificationMetrics(
            detected_technology=detected_technology,
            verification_mode=verification_mode,
            planned_checks=len(planned),
            required_checks=req_cnt,
            executed_checks=executed_cnt,
            passed_checks=fresh_passed,
            failed_checks=failed_cnt,
            unavailable_checks=unavailable_cnt,
            skipped_checks=skipped_cnt,
            stale_checks=stale_cnt,
            not_run_checks=not_run_cnt,
            fresh_passed_checks=fresh_passed,
            historical_passed_checks=hist_passed,
            reverification_attempts=self._reverification_attempts,
            verification_duration_seconds=ver_dur,
            verification_pass_rate=safe_rate(fresh_passed, fresh_passed + failed_cnt),
            overall_verification_status=overall_verification_status,
            independently_verified=independently_verified,
            verification_scope=verification_scope,
        )

        # Timing accounting (distinct, non-fabricated)
        active_secs = self.active_execution_seconds()
        planner_secs = round(
            sum(r.request_latency_seconds or 0.0 for r in self._invocations if r.role == "planner"),
            6,
        )
        coder_secs = round(
            sum(r.request_latency_seconds or 0.0 for r in self._invocations if r.role == "coder"),
            6,
        )
        single_secs = round(
            sum(r.request_latency_seconds or 0.0 for r in self._invocations if r.role == "single"),
            6,
        )
        model_secs = planner_secs + coder_secs + single_secs
        overhead_candidate = active_secs - (
            model_secs
            + tool_metrics.total_duration_seconds
            + self._verification_static_seconds
            + self._checkpoint_persistence_seconds
            + (self._approval_waiting_seconds or 0.0)
        )
        controller_overhead = round(max(0.0, overhead_candidate), 6)

        timing_metrics = TimingMetrics(
            logical_run_wall_seconds=(
                _parse_iso_seconds_diff(self.started_at, self.finished_at)
                if self.finished_at
                else active_secs
            ),
            active_execution_seconds=active_secs,
            planner_invocation_seconds=planner_secs,
            coder_invocation_seconds=coder_secs,
            single_invocation_seconds=single_secs,
            tool_execution_seconds=tool_metrics.total_duration_seconds,
            verification_seconds=ver_dur,
            checkpoint_persistence_seconds=self._checkpoint_persistence_seconds,
            approval_waiting_seconds=self._approval_waiting_seconds,
            controller_overhead_seconds=controller_overhead,
        )

        # Completeness summary
        lat_with_val = sum(1 for r in self._invocations if r.request_latency_seconds is not None)
        if not self._invocations:
            timing_status = "unavailable"
        elif lat_with_val == len(self._invocations):
            timing_status = "complete"
        elif lat_with_val > 0:
            timing_status = "partial"
        else:
            timing_status = "unavailable"

        warnings = list(self._warnings)
        if token_metrics.completeness_label == "partial":
            warnings.append("Token metadata reported only on a subset of model invocations (partial total).")
        elif token_metrics.completeness_label == "unavailable" and self._invocations:
            warnings.append("Provider did not report token counts; token fields remain N/A.")
        if timing_status == "partial":
            warnings.append("Timing metadata reported on a subset of invocations.")

        raw_metrics = RunMetrics(
            run_id=self.run_id,
            execution_session_ids=list(self.session_ids),
            execution_mode=self.execution_mode,
            configured_models=dict(self.configured_models),
            task_summary=self.task_summary,
            workspace_root=self.workspace_root,
            started_at=self.started_at,
            finished_at=self.finished_at,
            terminal_status=terminal_status,
            completion_outcome=completion_outcome,
            model_metrics=model_metrics,
            token_metrics=token_metrics,
            tool_metrics=tool_metrics,
            recovery_metrics=recovery_metrics,
            stagnation_metrics=StagnationMetrics(**self._stagnation_counts),
            verification_metrics=ver_metrics,
            checkpoint_metrics=CheckpointMetrics(**self._checkpoint_counts),
            filesystem_metrics=fs_metrics,
            timing_metrics=timing_metrics,
            budget_metrics=BudgetMetrics(
                steps_consumed=max(0, int(steps_executed)),
                authorized_step_budget=max(0, int(authorized_step_budget)),
                step_budget_utilization=safe_rate(steps_executed, authorized_step_budget),
                model_invocations_consumed=len(self._invocations),
                max_model_invocations=max_model_invocations,
                recovery_attempts_consumed=max(0, int(total_recovery_attempts)),
                max_total_recovery_attempts=max_total_recovery_attempts,
            ),
            telemetry_completeness=TelemetryCompleteness(
                token_metadata=token_metrics.completeness_label,
                timing_metadata=timing_status,
                checkpoint_restored=self._checkpoint_restored,
                trace_write_failures=self._trace_write_failures,
                metrics_export_failures=self._metrics_export_failures,
                secret_redactions_applied=self._redaction_count,
                warnings=warnings,
            ),
            telemetry_warnings=warnings,
        )
        red_dict, red_hits, _ = redact_payload_with_stats(raw_metrics.model_dump(mode="json"))
        if red_hits > 0:
            red_dict["telemetry_completeness"]["secret_redactions_applied"] = (
                self._redaction_count + red_hits
            )
        return RunMetrics.model_validate(red_dict)

    def to_state(self) -> Dict[str, Any]:
        """Serialize collector state cleanly for atomic TaskCheckpoint persistence."""
        return {
            "run_id": self.run_id,
            "execution_mode": self.execution_mode,
            "configured_models": dict(self.configured_models),
            "configured_limits": dict(self.configured_limits),
            "task_summary": self.task_summary,
            "workspace_root": self.workspace_root,
            "session_ids": list(self.session_ids),
            "started_at": self.started_at,
            "prior_active_seconds": self.active_execution_seconds(),
            "next_seq": self._next_seq,
            "events": [e.model_dump(mode="json") for e in self.events[-_MAX_RETAINED_EVENTS:]],
            "invocations": [r.model_dump(mode="json") for r in self._invocations],
            "tool_order": list(self._tool_order),
            "tool_states": {k: dict(self._tool_states[k]) for k in self._tool_order},
            "episodes": [ep.model_dump(mode="json") for ep in self._episodes],
            "recovery_counts": dict(self._recovery_counts),
            "recovery_class_dist": dict(self._recovery_class_dist),
            "stagnation_counts": dict(self._stagnation_counts),
            "verification_static_seconds": self._verification_static_seconds,
            "reverification_attempts": self._reverification_attempts,
            "has_prior_verification_run": self._has_prior_verification_run,
            "checkpoint_counts": dict(self._checkpoint_counts),
            "checkpoint_persistence_seconds": self._checkpoint_persistence_seconds,
            "approval_waiting_seconds": self._approval_waiting_seconds,
            "initial_fingerprints": self._initial_fingerprints,
            "created_dirs": sorted(self._created_dirs),
            "fs_counts": dict(self._fs_counts),
            "unique_affected_paths": list(self._unique_affected_paths),
            "trace_write_failures": self._trace_write_failures,
            "metrics_export_failures": self._metrics_export_failures,
            "redaction_count": self._redaction_count,
            "warnings": list(self._warnings),
        }

    @classmethod
    def from_state(
        cls,
        state: Dict[str, Any],
        *,
        budget_extended: bool = False,
        monotonic_clock: Any = None,
        session_id: Optional[str] = None,
    ) -> "TelemetryCollector":
        """Restore historical telemetry cleanly on resume with a brand-new session_id."""
        new_session_id = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        inst = cls(
            run_id=str(state["run_id"]),
            execution_mode=str(state.get("execution_mode", "single_model")),
            configured_models=dict(state.get("configured_models") or {}),
            configured_limits=dict(state.get("configured_limits") or {}),
            task_summary=state.get("task_summary"),
            workspace_root=state.get("workspace_root"),
            initial_file_fingerprints=state.get("initial_fingerprints"),
            session_id=new_session_id,
            started_at=state.get("started_at"),
            monotonic_clock=monotonic_clock,
        )
        prior_sessions = [str(s) for s in state.get("session_ids", []) if s]
        inst.session_ids = prior_sessions + ([new_session_id] if new_session_id not in prior_sessions else [])
        inst._prior_active_seconds = float(state.get("prior_active_seconds", 0.0) or 0.0)
        inst._next_seq = max(1, int(state.get("next_seq", 1) or 1))

        for raw_evt in state.get("events", []):
            evt = ExecutionEvent.model_validate(raw_evt)
            inst.events.append(evt)
            if evt.sequence >= inst._next_seq:
                inst._next_seq = evt.sequence + 1

        for raw_inv in state.get("invocations", []):
            rec = ModelInvocationRecord.model_validate(raw_inv)
            if rec.invocation_id not in inst._seen_invocation_ids:
                inst._seen_invocation_ids.add(rec.invocation_id)
                inst._invocations.append(rec)

        for cid in state.get("tool_order", []):
            raw_st = (state.get("tool_states") or {}).get(cid)
            if isinstance(raw_st, dict):
                inst._tool_order.append(cid)
                inst._tool_states[cid] = dict(raw_st)

        inst._episodes = [RecoveryEpisode.model_validate(ep) for ep in state.get("episodes", [])]
        inst._recovery_counts.update(state.get("recovery_counts") or {})
        inst._recovery_class_dist.update(state.get("recovery_class_dist") or {})
        inst._stagnation_counts.update(state.get("stagnation_counts") or {})
        inst._verification_static_seconds = float(state.get("verification_static_seconds", 0.0) or 0.0)
        inst._reverification_attempts = int(state.get("reverification_attempts", 0) or 0)
        inst._has_prior_verification_run = bool(state.get("has_prior_verification_run", False))
        inst._checkpoint_counts.update(state.get("checkpoint_counts") or {})
        inst._checkpoint_persistence_seconds = float(state.get("checkpoint_persistence_seconds", 0.0) or 0.0)
        inst._approval_waiting_seconds = state.get("approval_waiting_seconds")
        inst._created_dirs = set(state.get("created_dirs") or [])
        inst._fs_counts.update(state.get("fs_counts") or {})
        inst._unique_affected_paths = list(state.get("unique_affected_paths") or [])
        inst._trace_write_failures = int(state.get("trace_write_failures", 0) or 0)
        inst._metrics_export_failures = int(state.get("metrics_export_failures", 0) or 0)
        inst._redaction_count = int(state.get("redaction_count", 0) or 0)
        inst._warnings = list(state.get("warnings") or [])

        inst.record_checkpoint_resume_attempt(
            accepted=True,
            budget_extended=budget_extended,
            step=0,
        )
        return inst

    @classmethod
    def from_phase5_checkpoint(
        cls,
        ckpt: Any,
        *,
        configured_limits: Optional[Dict[str, Optional[int]]] = None,
        budget_extended: bool = False,
        monotonic_clock: Any = None,
    ) -> "TelemetryCollector":
        """Backward-compatible migration for Phase 5 checkpoints lacking native metrics_state."""
        configured_models = {
            "planner": getattr(ckpt, "planner_model", None),
            "coder": getattr(ckpt, "coder_model", None) or getattr(ckpt, "model_name", None),
            "single": getattr(ckpt, "model_name", None),
        }
        inst = cls(
            run_id=ckpt.run_id,
            execution_mode=ckpt.architecture,
            configured_models=configured_models,
            configured_limits=configured_limits,
            task_summary=ckpt.original_task,
            workspace_root=ckpt.workspace_root,
            started_at=ckpt.created_at,
            monotonic_clock=monotonic_clock,
        )
        inst.session_ids = ["sess_phase5_migrated", inst.session_id]
        for idx, inv in enumerate(ckpt.model_invocations or [], start=1):
            role = str(inv.get("role") or ("coder" if ckpt.architecture == "dual_model" else "single"))
            inst.record_model_invocation(
                invocation_id=f"migrated_inv_{idx}",
                role=role,
                configured_model=str(inv.get("model") or ckpt.model_name),
                reported_model=inv.get("model"),
                step=int(inv.get("step", 0) or 0),
                succeeded=inv.get("error") is None,
                prompt_tokens_reported=inv.get("prompt_tokens"),
                completion_tokens_reported=inv.get("completion_tokens"),
                request_latency_seconds=inv.get("latency_seconds"),
                finish_reason=inv.get("finish_reason"),
                error_message=inv.get("error"),
            )
        for idx, t in enumerate(ckpt.tool_executions or [], start=1):
            cid = str(t.get("tool_call_id") or f"migrated_tc_{idx}")
            tname = str(t.get("tool_name") or "unknown")
            tstep = max(1, int(t.get("step", 1) or 1))
            inst.record_tool_requested(cid, tname, tstep)
            if t.get("approval_decision") is not None or t.get("approved") is not None:
                inst.record_tool_approval(
                    cid,
                    tname,
                    tstep,
                    policy_decision=t.get("approval_decision"),
                    approved=t.get("approved"),
                )
            if t.get("execution_started"):
                inst.record_tool_started(cid, tname, tstep)
            inst.record_tool_outcome(
                cid,
                tname,
                tstep,
                executed=bool(t.get("executed", False)),
                is_error=t.get("is_error"),
                error_category=t.get("error_category"),
                duration_seconds=t.get("duration_seconds"),
                truncated=bool(t.get("truncated", False)),
                syntax_status=t.get("syntax_status"),
                output=str(t.get("output") or ""),
            )
        inst.add_warning(
            "Restored Phase 5 checkpoint without native Phase 6 metrics_state; "
            "historical timing and provider metadata may be partial."
        )
        inst.record_checkpoint_resume_attempt(
            accepted=True,
            budget_extended=budget_extended,
            step=int(getattr(ckpt, "current_step", 0) or 0),
        )
        return inst
