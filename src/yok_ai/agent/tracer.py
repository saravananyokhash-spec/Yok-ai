"""Structured, bounded, secret-redacted per-run JSON & JSONL tracer for YOK AI."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import uuid

from yok_ai.metrics.events import ExecutionEvent
from yok_ai.metrics.redaction import (
    bound_and_redact_text,
    redact_payload_with_stats,
    redact_text_with_stats,
)
from yok_ai.metrics.types import TRACE_SCHEMA_VERSION, TraceVerbosity
from yok_ai.tools.security import is_reparse_point

_SAFE_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")


def _normalize_verbosity(val: Union[TraceVerbosity, str]) -> TraceVerbosity:
    if isinstance(val, TraceVerbosity):
        return val
    cleaned = str(val or "metadata").strip().lower().replace("-", "_")
    return TraceVerbosity(cleaned)


def _sanitize_run_filename(run_id: str) -> str:
    cleaned = "".join(ch if ch in _SAFE_ID_CHARS else "_" for ch in (run_id or "").strip())
    return cleaned or f"run_{uuid.uuid4().hex[:8]}"


def _bound_nested_strings(
    node: Any,
    *,
    max_text_chars: int,
    truncated_counter: List[int],
    depth: int = 0,
) -> Any:
    if depth > 24:
        return "[MAX_DEPTH]"
    if isinstance(node, str):
        if max_text_chars > 0 and len(node) > max_text_chars:
            truncated_counter[0] += 1
            marker = f"... [truncated {len(node) - max_text_chars} chars]"
            keep = max(0, max_text_chars - len(marker))
            return node[:keep] + marker
        return node
    if isinstance(node, dict):
        return {
            str(k): _bound_nested_strings(
                v,
                max_text_chars=max_text_chars,
                truncated_counter=truncated_counter,
                depth=depth + 1,
            )
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [
            _bound_nested_strings(
                item,
                max_text_chars=max_text_chars,
                truncated_counter=truncated_counter,
                depth=depth + 1,
            )
            for item in node
        ]
    return node


class RunTracer:
    """Manages recording and persisting bounded, redacted structured traces for a single run."""

    def __init__(
        self,
        trace_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        *,
        verbosity: Union[TraceVerbosity, str] = TraceVerbosity.METADATA,
        max_bytes: int = 2 * 1024 * 1024,
        max_text_chars: int = 2000,
        max_output_chars: int = 4000,
        redact_secrets: bool = True,
        session_id: Optional[str] = None,
        write_jsonl: bool = True,
        on_write_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.trace_dir = Path(trace_dir) if trace_dir is not None else Path("traces")
        self.run_id = run_id or (
            f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        self.verbosity = _normalize_verbosity(verbosity)
        self.max_bytes = max(2048, int(max_bytes))
        self.max_text_chars = max(64, int(max_text_chars))
        self.max_output_chars = max(128, int(max_output_chars))
        self.redact_secrets = bool(redact_secrets)
        self.session_id = session_id
        self.write_jsonl = bool(write_jsonl)
        self.on_write_error = on_write_error

        self.trace_path: Optional[Path] = None
        self.events_path: Optional[Path] = None
        self.write_failures: int = 0
        self.last_write_error: Optional[str] = None
        self._redaction_count: int = 0
        self._truncated_fields_count: int = 0
        self._trace_size_capped: bool = False

        self._trace_data: Dict[str, Any] = {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "verbosity": self.verbosity.value,
            "task": "",
            "architecture": "single_model",
            "planner_model": None,
            "coder_model": None,
            "start_time": "",
            "end_time": None,
            "status": None,
            "final_response": None,
            "error_message": None,
            "planning": None,
            "steps": [],
            "events": [],
            "recovery_events": [],
            "recovery_attempts": 0,
            "stagnation_summary": None,
            "completion_outcome": None,
            "verification": None,
            "checkpoint": None,
            "metrics": None,
            "redaction_metadata": {"enabled": self.redact_secrets, "redactions_applied": 0},
            "truncation_metadata": {"truncated_fields": 0, "size_capped": False},
        }

    def _clean_text(self, text: Optional[str], *, limit: Optional[int] = None) -> Optional[str]:
        if text is None:
            return None
        bounded, was_trunc, hits = bound_and_redact_text(
            text,
            max_chars=limit or self.max_text_chars,
            redact=self.redact_secrets,
        )
        self._redaction_count += hits
        if was_trunc:
            self._truncated_fields_count += 1
        return bounded

    def _clean_obj(self, obj: Any, *, bound_strings: bool = True) -> Any:
        if obj is None:
            return None
        if self.redact_secrets:
            cleaned, hits, _ = redact_payload_with_stats(obj)
            self._redaction_count += hits
        else:
            cleaned = obj
        if bound_strings:
            cnt = [0]
            cleaned = _bound_nested_strings(
                cleaned,
                max_text_chars=self.max_text_chars,
                truncated_counter=cnt,
            )
            self._truncated_fields_count += cnt[0]
        return cleaned

    def _report_write_error(self, err: Exception) -> None:
        self.write_failures += 1
        safe_msg, _, _ = redact_text_with_stats(str(err)) if self.redact_secrets else (str(err), 0, [])
        self.last_write_error = safe_msg
        if callable(self.on_write_error):
            try:
                self.on_write_error(safe_msg)
            except Exception:
                pass

    def _validate_trace_dir_safe(self) -> None:
        if is_reparse_point(self.trace_dir):
            raise OSError(f"Trace directory '{self.trace_dir}' is an unsafe symlink or junction.")
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        if is_reparse_point(self.trace_dir):
            raise OSError(f"Trace directory '{self.trace_dir}' became an unsafe reparse point.")

    def start_run(
        self,
        task: str,
        *,
        architecture: str = "single_model",
        planner_model: Optional[str] = None,
        coder_model: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Record the start of an agent run and initialize safe local trace files unless OFF."""
        if session_id is not None:
            self.session_id = session_id
            self._trace_data["session_id"] = session_id
        self._trace_data["task"] = self._clean_text(task, limit=self.max_text_chars) or ""
        self._trace_data["architecture"] = architecture
        self._trace_data["planner_model"] = planner_model
        self._trace_data["coder_model"] = coder_model
        self._trace_data["start_time"] = datetime.now(timezone.utc).isoformat()

        if self.verbosity == TraceVerbosity.OFF:
            self.trace_path = None
            self.events_path = None
            return

        safe_stem = _sanitize_run_filename(self.run_id)
        try:
            self._validate_trace_dir_safe()
            self.trace_path = self.trace_dir / f"{safe_stem}.json"
            if is_reparse_point(self.trace_path):
                self.trace_path = None
                raise OSError("Refusing to write trace to unsafe symlink or junction target.")
            if self.write_jsonl:
                ev_target = self.trace_dir / f"{safe_stem}.events.jsonl"
                if is_reparse_point(ev_target):
                    raise OSError("Refusing to write JSONL event log to symlink or junction target.")
                self.events_path = ev_target
            self._save()
        except Exception as err:
            self._report_write_error(err)

    def record_event(self, event: Union[ExecutionEvent, Dict[str, Any]]) -> None:
        """Append a structured versioned execution event to trace memory and JSONL stream."""
        if self.verbosity == TraceVerbosity.OFF:
            return
        raw_evt = event.model_dump(mode="json") if isinstance(event, ExecutionEvent) else dict(event)
        cleaned_evt = self._clean_obj(raw_evt, bound_strings=True)
        self._trace_data["events"].append(cleaned_evt)

        if self.events_path is not None:
            try:
                self._validate_trace_dir_safe()
                if is_reparse_point(self.events_path):
                    raise OSError(f"Unsafe JSONL path: '{self.events_path}'.")
                cur_size = self.events_path.stat().st_size if self.events_path.exists() else 0
                line = (json.dumps(cleaned_evt, ensure_ascii=True, default=str) + "\n").encode("utf-8")
                if cur_size + len(line) <= self.max_bytes:
                    with open(self.events_path, "ab") as fh:
                        fh.write(line)
                        fh.flush()
                else:
                    self._trace_size_capped = True
            except Exception as err:
                self._report_write_error(err)

    def record_planning(
        self,
        *,
        model: str,
        attempts: int,
        plan: Dict[str, Any],
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        total_latency_seconds: float,
        invocations: List[Dict[str, Any]],
    ) -> None:
        """Record structured planner phase output and telemetry."""
        if self.verbosity == TraceVerbosity.OFF:
            return
        self._trace_data["planning"] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "attempts": attempts,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_latency_seconds": total_latency_seconds,
            "invocations": self._clean_obj(invocations, bound_strings=True),
            "plan": self._clean_obj(plan, bound_strings=True),
        }
        self._save()

    def record_step(
        self,
        step: int,
        request_json: Dict[str, Any],
        response_json: Optional[Dict[str, Any]],
        prompt_eval_count: Optional[int],
        eval_count: Optional[int],
        parsed_tool_calls: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        done_reason: Optional[str] = None,
        *,
        role: Optional[str] = None,
        model: Optional[str] = None,
        latency_seconds: Optional[float] = None,
        invocation_id: Optional[str] = None,
        provider_timing: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a single ReAct reasoning step obeying configured trace verbosity and bounds."""
        if self.verbosity == TraceVerbosity.OFF:
            return

        req_messages = request_json.get("messages") if isinstance(request_json, dict) else None
        req_tools = request_json.get("tools") if isinstance(request_json, dict) else None
        req_summary = {
            "message_count": len(req_messages) if isinstance(req_messages, list) else 0,
            "tools_count": len(req_tools) if isinstance(req_tools, list) else 0,
            "model": request_json.get("model") if isinstance(request_json, dict) else model,
        }

        has_thinking = False
        content_len = 0
        resp_finish = done_reason
        if isinstance(response_json, dict):
            msg_block = response_json.get("message") if isinstance(response_json.get("message"), dict) else response_json
            if isinstance(msg_block, dict):
                has_thinking = bool(msg_block.get("thinking"))
                raw_c = msg_block.get("content")
                if isinstance(raw_c, str):
                    content_len = len(raw_c)
            resp_finish = resp_finish or response_json.get("done_reason") or response_json.get("finish_reason")

        resp_summary = {
            "finish_reason": resp_finish,
            "has_thinking": has_thinking,
            "content_chars": content_len,
            "tool_calls_count": len(parsed_tool_calls or []),
        }

        cleaned_calls = self._clean_obj(parsed_tool_calls or [], bound_strings=True)
        cleaned_results: List[Dict[str, Any]] = []
        for item in tool_results or []:
            if not isinstance(item, dict):
                continue
            copied = dict(item)
            if "output" in copied and isinstance(copied["output"], str):
                copied["output"] = self._clean_text(copied["output"], limit=self.max_output_chars)
            cleaned_results.append(self._clean_obj(copied, bound_strings=True))

        step_entry: Dict[str, Any] = {
            "step": step,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "role": role,
            "model": model,
            "invocation_id": invocation_id,
            "latency_seconds": latency_seconds,
            "provider_timing": provider_timing,
            "prompt_eval_count": prompt_eval_count,
            "eval_count": eval_count,
            "done_reason": done_reason,
            "request_summary": req_summary,
            "response_summary": resp_summary,
            "parsed_tool_calls": cleaned_calls,
            "tool_results": cleaned_results,
        }

        if self.verbosity == TraceVerbosity.DEBUG_REDACTED:
            step_entry["request_json"] = self._clean_obj(request_json, bound_strings=True)
            step_entry["response_json"] = self._clean_obj(response_json, bound_strings=True)

        self._trace_data["steps"].append(step_entry)
        self._save()

    def record_recovery(self, event: Dict[str, Any]) -> None:
        """Record a bounded, redacted recovery or stagnation intervention event."""
        if self.verbosity == TraceVerbosity.OFF:
            return
        sanitized = {
            k: v
            for k, v in event.items()
            if k in {
                "step",
                "classification",
                "disposition",
                "stagnation_type",
                "action_signature",
                "progress_made",
                "outcome",
                "reason",
                "budget_snapshot",
            }
        }
        self._trace_data["recovery_events"].append(self._clean_obj(sanitized, bound_strings=True))
        self._save()

    def end_run(
        self,
        status: str,
        final_response: Optional[str] = None,
        error_message: Optional[str] = None,
        *,
        recovery_attempts: Optional[int] = None,
        stagnation_summary: Optional[Dict[str, Any]] = None,
        completion_outcome: Optional[str] = None,
        verification: Optional[Dict[str, Any]] = None,
        checkpoint: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Finalize the run trace cleanly with redacted terminal outcome and telemetry."""
        self._trace_data["end_time"] = datetime.now(timezone.utc).isoformat()
        self._trace_data["status"] = status
        self._trace_data["final_response"] = self._clean_text(final_response, limit=self.max_output_chars)
        self._trace_data["error_message"] = self._clean_text(error_message, limit=self.max_text_chars)
        if recovery_attempts is not None:
            self._trace_data["recovery_attempts"] = recovery_attempts
        if stagnation_summary is not None:
            self._trace_data["stagnation_summary"] = self._clean_obj(stagnation_summary, bound_strings=True)
        if completion_outcome is not None:
            self._trace_data["completion_outcome"] = completion_outcome
        if verification is not None:
            self._trace_data["verification"] = self._clean_obj(verification, bound_strings=True)
        if checkpoint is not None:
            self._trace_data["checkpoint"] = self._clean_obj(checkpoint, bound_strings=True)
        if metrics is not None:
            self._trace_data["metrics"] = self._clean_obj(metrics, bound_strings=False)
        if events is not None and not self._trace_data["events"]:
            self._trace_data["events"] = self._clean_obj(events, bound_strings=True)

        if self.verbosity == TraceVerbosity.OFF:
            return
        self._save()

    def _save(self) -> None:
        """Persist bounded trace JSON atomically via sibling temp write + os.replace."""
        if self.verbosity == TraceVerbosity.OFF or self.trace_path is None:
            return

        self._trace_data["redaction_metadata"] = {
            "enabled": self.redact_secrets,
            "redactions_applied": self._redaction_count,
        }
        self._trace_data["truncation_metadata"] = {
            "truncated_fields": self._truncated_fields_count,
            "size_capped": self._trace_size_capped,
        }

        payload_obj = dict(self._trace_data)
        encoded = json.dumps(payload_obj, indent=2, default=str).encode("utf-8")

        if len(encoded) > self.max_bytes:
            self._trace_size_capped = True
            # First strip optional verbose debug request/response payloads while preserving metadata
            steps_copy = [dict(s) if isinstance(s, dict) else s for s in payload_obj.get("steps", [])]
            for s in steps_copy:
                if isinstance(s, dict):
                    s.pop("request_json", None)
                    s.pop("response_json", None)
            payload_obj["steps"] = steps_copy
            payload_obj["events"] = list(payload_obj.get("events", []))
            payload_obj["truncation_metadata"] = {
                "truncated_fields": self._truncated_fields_count,
                "size_capped": True,
            }
            encoded = json.dumps(payload_obj, indent=2, default=str).encode("utf-8")
            while len(encoded) > self.max_bytes and len(payload_obj["events"]) > 0:
                evts = payload_obj["events"]
                payload_obj["events"] = evts[len(evts) // 2 + 1 :]
                encoded = json.dumps(payload_obj, indent=2, default=str).encode("utf-8")
            trimmed_steps = 0
            while len(encoded) > self.max_bytes and len(payload_obj["steps"]) > 0:
                payload_obj["steps"] = payload_obj["steps"][1:]
                trimmed_steps += 1
                payload_obj["truncation_metadata"] = {
                    "truncated_fields": self._truncated_fields_count,
                    "steps_trimmed": trimmed_steps,
                    "size_capped": True,
                }
                encoded = json.dumps(payload_obj, indent=2, default=str).encode("utf-8")
            if len(encoded) > self.max_bytes:
                encoded = json.dumps(
                    payload_obj, separators=(",", ":"), default=str
                ).encode("utf-8")

        tmp_path: Optional[Path] = None
        try:
            self._validate_trace_dir_safe()
            if is_reparse_point(self.trace_path):
                raise OSError(f"Trace path '{self.trace_path}' is an unsafe symlink or junction.")
            tmp_path = self.trace_dir / f".{self.trace_path.name}.{uuid.uuid4().hex[:8]}.tmp"
            with open(tmp_path, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.trace_path)
            tmp_path = None
        except Exception as err:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            self._report_write_error(err)
