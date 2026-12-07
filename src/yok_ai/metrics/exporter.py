"""Safe path-validated JSON metrics persistence, loading, and listing helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Sequence
import uuid

from pydantic import ValidationError

from yok_ai.exceptions import TelemetryError
from yok_ai.metrics.redaction import redact_payload
from yok_ai.metrics.types import METRICS_SCHEMA_VERSION, RunMetrics
from yok_ai.tools.security import is_reparse_point

_SAFE_RUN_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.")


def _validate_safe_target_file(target_path: Path, *, overwrite: bool) -> Path:
    if not str(target_path).strip():
        raise TelemetryError("Export path cannot be empty.")

    raw_str = str(target_path)
    if "\x00" in raw_str:
        raise TelemetryError("Export path contains invalid null byte.")

    resolved = target_path.resolve()
    if resolved.exists():
        if is_reparse_point(resolved):
            raise TelemetryError(
                f"Refusing to write metrics to unsafe symlink or reparse point: '{resolved}'."
            )
        if resolved.is_dir():
            raise TelemetryError(
                f"Export path '{resolved}' is an existing directory, not a file."
            )
        if not overwrite:
            raise TelemetryError(
                f"Metrics export file already exists at '{resolved}'. "
                "Specify a new path or enable overwrite explicitly."
            )

    parent = resolved.parent
    if parent.exists() and is_reparse_point(parent):
        raise TelemetryError(
            f"Refusing to write metrics under unsafe symlink or reparse directory: '{parent}'."
        )
    return resolved


def validate_metrics_export_path(target_path: Path, *, overwrite: bool = False) -> Path:
    """Validate that an explicit metrics or report export destination is safe and writable."""
    return _validate_safe_target_file(Path(target_path), overwrite=overwrite)


def save_redacted_json(
    payload: object,
    target_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write any JSON-serializable payload as redacted JSON to a validated target file path."""
    dest = _validate_safe_target_file(Path(target_path), overwrite=overwrite)
    redacted_payload = redact_payload(payload)
    encoded = json.dumps(redacted_payload, indent=2, ensure_ascii=True).encode("utf-8")

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if is_reparse_point(dest.parent):
            raise TelemetryError(f"Unsafe parent directory for metrics export: '{dest.parent}'.")
        tmp_path = dest.parent / f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            with open(tmp_path, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest)
        except Exception as err:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise err
    except TelemetryError:
        raise
    except OSError as err:
        raise TelemetryError(f"Failed to export JSON to '{dest}': {err}", cause=err) from err
    return dest


def save_run_metrics(
    metrics: RunMetrics,
    target_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write redacted RunMetrics JSON to a validated target file path."""
    return save_redacted_json(
        metrics.model_dump(mode="json"),
        target_path,
        overwrite=overwrite,
    )


def persist_session_metrics(metrics: RunMetrics, metrics_dir: Path) -> Path:
    """Persist or update the logical run's RunMetrics record inside metrics_dir/<run_id>.json."""
    safe_id = "".join(ch if ch in _SAFE_RUN_ID_CHARS else "_" for ch in metrics.run_id)
    if not safe_id:
        safe_id = "run_unknown"
    target = Path(metrics_dir) / f"{safe_id}.json"
    return save_run_metrics(metrics, target, overwrite=True)


def _load_metrics_file(path: Path) -> RunMetrics:
    if not path.exists() or not path.is_file():
        raise TelemetryError(f"Metrics file not found: '{path}'.")
    if is_reparse_point(path):
        raise TelemetryError(f"Refusing to read unsafe symlink/reparse metrics file: '{path}'.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as err:
        raise TelemetryError(f"Corrupted metrics JSON at '{path}': {err}", cause=err) from err
    if not isinstance(raw, dict):
        raise TelemetryError(f"Metrics file '{path}' must decode to a JSON object.")
    ver = raw.get("schema_version")
    if ver != METRICS_SCHEMA_VERSION:
        raise TelemetryError(
            f"Unsupported RunMetrics schema_version={ver!r} at '{path}' (expected {METRICS_SCHEMA_VERSION})."
        )
    try:
        return RunMetrics.model_validate(raw)
    except ValidationError as err:
        raise TelemetryError(f"Invalid RunMetrics schema in '{path}': {err}", cause=err) from err


def load_run_metrics(
    run_id_or_path: str,
    *,
    search_dirs: Optional[Sequence[Path]] = None,
) -> RunMetrics:
    """Resolve and validate RunMetrics by direct .json file path or run identifier."""
    candidate = Path(run_id_or_path)
    if candidate.suffix.lower() == ".json" or any(sep in run_id_or_path for sep in ("/", "\\")):
        return _load_metrics_file(candidate)

    safe_id = "".join(ch if ch in _SAFE_RUN_ID_CHARS else "_" for ch in run_id_or_path.strip())
    dirs = list(search_dirs or [Path("traces") / "metrics", Path(".yok_ai") / "metrics"])
    for folder in dirs:
        target = Path(folder) / f"{safe_id}.json"
        if target.is_file():
            return _load_metrics_file(target)

    searched_str = ", ".join(str(Path(d)) for d in dirs)
    raise TelemetryError(
        f"No metrics record found for run_id '{run_id_or_path}' in [{searched_str}]."
    )


def list_stored_metrics(
    *,
    search_dirs: Optional[Sequence[Path]] = None,
) -> List[RunMetrics]:
    """List all valid RunMetrics JSON files across configured local directories, newest first."""
    dirs = list(search_dirs or [Path("traces") / "metrics", Path(".yok_ai") / "metrics"])
    by_run_id: dict[str, RunMetrics] = {}
    for folder in dirs:
        p = Path(folder)
        if not p.is_dir() or is_reparse_point(p):
            continue
        for item in sorted(p.glob("*.json")):
            if is_reparse_point(item):
                continue
            try:
                rec = _load_metrics_file(item)
            except TelemetryError:
                continue
            existing = by_run_id.get(rec.run_id)
            if existing is None or (rec.started_at >= existing.started_at):
                by_run_id[rec.run_id] = rec

    return sorted(by_run_id.values(), key=lambda m: m.started_at, reverse=True)
