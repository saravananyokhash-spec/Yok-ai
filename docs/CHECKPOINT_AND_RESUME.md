# YOK AI — Atomic Checkpointing & Authorization-Aware Resume

[`src/yok_ai/agent/checkpoint.py`](file:///D:/YOK%20AI/src/yok_ai/agent/checkpoint.py) persists resumable execution state across interruptions, failures, or authorization pauses via atomic `.yok_ai/checkpoint.json` checkpoints (`CHECKPOINT_SCHEMA_VERSION = 1`).

---

## 1. Atomic Persistence & Secret Hygiene

1. **Workspace Containment & Reparse Protection:** Paths under `checkpoint_dir` (`.yok_ai`) are resolved strictly through `WorkspacePathValidator`; symlinks or NTFS reparse points at `.yok_ai` or `checkpoint.json` raise `WorkspaceSecurityError`.
2. **Atomic Write Sequence:** Serializes indented UTF-8 JSON to a sibling temporary file inside `.yok_ai/`, calls `flush()` + `os.fsync()`, and atomically swaps via `os.replace()`. Existing checkpoints are preserved intact if write/replace fails.
3. **Fail-Closed Secret Hygiene:**
   - `sanitize_provider_url()` strips userinfo credentials (`user:pass@`) and rejects URLs containing sensitive query parameters (`api_key`, `token`, `secret`, `password`, etc.) with `CheckpointError`.
   - Before persisting, serialized payloads are scanned against sensitive token patterns (`sk-...`, `ghp_...`, `github_pat_...`, `AIza...`, `AKIA...`, bearer/API-key assignments, PEM private keys). Detected secrets are redacted before write, `is_resumable` is forced to `False`, and `secret_redaction_triggered` is recorded.

---

## 2. Resumable & Terminal States

| State | Saved on Disk | Resumable? | Notes |
| :--- | :--- | :--- | :--- |
| `CANCELLED` / `INTERRUPTED` (`Ctrl+C`) | Yes | Yes | Restores exact `current_step`, `ConversationContext`, `tool_executions`, evidence, and pending/uncertain call state. |
| `BLOCKED` (Missing approval on protected tool or verification command) | Yes | Yes (if allowed by current `ApprovalPolicy`) | Restores exact `pending_operation` for re-evaluation on resume. |
| `BLOCKED` (Non-bypassable `ApprovalPolicy` DENY) | Yes (`completed`/policy-stopped) | No (`is_resumable=False`) | Stopped by security policy; cannot bypass via `--resume` or `--auto-approve`. |
| `STALLED` / `MAX_STEPS_EXCEEDED` / transient `ERROR` | Yes | Conditional (`--extend-budget`) | Requires explicit `--extend-budget` (+ `--max-steps` / `--extra-retries`) on `--resume`; cumulative `total_recovery_attempts` is preserved (never silently reset to zero). |
| `COMPLETED` | Cleared (or archived when enabled) | No | Active `checkpoint.json` is deleted cleanly when `clear_checkpoint_on_complete=True`. |

---

## 3. CLI `--resume` Workflow & Security Invariants

```powershell
# Interrupted or blocked run prints resumable command:
yok run --resume --workspace "D:\path\to\workspace"

# Extending step or stagnation budgets explicitly after STALLED / MAX_STEPS_EXCEEDED:
yok run --resume --workspace "D:\path\to\workspace" --extend-budget --max-steps 20 --extra-retries 2
```

- **Optional `TASK` Enforcement:** Fresh `yok run` requires positional `TASK`; `yok run --resume` forbids supplying positional `TASK` (authoritative `original_task` is restored directly from checkpoint).
- **Compatibility Checks (`validate_for_resume`):** Verifies `schema_version == 1`, resolved `workspace_root` equality, architecture/model conflicts (`--dual-model`, `--model`, `--planner-model`, `--coder-model`), completed-checkpoint rejection, and optional step/recovery budget extension flags.
- **No Unchecked Tool Replay & Stale Check Detection:**
  - Already-completed `tool_call_id` records are preserved without duplicate re-execution.
  - A pending `awaiting_approval` call is validated through `Tool.validate_arguments()` (rejecting tampered schema extras), re-evaluated through live `ApprovalPolicy` (`DENY` blocks immediately even under `--auto-approve`), and prompted cleanly unless `--auto-approve` permits non-DENY tools.
  - An interrupted mutating tool call (`uncertain_interrupted`) inspects on-disk existence/hash changes cleanly rather than blindly re-executing writes.
  - External workspace changes made while paused are detected via `VerificationEvidenceRegistry.refresh_freshness()`, automatically marking stale evidence and injecting a non-duplicating `ConversationContext` notice so the model re-verifies before completion.
