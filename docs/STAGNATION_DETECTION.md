# YOK AI — Phase 4 Stagnation Detection & Progress Tracking

**Module:** [`src/yok_ai/agent/stagnation.py`](file:///D:/YOK%20AI/src/yok_ai/agent/stagnation.py)  
**Controller Integration:** [`src/yok_ai/agent/controller.py`](file:///D:/YOK%20AI/src/yok_ai/agent/controller.py)

---

## 1. Stagnation Taxonomy (`StagnationType`)

| Stagnation Classification | Trigger Condition | Default Threshold |
| :--- | :--- | :---: |
| **`duplicate_action`** | Two identical failing tool calls (`tool_name` + canonical args hash) with identical error category and no intervening file modification | `max_duplicate_actions = 2` |
| **`repeated_failure`** | Repeated identical failing calls beyond `2` or across varying failure categories (including when unchanged read-only calls occur in between) | `max_duplicate_actions = 2` |
| **`noop_edit`** | Consecutive `write_file` or `edit_file` successes leaving before/after file bytes identical | `max_noop_edits = 2` |
| **`read_without_progress`** | Consecutive read-only inspections repeating identical scope/output without discovering new files, line ranges, or mutated bytes | `max_readonly_stagnation_calls = 3` |
| **`circular_loop`** | Alternating 2-step `(A -> B -> A -> B)` or 3-step `(A -> B -> C -> A -> B -> C)` cycles with identical outputs and zero file modifications | `period in (2, 3)` |
| **`unchanged_verification_failure`** | Identical failing verification command + output signature repeated without any workspace file modification between runs | `max_unchanged_verification_failures = 2` |
| **`repeated_finish_rejection`** | Consecutive rejected `finish_task` calls with no intervening workspace mutations | `max_duplicate_actions = 2` |

---

## 2. Canonical Signatures & Bounded Fingerprinting

- **Deterministic Normalization:** `canonicalize_arguments()` serializes arguments via `json.dumps(..., sort_keys=True)` so equivalent key orderings map identically (`{"a": 1, "b": 2}` == `{"b": 2, "a": 1}`), while preserving semantically meaningful differences (`start_line`, `end_line`, `path`, `old_text`, `new_text`, `cwd`, `file_glob`).
- **Volatile Exclusions:** Timestamps, formatting noise, and per-call `tool_call_id` values never alter action signatures.
- **Single-Path Bounded Fingerprinting:** `compute_bounded_fingerprint()` hashes ONLY the targeted regular file (`<= 2 MB` cap) inside `workspace_root`, checking `is_reparse_point()` first so external symlinks and Windows NTFS junctions are never traversed and whole-workspace hashing never runs per step.

---

## 3. Measurable Progress & Counter Reset Semantics

`StagnationDetector.observe()` marks `progress_made=True` ONLY on verified evidence:
1. A mutating tool (`write_file`, `edit_file`, `create_directory`) creates a file/dir or alters target bytes (`after_fingerprint != before_fingerprint`).
2. A read-only inspection (`read_file`, `list_directory`, `search_files`, `validate_project`) uncovers a previously unseen file, line range, search pattern/glob, or newly modified file hash.
3. A `run_command` call (especially verification) succeeds after an earlier command failure.
4. `finish_task` satisfies completion verification.

No-op edits/writes (`after == before`) and unchanged failing runs never count as progress. Genuine workspace progress resets local stagnation streaks (`_failed_verification_streak`, `_finish_rejection_streak`), **never** resetting cumulative `RecoveryBudgetTracker.total_recovery_attempts`.

---

## 4. Intervention & Terminal `AgentStatus.STALLED` Summary

When stagnation fires inside `max_stagnation_interventions` (`2`), `build_stagnation_intervention_directive()` supplies a structured prompt citing failure classification, previous action, actual error output, why repetition is ineffective, tool schema contract hints, and concrete valid alternatives (with optional disabled-by-default `enable_planner_replanning=False`).

Once stagnation intervention budget is exhausted, `Agent.run()` terminates cleanly with `AgentStatus.STALLED` and populates `AgentResult.stagnation_summary` with:
- `stagnation_classification`
- `last_meaningful_action`
- `last_failed_action`
- `failure_reason`
- `recovery_attempts`
- `files_created_or_modified`
- `verification_status`
- `remaining_known_work`
