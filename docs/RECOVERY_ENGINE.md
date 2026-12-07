# YOK AI — Phase 4 Response Anomaly & Recovery Engine

**Module:** [`src/yok_ai/agent/recovery.py`](file:///D:/YOK%20AI/src/yok_ai/agent/recovery.py)  
**Controller Integration:** [`src/yok_ai/agent/controller.py`](file:///D:/YOK%20AI/src/yok_ai/agent/controller.py)

---

## 1. Recovery Classification & Disposition Taxonomy

`RecoveryClassification` classifies response anomalies, provider failures, and execution blockers into 11 typed classes:

- **LLM / Protocol Anomalies:** `EMPTY_RESPONSE`, `TRUNCATED_LENGTH`, `MALFORMED_TOOL_CALL`, `TEXT_ONLY`, `PROVIDER_FAILURE`
- **Tool / Execution Failures:** `TOOL_ARGUMENT_ERROR`, `TOOL_EXECUTION_ERROR`, `SYNTAX_ERROR`, `AMBIGUOUS_EDIT`, `VERIFICATION_FAILURE`, `POLICY_DENIED`

`RecoveryDisposition` maps each failure cleanly to controller actionability:

| Disposition | Meaning | Example Classifications |
| :--- | :--- | :--- |
| **`RETRYABLE`** | Bounded inline regeneration / retry permitted | `EMPTY_RESPONSE`, `TRUNCATED_LENGTH`, `MALFORMED_TOOL_CALL`, transient timeout/503 |
| **`REQUIRES_CHANGED_ACTION`** | Must alter arguments, read file, or fix code before retrying | `TOOL_ARGUMENT_ERROR`, `SYNTAX_ERROR`, `AMBIGUOUS_EDIT`, `TOOL_EXECUTION_ERROR`, `VERIFICATION_FAILURE`, `TEXT_ONLY` |
| **`REQUIRES_USER_INTERVENTION`** | Protected tool lacked operator authorization (`APPROVAL_DENIED`) | `POLICY_DENIED` (`approval_denied`) |
| **`NON_RETRYABLE`** | Hard provider/protocol failure failing fast (`AgentStatus.ERROR`) | `FinishReason.ERROR`, `ProviderConnectionError`, missing model HTTP 404, HTTP 500 |
| **`SECURITY_DENIED`** | Non-bypassable policy or workspace security violation | `POLICY_DENIED` (`policy_denied`, `security_error`) |

Classification prioritizes structured `ToolExecutionOutcome` fields (`error_category`, `syntax_status`, `approval_decision`, `exit_code`, `path`) and provider metadata cleanly rather than brittle substring matching.

---

## 2. Bounded Recovery Budgets & `max_agent_steps` Semantics

Configurable in [`Settings`](file:///D:/YOK%20AI/src/yok_ai/config.py) (top-level keys, `YOK_*` env vars, or `[recovery]` TOML/JSON section) and enforced by `RecoveryBudgetTracker`:

| Setting | Default | Scope |
| :--- | :---: | :--- |
| `max_empty_response_retries` | `2` | Inline retries for empty responses without tool calls |
| `max_truncated_response_retries` | `2` | Inline retries for `FinishReason.LENGTH` truncated responses |
| `max_malformed_response_retries` | `2` | Inline retries for `FinishReason.TOOL_CALLS` w/ no tools or malformed `ModelResponseError` |
| `max_consecutive_text_replies` | `2` | Consecutive plain-text replies when `finish_task` is registered (triggers `INCOMPLETE` at limit) |
| `max_stagnation_interventions` | `2` | Corrective stagnation interventions before terminating `AgentStatus.STALLED` |
| `max_transient_provider_retries` | `1` | Inline retries for explicit timeouts or 429/502/503 errors |
| `max_total_recovery_attempts` | `8` | Hard cumulative cap across ALL recovery categories and stagnation interventions (never reset by local progress) |
| `enable_planner_replanning` / `max_planner_replans` | `False` / `1` | Optional read-only planner replanning on stagnation (`False` by default) |

### Invocation & Step Accounting
- **Inline response regenerations** (`EMPTY_RESPONSE`, `TRUNCATED_LENGTH`, `MALFORMED_TOOL_CALL`, transient provider error) execute within the current reasoning `step` cleanly up to per-category caps AND a hard total invocation ceiling of `max_agent_steps + max_total_recovery_attempts`.
- **Corrective action turns** (`TEXT_ONLY` replies, stagnation interventions, tool failure repairs) execute as subsequent ReAct turns bounded directly by `max_agent_steps`.

---

## 3. Conversation Context Integrity During Recovery

`ConversationContext.to_recovery_generation_request(...)` ([`context.py`](file:///D:/YOK%20AI/src/yok_ai/agent/context.py)) builds a defensive `GenerationRequest` copy carrying ephemeral corrective directives without mutating committed conversation history:
- Empty, truncated, and unparseable assistant responses are **never committed** into `self._messages`.
- Partial or truncated `tool_calls` on `FinishReason.LENGTH` responses are **never executed**.
- No synthetic `Role.TOOL` messages are fabricated for unexecuted calls.
- Role alternation (`SYSTEM -> USER -> (ASSISTANT -> TOOL+)+`), unique `tool_call_id` normalization, `_drain_unresolved_calls`, and `to_dict()` / `from_dict()` serialization remain intact, including on `KeyboardInterrupt` cancellation.

---

## 4. Security-Aware Recovery Rules

- `POLICY_DENIED` and workspace `SECURITY_ERROR` outcomes generate explicit non-bypass directives: the coder is warned never to retry encoded (`-EncodedCommand`), obfuscated, nested-interpreter (`cmd /c`, `iex`), or alternate bypasses, and never to access paths outside `workspace_root`.
- Recovery never enables `auto_approve`, never disables `enable_syntax_validation`, and never weakens `WorkspacePathValidator` or `ApprovalPolicy`.
- `run_command` continues operating with host user permissions and is **not** OS-sandboxed.
