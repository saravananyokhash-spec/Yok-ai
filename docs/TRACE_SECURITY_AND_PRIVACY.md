# YOK AI — Trace Security and Privacy Boundaries (Phase 6)

## 1. Threat Model & Defense-in-Depth Controls

Local autonomous coding agents process files, URLs, environment settings, HTTP payloads, and shell command arguments that may contain credentials or API tokens. Phase 6 enforces defense-in-depth sanitization prior to persisting telemetry, execution traces, JSONL events, CLI metric summaries, and checkpoints.

---

## 2. Redaction Architecture ([`src/yok_ai/metrics/redaction.py`](file:///D:/YOK%20AI/src/yok_ai/metrics/redaction.py))

Redaction operates recursively on deep copies across dicts, lists, tuples, bytes, and strings:

1. **URL Sanitization:** Strips userinfo (`user:pass@host`) and sensitive query parameters (`api_key`, `apikey`, `token`, `access_token`, `refresh_token`, `id_token`, `auth`, `auth_token`, `client_secret`, `secret`, `password`, `passwd`, `pwd`, `key`) while preserving scheme, host, path, and non-sensitive query parameters (`safe=1`).
2. **Environment Literal Detection:** Scans values of active `os.environ` variables whose names match sensitive fragments (`API_KEY`, `SECRET`, `PASSWORD`, `ACCESS_TOKEN`, `PRIVATE_KEY`, etc.) and replaces occurrences >= 6 chars with `[REDACTED_ENV_SECRET]`.
3. **Structured Secret Pattern Rules:** Redacts PEM private key blocks, `Authorization: Bearer` / `Basic` headers, standalone Bearer tokens, OpenAI/Anthropic (`sk-...`), GitHub (`ghp_...`, `github_pat_...`), Google (`AIza...`), AWS (`AKIA...`), HuggingFace (`hf_...`), Slack (`xox...`), key/value secret assignments (`PASSWORD=...`, `OPENAI_API_KEY=...`, preserving `&` query delimiters), and credential CLI flags (`--api-key`, `--token`, etc.).
4. **Sensitive Dictionary Keys with Telemetry False-Positive Exclusion:** Exact/suffix key checks redact values under keys such as `authorization`, `api_key`, `password`, `secret`, `token`, `private_key`, `cookie`, etc., while explicitly preserving metric fields (`prompt_tokens`, `completion_tokens`, `total_tokens`, `max_tokens`, `prompt_tokens_reported`, `completion_tokens_reported`, `token_metrics`).
5. **Redact Before Truncate (`bound_and_redact_text`):** Redaction executes before tail truncation so partial keys cannot evade regex patterns near size cutoffs.

---

## 3. Non-Mutation & Safe Path Handling

- **Zero Live State Mutation:** `ConversationContext`, model generation requests, and tool execution inputs passed to `ToolRegistry.execute()` are never altered by telemetry redaction.
- **Path & Export Hardening:** `RunTracer` and `metrics/exporter.py` validate targets against null bytes, directory targets, and symlink/reparse points (`is_reparse_point`), enforce explicit overwrite consent (`--overwrite-metrics` / `--overwrite`), and write atomically via sibling temp files + `os.fsync` + `os.replace`.

---

## 4. Explicit Limitations & Historical Notice

- Pattern-based and key-based redaction is best-effort defense-in-depth and cannot guarantee detection of arbitrary custom, obfuscated, encoded, or high-entropy secrets (`REDACTION_LIMITATIONS_DISCLOSURE`).
- Historical JSON traces written in `traces/` prior to Phase 6 are retained for backward auditability and are **not** retroactively modified; they may contain unredacted payloads from earlier runs.
- Telemetry security reduces accidental credential leakage on disk; shell tool executions remain governed by application-level workspace rules and `ApprovalPolicy`, not OS/container isolation.
