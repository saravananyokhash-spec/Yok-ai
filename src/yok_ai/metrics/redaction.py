"""Conservative recursive secret and credential redaction for telemetry and traces.

Explicit Security Disclosure:
Pattern-based and key-based redaction is best-effort defense-in-depth and cannot
guarantee detection of every possible custom, obfuscated, or high-entropy secret.
Live ConversationContext and live tool execution inputs are never mutated in place.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

REDACTION_PLACEHOLDER = "[REDACTED_SECRET]"

REDACTION_LIMITATIONS_DISCLOSURE = (
    "Pattern-based and key-based redaction reduces credential exposure in telemetry and traces, "
    "but cannot guarantee detection of arbitrary unknown, encoded, or high-entropy secrets. "
    "Historical traces created prior to Phase 6 may contain unredacted payloads."
)

# Exact or suffix-matched secret field names (intentionally excludes benign metric names
# such as prompt_tokens, completion_tokens, total_tokens, max_tokens, and token_metrics).
_SENSITIVE_EXACT_KEYS: Set[str] = {
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "x-auth-token",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "bearer_token",
    "oauth_token",
    "client_secret",
    "secret",
    "secret_key",
    "password",
    "passwd",
    "pwd",
    "private_key",
    "credentials",
    "credential",
    "cookie",
    "set-cookie",
    "token",
}

_SENSITIVE_KEY_SUFFIXES: Tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "-api-key",
    "_access_token",
    "_refresh_token",
    "_auth_token",
    "_bearer_token",
    "_id_token",
    "_oauth_token",
    "_client_secret",
    "_secret_key",
    "_secret",
    "_password",
    "_passwd",
    "_private_key",
    "_credential",
    "_credentials",
)

_SENSITIVE_QUERY_KEYS: Set[str] = {
    "api_key",
    "apikey",
    "token",
    "access_token",
    "refresh_token",
    "id_token",
    "auth",
    "auth_token",
    "client_secret",
    "secret",
    "password",
    "passwd",
    "pwd",
    "key",
}

_SENSITIVE_ENV_FRAGMENTS: Tuple[str, ...] = (
    "API_KEY",
    "APIKEY",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "ACCESS_TOKEN",
    "REFRESH_TOKEN",
    "AUTH_TOKEN",
    "PRIVATE_KEY",
    "BEARER",
)

_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)

_TEXT_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "private_key_pem",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)",
            re.IGNORECASE,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        "auth_header_bearer",
        re.compile(r"(Authorization\s*:\s*Bearer\s+)[^\s\"']+", re.IGNORECASE),
        r"\1[REDACTED_TOKEN]",
    ),
    (
        "auth_header_basic",
        re.compile(r"(Authorization\s*:\s*Basic\s+)[^\s\"']+", re.IGNORECASE),
        r"\1[REDACTED_CREDENTIAL]",
    ),
    (
        "bearer_token",
        re.compile(r"\b(Bearer\s+)[A-Za-z0-9._\-+/=]{10,}", re.IGNORECASE),
        r"\1[REDACTED_TOKEN]",
    ),
    (
        "openai_anthropic_key",
        re.compile(r"\bsk-(?:live-|test-|proj-|svcacct-|ant-)?[A-Za-z0-9_\-]{12,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "github_token",
        re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
        ),
        "[REDACTED_TOKEN]",
    ),
    (
        "aws_access_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "huggingface_token",
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        "[REDACTED_TOKEN]",
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
        "[REDACTED_TOKEN]",
    ),
    (
        "sensitive_kv_assignment",
        re.compile(
            r"\b([A-Za-z0-9_]*(?:API_KEY|APIKEY|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|CLIENT_SECRET|SECRET_KEY|SECRET|PASSWORD|PASSWD)\s*[:=]\s*['\"]?)([^\s'\",;&]{4,})",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_SECRET]",
    ),
    (
        "sensitive_cli_flag",
        re.compile(
            r"(--(?:api[-_]?key|token|access[-_]?token|client[-_]?secret|password|secret)\s+)([^\s\"']+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_SECRET]",
    ),
)


def _is_sensitive_key(key: str) -> bool:
    norm = str(key).strip().lower()
    if not norm:
        return False
    if norm in _SENSITIVE_EXACT_KEYS:
        return True
    if any(norm.endswith(sfx) for sfx in _SENSITIVE_KEY_SUFFIXES):
        return True
    return False


def _sanitize_url_match(url_str: str, categories: Set[str]) -> str:
    try:
        parsed = urlparse(url_str)
    except Exception:
        return url_str

    changed = False
    netloc = parsed.netloc
    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        port_part = f":{parsed.port}" if parsed.port is not None else ""
        netloc = f"[REDACTED]@{host}{port_part}"
        changed = True
        categories.add("url_credentials")

    query = parsed.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        new_pairs: List[Tuple[str, str]] = []
        q_changed = False
        for k, v in pairs:
            if k.strip().lower() in _SENSITIVE_QUERY_KEYS and v:
                new_pairs.append((k, "[REDACTED]"))
                q_changed = True
                categories.add("url_query_secret")
            else:
                new_pairs.append((k, v))
        if q_changed:
            query = urlencode(new_pairs)
            changed = True

    if not changed:
        return url_str
    return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, query, parsed.fragment))


def redact_text_with_stats(text: str) -> Tuple[str, int, List[str]]:
    """Redact recognized secrets from text, returning (cleaned_text, count, categories)."""
    if not text:
        return text, 0, []

    cleaned = text
    total_hits = 0
    categories: Set[str] = set()

    # 1. URLs containing embedded userinfo or sensitive query parameters
    def _url_sub(match: re.Match[str]) -> str:
        nonlocal total_hits
        orig = match.group(0)
        before_cats = len(categories)
        sanitized = _sanitize_url_match(orig, categories)
        if sanitized != orig:
            total_hits += max(1, len(categories) - before_cats)
        return sanitized

    cleaned = _URL_RE.sub(_url_sub, cleaned)

    # 2. Active environment secret literals (values >= 6 chars under secret env variable names)
    for env_key, env_val in os.environ.items():
        if not env_val or len(env_val.strip()) < 6:
            continue
        upper_k = env_key.upper()
        if any(frag in upper_k for frag in _SENSITIVE_ENV_FRAGMENTS):
            val_stripped = env_val.strip()
            if val_stripped in cleaned:
                cleaned = cleaned.replace(val_stripped, "[REDACTED_ENV_SECRET]")
                total_hits += 1
                categories.add("env_secret_literal")

    # 3. Structural token, PEM, header, and assignment patterns
    for label, pattern, repl in _TEXT_PATTERNS:
        cleaned, sub_count = pattern.subn(repl, cleaned)
        if sub_count > 0:
            total_hits += sub_count
            categories.add(label)

    return cleaned, total_hits, sorted(categories)


def redact_text(text: str) -> str:
    """Redact recognized secrets from a string cleanly."""
    cleaned, _, _ = redact_text_with_stats(text)
    return cleaned


def redact_payload_with_stats(
    value: Any,
    *,
    max_depth: int = 32,
) -> Tuple[Any, int, List[str]]:
    """Recursively return a redacted deep copy of dicts/lists/strings without mutating input."""
    categories: Set[str] = set()
    total_count = 0

    def _walk(node: Any, depth: int, seen: Set[int]) -> Any:
        nonlocal total_count
        if depth > max_depth:
            return "[REDACTED_MAX_DEPTH]"
        if node is None or isinstance(node, (bool, int, float)):
            return node
        if isinstance(node, str):
            cleaned, hits, cats = redact_text_with_stats(node)
            if hits > 0:
                total_count += hits
                categories.update(cats)
            return cleaned
        if isinstance(node, bytes):
            decoded = node.decode("utf-8", errors="replace")
            cleaned, hits, cats = redact_text_with_stats(decoded)
            if hits > 0:
                total_count += hits
                categories.update(cats)
            return cleaned

        obj_id = id(node)
        if isinstance(node, dict):
            if obj_id in seen:
                return "[CYCLE]"
            seen.add(obj_id)
            out: Dict[str, Any] = {}
            try:
                for k, v in node.items():
                    key_str = str(k)
                    if _is_sensitive_key(key_str) and v not in (None, "", False):
                        out[key_str] = REDACTION_PLACEHOLDER
                        total_count += 1
                        categories.add(f"sensitive_key:{key_str.lower()}")
                    else:
                        out[key_str] = _walk(v, depth + 1, seen)
            finally:
                seen.discard(obj_id)
            return out

        if isinstance(node, (list, tuple, set)):
            if obj_id in seen:
                return ["[CYCLE]"]
            seen.add(obj_id)
            try:
                items = [_walk(item, depth + 1, seen) for item in node]
            finally:
                seen.discard(obj_id)
            return items

        # Conservative conversion of other non-primitive objects via str()
        cleaned, hits, cats = redact_text_with_stats(str(node))
        if hits > 0:
            total_count += hits
            categories.update(cats)
        return cleaned

    cleaned_root = _walk(value, 0, set())
    return cleaned_root, total_count, sorted(categories)


def redact_payload(value: Any, *, max_depth: int = 32) -> Any:
    """Return a defensively redacted copy of arbitrary nested dicts, lists, and strings."""
    cleaned, _, _ = redact_payload_with_stats(value, max_depth=max_depth)
    return cleaned


def bound_and_redact_text(
    text: Optional[str],
    *,
    max_chars: int = 2000,
    redact: bool = True,
) -> Tuple[Optional[str], bool, int]:
    """Redact (first!) then tail/head-bound text cleanly for trace storage.

    Redacting prior to truncation prevents truncated partial secret fragments from
    evading pattern rules cleanly.
    """
    if text is None:
        return None, False, 0
    cleaned = text
    red_count = 0
    if redact:
        cleaned, red_count, _ = redact_text_with_stats(text)
    if max_chars > 0 and len(cleaned) > max_chars:
        marker = f"... [truncated {len(cleaned) - max_chars} chars]"
        keep = max(0, max_chars - len(marker))
        return cleaned[:keep] + marker, True, red_count
    return cleaned, False, red_count
