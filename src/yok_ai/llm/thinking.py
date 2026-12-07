"""Separation of model reasoning blocks from actionable response content."""

import re
from typing import List, Optional, Tuple

from yok_ai.exceptions import ModelResponseError

_OPEN_TAG_RE = re.compile(r"^<(think|thinking)\s*>", re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?(think|thinking)\s*>", re.IGNORECASE)


def separate_thinking(
    content: Optional[str],
    raw_thinking: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Separate reasoning content from actionable model output.

    Supports both Ollama's explicit ``message.thinking`` field and leading
    ``<think>...</think>`` / ``<thinking>...</thinking>`` blocks inside
    ``message.content``.

    Fails closed with ``ModelResponseError`` when thinking blocks are
    unterminated or interleaved later inside actionable content so tool-like
    text inside reasoning is never executed.
    """
    thinking_parts: List[str] = []
    if raw_thinking is not None:
        if not isinstance(raw_thinking, str):
            raise ModelResponseError(
                f"Message thinking must be string or None, got {type(raw_thinking).__name__}"
            )
        if raw_thinking.strip():
            thinking_parts.append(raw_thinking.strip())

    if content is None:
        combined_thinking = "\n\n".join(thinking_parts) if thinking_parts else None
        return None, combined_thinking

    if not isinstance(content, str):
        raise ModelResponseError(
            f"Message content must be string or None, got {type(content).__name__}"
        )

    value = content.lstrip()
    saw_leading_tag = False
    while True:
        open_match = _OPEN_TAG_RE.match(value)
        if not open_match:
            break
        saw_leading_tag = True
        tag_name = open_match.group(1)
        close_re = re.compile(rf"</{re.escape(tag_name)}\s*>", re.IGNORECASE)
        close_match = close_re.search(value, pos=open_match.end())
        if close_match is None:
            raise ModelResponseError("Unterminated thinking block in model response")
        block_inner = value[open_match.end() : close_match.start()].strip()
        if block_inner:
            thinking_parts.append(block_inner)
        value = value[close_match.end() :].lstrip()

    if _ANY_THINK_TAG_RE.search(value):
        raise ModelResponseError("Unexpected reasoning marker in actionable content")

    combined_thinking = "\n\n".join(thinking_parts) if thinking_parts else None
    actionable = value if saw_leading_tag else content
    return actionable, combined_thinking


def strip_thinking(content: str) -> str:
    """Return actionable text with valid leading thinking blocks removed."""
    actionable, _ = separate_thinking(content)
    return actionable if actionable is not None else ""
