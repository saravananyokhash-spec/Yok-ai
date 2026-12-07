"""Unit tests for reasoning-block separation and Ollama dual-model enhancements."""

import json
from typing import Any, Dict, List
import httpx
import pytest

from yok_ai.config import Settings
from yok_ai.exceptions import ModelResponseError
from yok_ai.llm.providers.ollama import (
    OllamaProvider,
    extract_fallback_tool_calls,
    supports_thinking_parameter,
)
from yok_ai.llm.thinking import separate_thinking, strip_thinking
from yok_ai.llm.types import (
    FinishReason,
    FunctionDefinition,
    GenerationRequest,
    Message,
    Role,
    ToolDefinition,
)


def _sample_tools() -> List[ToolDefinition]:
    return [
        ToolDefinition(
            function=FunctionDefinition(
                name="read_file",
                description="Read a file",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            )
        ),
        ToolDefinition(
            function=FunctionDefinition(
                name="write_file",
                description="Write a file",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            )
        ),
    ]


# ---------------------------------------------------------------------------
# Thinking separation tests
# ---------------------------------------------------------------------------


def test_separate_thinking_blocks_and_message_thinking() -> None:
    """Think tags and message.thinking are separated cleanly from actionable output."""
    actionable, thinking = separate_thinking(
        '<think>Let me call <tool_call>{"name": "write_file", "arguments": {"path": "x"}}</tool_call></think>\n{"objective": "Build app", "steps": ["Step 1"]}',
        raw_thinking="Initial reasoning",
    )
    assert actionable == '{"objective": "Build app", "steps": ["Step 1"]}'
    assert thinking is not None
    assert "Initial reasoning" in thinking
    assert "<tool_call>" in thinking
    assert strip_thinking("<thinking>internal</thinking>Answer") == "Answer"


@pytest.mark.parametrize(
    "bad_content",
    [
        "<think>unterminated reasoning",
        "Answer before <think>interleaved</think>",
        "Stray </think> closing tag",
    ],
)
def test_separate_thinking_fails_closed_on_malformed_tags(bad_content: str) -> None:
    """Malformed, unterminated, or interleaved reasoning tags raise ModelResponseError."""
    with pytest.raises(ModelResponseError):
        separate_thinking(bad_content)


def test_ollama_provider_never_executes_tool_calls_inside_thinking() -> None:
    """Tool-call syntax embedded inside <think>...</think> must not become executable tool calls."""
    provider = OllamaProvider(Settings(model_name="qwen3:4b"))
    raw = {
        "model": "qwen3:4b",
        "message": {
            "role": "assistant",
            "thinking": '<tool_call>{"name": "read_file", "arguments": {"path": "secret.txt"}}</tool_call>',
            "content": '<think><tool_call>{"name": "write_file", "arguments": {"path": "pwn.py", "content": "x"}}</tool_call></think>\nFinal text reply.',
        },
        "done": True,
        "done_reason": "stop",
    }

    resp = provider._parse_generation_response(
        raw, allowed_tool_names={"read_file", "write_file"}
    )
    assert resp.content == "Final text reply."
    assert resp.has_tool_calls is False
    assert resp.tool_calls == []
    assert resp.tool_call_source == "none"
    assert resp.thinking is not None
    assert "secret.txt" in resp.thinking
    assert "pwn.py" in resp.thinking


# ---------------------------------------------------------------------------
# Per-request model, structured format, thinking parameter support
# ---------------------------------------------------------------------------


def test_ollama_per_request_model_and_response_format() -> None:
    """Per-request model override and JSON schema format serialize cleanly."""
    provider = OllamaProvider(Settings(model_name="qwen2.5:3b"))
    schema = {"type": "object", "properties": {"objective": {"type": "string"}}}
    req = GenerationRequest(
        messages=[Message(role=Role.USER, content="Plan app")],
        model="qwen3:4b",
        response_format=schema,
        think=False,
    )
    payload = provider._serialize_request(req)
    assert payload["model"] == "qwen3:4b"
    assert payload["format"] == schema
    assert payload["think"] is False


def test_unsupported_thinking_parameter_omitted_for_non_thinking_models() -> None:
    """Unsupported `think` option must NOT be sent to Qwen2.5 or non-thinking models."""
    assert supports_thinking_parameter("qwen3:4b") is True
    assert supports_thinking_parameter("qwen2.5:3b") is False
    assert supports_thinking_parameter("qwen2.5-coder:7b") is False
    assert supports_thinking_parameter("custom-model:latest", capabilities=["completion", "tools"]) is False
    assert supports_thinking_parameter("custom-model:latest", capabilities=["completion", "thinking"]) is True

    provider = OllamaProvider(Settings(model_name="qwen2.5:3b"))
    req = GenerationRequest(
        messages=[Message(role=Role.USER, content="Hello")],
        model="qwen2.5:3b",
        think=False,
    )
    payload = provider._serialize_request(req)
    assert "think" not in payload


# ---------------------------------------------------------------------------
# Native precedence vs conservative fallback tool parsing
# ---------------------------------------------------------------------------


def test_recognized_fallback_tool_calls_parse_when_native_absent() -> None:
    """Recognized <tool_call> format referencing registered tool parses cleanly."""
    provider = OllamaProvider(Settings(model_name="qwen2.5-coder:7b"))
    raw = {
        "model": "qwen2.5-coder:7b",
        "message": {
            "role": "assistant",
            "content": '<tool_call>{"name": "read_file", "arguments": {"path": "main.py"}}</tool_call>',
        },
        "done": True,
        "done_reason": "stop",
    }

    resp = provider._parse_generation_response(
        raw, allowed_tool_names={"read_file", "write_file"}
    )
    assert resp.has_tool_calls is True
    assert resp.tool_call_source == "fallback"
    assert resp.finish_reason == FinishReason.TOOL_CALLS
    assert resp.tool_calls[0].function.name == "read_file"
    assert resp.tool_calls[0].function.arguments == {"path": "main.py"}


@pytest.mark.parametrize(
    "text",
    [
        'Here is an example in Markdown:\n```json\n{"name": "write_file", "arguments": {"path": "a.py", "content": "x"}}\n```\nPlease confirm.',
        'Conversational reply containing {"status": "ok", "count": 3}.',
        '{"name": "unregistered_dangerous_tool", "arguments": {"cmd": "whoami"}}',
        '<tool_call>{"name": "unknown_tool", "arguments": {"x": 1}}</tool_call>',
        '{"objective": "Build module", "steps": ["Write file"]}',
    ],
)
def test_arbitrary_json_or_unregistered_tools_not_executed(text: str) -> None:
    """Arbitrary JSON, Markdown code examples, and unregistered tools stay text."""
    calls = extract_fallback_tool_calls(
        text, allowed_tool_names={"read_file", "write_file"}
    )
    assert calls == []


def test_native_tool_calls_take_precedence_preventing_duplicate_fallback() -> None:
    """When native tool_calls exist alongside <tool_call> text, fallback does not execute twice."""
    provider = OllamaProvider(Settings(model_name="qwen2.5-coder:7b"))
    raw = {
        "model": "qwen2.5-coder:7b",
        "message": {
            "role": "assistant",
            "content": '<tool_call>{"name": "read_file", "arguments": {"path": "main.py"}}</tool_call>',
            "tool_calls": [
                {"id": "native_1", "function": {"name": "read_file", "arguments": {"path": "main.py"}}}
            ],
        },
        "done": True,
        "done_reason": "tool_calls",
    }

    resp = provider._parse_generation_response(
        raw, allowed_tool_names={"read_file"}
    )
    assert resp.tool_call_source == "native"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "native_1"


def test_ollama_generate_records_latency_and_unfabricated_metadata() -> None:
    """Mocked HTTPX transport captures measured latency and authentic Ollama metadata."""
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": '<tool_call>{"name": "read_file", "arguments": {"path": "app.py"}}</tool_call>',
                },
                "done": True,
                "done_reason": "stop",
                "total_duration": 123456,
            },
        )

    provider = OllamaProvider(Settings(model_name="qwen2.5:3b"))
    provider._client = httpx.Client(
        base_url="http://localhost:11434",
        transport=httpx.MockTransport(handler),
    )

    resp = provider.generate(
        GenerationRequest(
            messages=[Message(role=Role.USER, content="Read app.py")],
            tools=_sample_tools(),
            model="qwen2.5-coder:7b",
        )
    )
    provider.close()

    assert seen_payloads[0]["model"] == "qwen2.5-coder:7b"
    assert resp.model == "qwen2.5-coder:7b"
    assert resp.latency_seconds is not None and resp.latency_seconds >= 0.0
    assert resp.tool_call_source == "fallback"
    assert resp.tool_calls[0].function.name == "read_file"
    # prompt_eval_count and eval_count omitted by server -> never fabricated
    assert resp.usage.prompt_tokens_reported is None
    assert resp.usage.completion_tokens_reported is None
    assert resp.metadata == {"model": "qwen2.5-coder:7b", "done": True, "done_reason": "stop", "total_duration": 123456}
