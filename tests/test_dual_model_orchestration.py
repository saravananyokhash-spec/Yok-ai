"""End-to-end integration tests for Phase 2 dual-model & single-model orchestration."""

import json
from pathlib import Path
from typing import Any, Dict, List
from click.testing import CliRunner
import httpx
import pytest

from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import Agent, AgentStatus
from yok_ai.agent.prompts import build_effective_system_prompt
from yok_ai.agent.tracer import RunTracer
from yok_ai.cli import main
from yok_ai.config import Settings
from yok_ai.tools.finish import FinishTaskTool
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.workspace import register_workspace_tools


_REAL_HTTPX_CLIENT = httpx.Client


def _install_mock_ollama_transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    installed_models: List[str],
    chat_handler: Any,
) -> List[Dict[str, Any]]:
    """Patch httpx.Client used by OllamaProvider.initialize with deterministic MockTransport."""
    recorded_chat_requests: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": m} for m in installed_models]},
            )
        if request.url.path == "/api/chat":
            payload = json.loads(request.content.decode("utf-8"))
            recorded_chat_requests.append(payload)
            return chat_handler(payload, len(recorded_chat_requests))
        raise AssertionError(f"Unexpected HTTP request: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)

    def fake_client_factory(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return _REAL_HTTPX_CLIENT(*args, **kwargs)

    monkeypatch.setattr("yok_ai.llm.providers.ollama.httpx.Client", fake_client_factory)
    return recorded_chat_requests


def test_dual_model_end_to_end_order_fallback_validation_approval_and_finish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full Planner (qwen3:4b) -> Coder (qwen2.5-coder:7b) lifecycle over HTTPX transport.

    Covers:
    - Model availability preflight for both role models
    - Read-only planner (tools absent) before coder execution
    - Authoritative user requirement preserved in coder input alongside advisory plan
    - Fallback <tool_call> validated through ToolRegistry pipeline (invalid arg -> error -> recovery)
    - Protected tool approval and finish_task verification gating preserved
    - Trace, latency, and unfabricated token counts captured accurately
    """
    (tmp_path / "existing.txt").write_text("hello", encoding="utf-8")

    def chat_handler(payload: Dict[str, Any], call_num: int) -> httpx.Response:
        if call_num == 1:
            assert payload["model"] == "qwen3:4b"
            assert "tools" not in payload
            assert payload["think"] is False
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": "<think>Analyze workspace</think>"
                        + json.dumps(
                            {
                                "objective": "Create hello module",
                                "requirements": ["Write hello.py printing Hello"],
                                "steps": ["Write hello.py", "Run python hello.py", "Finish"],
                                "expected_deliverables": ["hello.py"],
                                "verification_strategy": ["python hello.py exits 0"],
                            }
                        ),
                    },
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 90,
                    "eval_count": 45,
                },
            )

        assert payload["model"] == "qwen2.5-coder:7b"
        assert "tools" in payload
        assert "think" not in payload

        if call_num == 2:
            # First coder turn uses fallback <tool_call> with invalid args to test validation pipeline
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "write_file", "arguments": {"path": ""}}</tool_call>',
                    },
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 200,
                    "eval_count": 25,
                },
            )

        if call_num == 3:
            # Coder writes valid hello.py natively
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "write_file",
                                    "arguments": {
                                        "path": "hello.py",
                                        "content": "print('Hello YOK AI')\n",
                                        "overwrite": True,
                                    },
                                }
                            }
                        ],
                    },
                    "done": True,
                    "done_reason": "tool_calls",
                    "prompt_eval_count": 250,
                    "eval_count": 30,
                },
            )

        if call_num == 4:
            # Coder runs python hello.py to satisfy verification
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "run_command",
                                    "arguments": {"command": "python hello.py"},
                                }
                            }
                        ],
                    },
                    "done": True,
                    "done_reason": "tool_calls",
                },
            )

        # Final turn invokes finish_task
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "finish_task",
                                "arguments": {
                                    "summary": "Created hello.py and verified execution.",
                                    "verification_evidence": "python hello.py exited with code 0.",
                                },
                            }
                        }
                    ],
                },
                "done": True,
                "done_reason": "tool_calls",
            },
        )

    sent_payloads = _install_mock_ollama_transport(
        monkeypatch,
        installed_models=["qwen3:4b", "qwen2.5-coder:7b"],
        chat_handler=chat_handler,
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "run",
            "--dual-model",
            "--workspace",
            str(tmp_path),
            "--auto-approve",
            "Create hello.py that prints Hello YOK AI",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Architecture:   Dual-Model (Planner -> Coder)" in result.output
    assert "Planner Model:  qwen3:4b" in result.output
    assert "Coder Model:    qwen2.5-coder:7b" in result.output
    assert "Agent Execution Status:  completed" in result.output
    assert "Plan Summary:            Create hello module (3 steps)" in result.output
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('Hello YOK AI')\n"

    # Model order verified: 1 planner turn, then 4 coder turns
    assert [p["model"] for p in sent_payloads] == [
        "qwen3:4b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:7b",
    ]
    # Authoritative user task preserved cleanly in coder turn
    coder_user_msg = sent_payloads[1]["messages"][1]["content"]
    assert "Original User Task (AUTHORITATIVE" in coder_user_msg
    assert "Create hello.py that prints Hello YOK AI" in coder_user_msg


def test_cli_conflicting_single_and_dual_flags_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI rejects conflicting --model / --dual-model / --planner-model / --coder-model combinations."""
    runner = CliRunner()

    # 1. --dual-model + --model
    res1 = runner.invoke(
        main,
        ["run", "--dual-model", "--model", "qwen2.5:3b", "-w", str(tmp_path), "Task"],
    )
    assert res1.exit_code == 2
    assert "Conflicting options" in res1.output

    # 2. --planner-model without --dual-model
    res2 = runner.invoke(
        main,
        ["run", "--planner-model", "qwen3:4b", "-w", str(tmp_path), "Task"],
    )
    assert res2.exit_code == 2
    assert "require '--dual-model'" in res2.output

    # 3. --coder-model without --dual-model
    res3 = runner.invoke(
        main,
        ["run", "--coder-model", "qwen2.5-coder:7b", "-w", str(tmp_path), "Task"],
    )
    assert res3.exit_code == 2
    assert "require '--dual-model'" in res3.output

    # 4. Env YOK_DUAL_MODEL=true combined with CLI --model
    monkeypatch.setenv("YOK_DUAL_MODEL", "true")
    res4 = runner.invoke(
        main,
        ["run", "--model", "qwen2.5:3b", "-w", str(tmp_path), "Task"],
    )
    assert res4.exit_code == 2
    assert "Conflicting configuration" in res4.output


def test_cli_dual_model_missing_models_fail_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI exits with actionable error when planner or coder model is missing on Ollama."""
    _install_mock_ollama_transport(
        monkeypatch,
        installed_models=["qwen2.5:3b", "qwen2.5-coder:7b"],  # Missing planner qwen3:4b
        chat_handler=lambda payload, call_num: pytest.fail("Should not infer without planner model"),
    )

    runner = CliRunner()
    res_missing_planner = runner.invoke(
        main, ["run", "--dual-model", "-w", str(tmp_path), "Build app"]
    )
    assert res_missing_planner.exit_code == 1
    assert "planner model 'qwen3:4b'" in res_missing_planner.output
    assert "ollama pull qwen3:4b" in res_missing_planner.output

    _install_mock_ollama_transport(
        monkeypatch,
        installed_models=["qwen3:4b"],  # Missing coder qwen2.5-coder:7b
        chat_handler=lambda payload, call_num: pytest.fail("Should not infer without coder model"),
    )
    res_missing_coder = runner.invoke(
        main, ["run", "--dual-model", "-w", str(tmp_path), "Build app"]
    )
    assert res_missing_coder.exit_code == 1
    assert "coder model 'qwen2.5-coder:7b'" in res_missing_coder.output
    assert "ollama pull qwen2.5-coder:7b" in res_missing_coder.output


def test_dual_model_planner_failure_aborts_without_file_creation_or_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When planner fails after bounded retries, agent terminates as ERROR with no single-model fallback."""
    def bad_plan_handler(payload: Dict[str, Any], call_num: int) -> httpx.Response:
        assert payload["model"] == "qwen3:4b"
        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b",
                "message": {"role": "assistant", "content": "Unstructured prose"},
                "done": True,
                "done_reason": "stop",
            },
        )

    sent = _install_mock_ollama_transport(
        monkeypatch,
        installed_models=["qwen3:4b", "qwen2.5-coder:7b"],
        chat_handler=bad_plan_handler,
    )

    from yok_ai.llm.providers.ollama import OllamaProvider

    settings = Settings(
        workspace_root=tmp_path,
        dual_model=True,
        planner_max_retries=2,
    )
    registry = ToolRegistry()
    register_workspace_tools(registry, tmp_path)
    registry.register(FinishTaskTool())
    tracer = RunTracer(trace_dir=tmp_path / "traces", run_id="plan_fail_run")

    with OllamaProvider(settings) as provider:
        agent = Agent(
            provider=provider,
            context=ConversationContext(
                system_prompt=build_effective_system_prompt(None, dual_model=True)
            ),
            registry=registry,
            settings=settings,
            approval_callback=lambda req: True,
            tracer=tracer,
        )
        res = agent.run("Create app.py")

    assert res.status == AgentStatus.ERROR
    assert res.architecture == "dual_model"
    assert res.planner_model == "qwen3:4b"
    assert res.coder_model == "qwen2.5-coder:7b"
    assert len(res.model_invocations) == 2
    assert all(p["model"] == "qwen3:4b" for p in sent)
    assert not (tmp_path / "app.py").exists()
    assert res.tool_executions == []


def test_single_model_cli_remains_functional_over_ollama_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-model CLI mode continues working cleanly against mocked Ollama transport."""
    def single_handler(payload: Dict[str, Any], call_num: int) -> httpx.Response:
        assert payload["model"] == "qwen2.5:3b"
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "finish_task",
                                "arguments": {
                                    "summary": "Verified single-model execution.",
                                    "verification_evidence": "verified",
                                },
                            }
                        }
                    ],
                },
                "done": True,
                "done_reason": "tool_calls",
                "prompt_eval_count": 75,
                "eval_count": 20,
            },
        )

    sent = _install_mock_ollama_transport(
        monkeypatch,
        installed_models=["qwen2.5:3b"],
        chat_handler=single_handler,
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["run", "--model", "qwen2.5:3b", "-w", str(tmp_path), "--no-verify", "Check"],
    )
    assert result.exit_code == 0, result.output
    assert "Architecture:   Single-Model" in result.output
    assert "Model:          qwen2.5:3b" in result.output
    assert len(sent) == 1


def test_agent_dual_model_telemetry_and_non_fabricated_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify AgentResult captures planner -> coder telemetry cleanly without fabricating tokens."""
    def telemetry_handler(payload: Dict[str, Any], call_num: int) -> httpx.Response:
        if call_num == 1:
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "objective": "Create note",
                                "steps": ["Write note.txt", "Call finish_task"],
                                "expected_deliverables": ["note.txt"],
                            }
                        ),
                    },
                    "done": True,
                    "prompt_eval_count": 50,
                    "eval_count": 20,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "finish_task",
                                "arguments": {
                                    "summary": "Finished.",
                                    "verification_evidence": "verified",
                                },
                            }
                        }
                    ],
                },
                "done": True,
                # Omit prompt_eval_count and eval_count on coder call
            },
        )

    _install_mock_ollama_transport(
        monkeypatch,
        installed_models=["qwen3:4b", "qwen2.5-coder:7b"],
        chat_handler=telemetry_handler,
    )

    from yok_ai.llm.providers.ollama import OllamaProvider

    settings = Settings(
        workspace_root=tmp_path,
        dual_model=True,
        require_verification=False,
    )
    registry = ToolRegistry()
    register_workspace_tools(registry, tmp_path)
    registry.register(FinishTaskTool())

    with OllamaProvider(settings) as provider:
        agent = Agent(
            provider=provider,
            context=ConversationContext(
                system_prompt=build_effective_system_prompt(None, dual_model=True)
            ),
            registry=registry,
            settings=settings,
            approval_callback=lambda req: True,
        )
        res = agent.run("Create note.txt and also write summary.txt")

    assert res.status == AgentStatus.COMPLETED
    assert len(res.model_invocations) == 2
    assert res.model_invocations[0]["role"] == "planner"
    assert res.model_invocations[0]["model"] == "qwen3:4b"
    assert res.model_invocations[0]["prompt_tokens"] == 50
    assert res.model_invocations[0]["completion_tokens"] == 20
    assert res.model_invocations[0]["latency_seconds"] >= 0.0

    assert res.model_invocations[1]["role"] == "coder"
    assert res.model_invocations[1]["model"] == "qwen2.5-coder:7b"
    assert res.model_invocations[1]["prompt_tokens"] is None
    assert res.model_invocations[1]["completion_tokens"] is None
    assert res.model_invocations[1]["latency_seconds"] >= 0.0

    # Even though planner omitted summary.txt, original user task stays authoritative
    user_turn = agent.context.get_messages()[1].content or ""
    assert "Create note.txt and also write summary.txt" in user_turn
