"""Unit tests for the RunTracer raw interaction recorder."""

import json
from pathlib import Path

from yok_ai.agent.tracer import RunTracer


def test_tracer_lifecycle(tmp_path: Path) -> None:
    """Test that RunTracer creates trace file, records steps, and finalizes with status."""
    tracer = RunTracer(trace_dir=tmp_path, run_id="test_run_01")
    assert tracer.run_id == "test_run_01"

    # Start run
    tracer.start_run("Sample coding task")
    trace_file = tmp_path / "test_run_01.json"
    assert trace_file.exists()

    initial_data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert initial_data["task"] == "Sample coding task"
    assert initial_data["run_id"] == "test_run_01"
    assert len(initial_data["steps"]) == 0

    # Record step 1
    tracer.record_step(
        step=1,
        request_json={"messages": [{"role": "user", "content": "Sample task"}]},
        response_json={"message": {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "read_file"}}]}},
        prompt_eval_count=450,
        eval_count=35,
        parsed_tool_calls=[{"id": "c1", "function": {"name": "read_file", "arguments": {"path": "main.py"}}}],
        tool_results=[{"tool_call_id": "c1", "tool_name": "read_file", "output": "print('hello')", "is_error": False}],
    )

    data_step1 = json.loads(trace_file.read_text(encoding="utf-8"))
    assert len(data_step1["steps"]) == 1
    step1 = data_step1["steps"][0]
    assert step1["step"] == 1
    assert step1["prompt_eval_count"] == 450
    assert step1["eval_count"] == 35
    assert len(step1["parsed_tool_calls"]) == 1
    assert len(step1["tool_results"]) == 1

    # End run
    tracer.end_run(status="completed", final_response="Done with task.")
    final_data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert final_data["status"] == "completed"
    assert final_data["final_response"] == "Done with task."
    assert final_data["end_time"] is not None

