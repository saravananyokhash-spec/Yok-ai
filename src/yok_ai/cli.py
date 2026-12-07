"""Root CLI interface and command definitions for YOK AI."""

import inspect
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import click

from yok_ai import __version__
from yok_ai.agent.chat import ChatSession
from yok_ai.agent.checkpoint import CheckpointManager, TaskCheckpoint
from yok_ai.agent.context import ConversationContext
from yok_ai.agent.controller import (
    Agent,
    AgentResult,
    AgentStatus,
    ToolApprovalRequest,
)
from yok_ai.agent.prompts import (
    DEFAULT_CODING_AGENT_SYSTEM_PROMPT,
    build_effective_system_prompt,
)

__all__ = [
    "DEFAULT_CODING_AGENT_SYSTEM_PROMPT",
    "_build_effective_system_prompt",
    "_display_run_banner",
    "_format_agent_result",
    "_prompt_tool_approval",
    "chat_command",
    "main",
    "metrics_command",
    "metrics_compare_command",
    "metrics_list_command",
    "metrics_show_command",
    "run_command",
]
from yok_ai.agent.tracer import RunTracer
from yok_ai.config import Settings, load_settings
from yok_ai.exceptions import TelemetryError, YokAIError
from yok_ai.llm.factory import create_provider
from yok_ai.llm.providers import OllamaProvider, register_builtin_providers
from yok_ai.llm.router import ModelRoleRouter
from yok_ai.metrics import (
    RunMetrics,
    TraceVerbosity,
    compare_runs,
    format_cli_metrics_summary,
    format_comparison_report,
    format_metrics_list_table,
    list_stored_metrics,
    load_run_metrics,
    redact_payload,
    redact_text,
    save_redacted_json,
    validate_metrics_export_path,
)
from yok_ai.tools.policy import ApprovalPolicy
from yok_ai.tools.registry import ToolRegistry
from yok_ai.tools.security import WorkspacePathValidator
from yok_ai.tools.workspace import register_workspace_tools


@click.group(invoke_without_command=False)
@click.version_option(version=__version__, prog_name="YOK AI")
def main() -> None:
    """YOK AI - An autonomous, native Python AI coding agent."""


@main.command("chat")
@click.option(
    "-m",
    "--model",
    default=None,
    help="Override the configured LLM model name (e.g. 'qwen2.5:3b').",
)
@click.option(
    "-s",
    "--system-prompt",
    default=None,
    help="Override default system instructions for the session.",
)
@click.option(
    "--base-url",
    default=None,
    help="Override Ollama API base URL (e.g. 'http://localhost:11434').",
)
def chat_command(
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
    base_url: Optional[str] = None,
) -> None:
    """Start an interactive conversational chat session."""
    register_builtin_providers()

    overrides: Dict[str, Any] = {}
    if model is not None:
        overrides["model_name"] = model
    if base_url is not None:
        overrides["ollama_base_url"] = base_url

    try:
        settings = load_settings(**overrides)
        provider = create_provider(settings)
        with provider:
            context = ConversationContext(system_prompt=system_prompt)
            session = ChatSession(
                provider=provider,
                settings=settings,
                context=context,
            )
            session.run()
    except YokAIError as err:
        raise click.ClickException(str(err))


def _build_effective_system_prompt(
    custom_prompt: Optional[str],
    enable_finish_tool: bool = True,
    dual_model: bool = False,
) -> str:
    """Backward-compatible wrapper delegating to agent.prompts.build_effective_system_prompt."""
    return build_effective_system_prompt(
        custom_prompt=custom_prompt,
        enable_finish_tool=enable_finish_tool,
        dual_model=dual_model,
    )


def _prompt_tool_approval(req: ToolApprovalRequest) -> bool:
    """Prompt user interactively to authorize a protected tool execution.

    Contract:
    - User enters 'y' or 'yes': returns True (approved).
    - User enters 'n', 'no', or empty input: returns False (denied).
    - User presses Ctrl+C (KeyboardInterrupt): propagates KeyboardInterrupt
      so the Agent's cancellation handler can cancel the entire run.
    - EOF / stream closed: catches EOFError and returns False (fails closed).
    """
    click.echo(f"\n[Step {req.step}] Protected Tool Request: {req.tool_name}")
    click.echo("Arguments:")
    for key, value in req.arguments.items():
        val_str = str(value)
        if "\n" in val_str or len(val_str) > 80:
            click.echo(f"  {key}:")
            for line in val_str.splitlines()[:5]:
                click.echo(f"    {line}")
            if len(val_str.splitlines()) > 5:
                click.echo("    ...")
        else:
            click.echo(f"  {key}: {val_str}")

    while True:
        try:
            choice = input("Allow execution? [y/N]: ").strip().lower()
        except KeyboardInterrupt:
            click.echo("\n[Cancellation requested by user]")
            raise
        except EOFError:
            click.echo("\n[Input stream closed; execution denied]")
            return False

        if choice in ("y", "yes"):
            click.echo(f"[Step {req.step}] Approved: {req.tool_name}")
            return True
        elif choice in ("n", "no", ""):
            click.echo(f"[Step {req.step}] Denied: {req.tool_name}")
            return False
        else:
            click.echo("Please enter 'y' for yes or 'n' for no.")


def _display_run_banner(
    settings: Settings,
    task: str,
    auto_approve: bool,
    workspace_root: Path,
    resumed_checkpoint: Optional[TaskCheckpoint] = None,
) -> None:
    """Display startup banner, architecture, active models, limits, and security disclosures."""
    click.echo("============================================================")
    click.echo(f"{settings.app_name} - Autonomous Agent Task")
    click.echo("============================================================")
    click.echo(f"Task:           {redact_text(task)}")
    if resumed_checkpoint is not None:
        click.echo(
            f"Resume Mode:    ENABLED (run_id={resumed_checkpoint.run_id}, "
            f"step={resumed_checkpoint.current_step}/{settings.max_agent_steps})"
        )
    if settings.dual_model:
        click.echo("Architecture:   Dual-Model (Planner -> Coder)")
        click.echo(f"Planner Model:  {settings.planner_model}")
        click.echo(f"Coder Model:    {settings.coder_model}")
        click.echo(f"Endpoint:       {settings.ollama_base_url}")
    else:
        click.echo("Architecture:   Single-Model")
        click.echo(f"Model:          {settings.model_name} ({settings.ollama_base_url})")
    click.echo(f"Workspace:      {workspace_root}")
    click.echo(f"Max Steps:      {settings.max_agent_steps}")
    click.echo(
        f"Verification:   {'ENABLED (--verify)' if settings.require_verification else 'DISABLED (--no-verify)'}"
    )
    click.echo(
        f"Syntax Checks:  {'ENABLED' if settings.enable_syntax_validation else 'DISABLED'}"
    )
    click.echo(
        f"Telemetry:      Metrics={'ENABLED' if settings.enable_metrics else 'DISABLED'}, "
        f"Trace={settings.trace_level}"
    )
    if auto_approve:
        click.echo("Auto-Approve:   ENABLED")
        click.echo(
            "WARNING: Protected tools (directory creation, file writes, and shell execution) are\n"
            "         automatically approved. Shell commands run with host privileges without sandboxing.\n"
            "         Non-bypassable DENY policy rules remain enforced."
        )
    else:
        click.echo("Auto-Approve:   DISABLED (Protected tools require confirmation)")
        click.echo(
            "Security Scope: Host shell execution with application-level workspace path restrictions (not OS-sandboxed).\n"
            "                Non-bypassable DENY policy rules remain enforced."
        )
    click.echo("============================================================\n")


def _format_agent_result(
    result: AgentResult,
    *,
    detailed_metrics: bool = False,
) -> None:
    """Format and display structured execution results and tool audit records."""
    click.echo("------------------------------------------------------------")
    click.echo("Execution Summary")
    click.echo("------------------------------------------------------------")
    click.echo(f"Task:                    {redact_text(result.task)}")
    click.echo(f"Architecture:            {result.architecture}")
    if result.planner_model:
        click.echo(f"Planner Model:           {result.planner_model}")
    if result.coder_model:
        label = "Coder Model" if result.architecture == "dual_model" else "Model"
        click.echo(f"{label + ':':25s}{result.coder_model}")
    click.echo(f"Agent Execution Status:  {result.status.value}")
    if result.status == AgentStatus.COMPLETED:
        click.echo("Execution Loop:          Finished (assistant returned terminal response)")
    elif result.status == AgentStatus.BLOCKED:
        click.echo("Execution Loop:          Blocked (awaiting authorization or halted by security policy)")
    elif result.status == AgentStatus.INTERRUPTED:
        click.echo("Execution Loop:          Interrupted at safe transaction boundary")
    elif result.status == AgentStatus.INCOMPLETE:
        click.echo("Execution Loop:          Incomplete (task unfinished or terminated prematurely)")
    elif result.status == AgentStatus.STALLED:
        click.echo("Execution Loop:          Stalled (stagnation intervention budget exhausted)")
    if result.completion_outcome:
        click.echo(f"Completion Outcome:      {result.completion_outcome}")
    click.echo(f"Steps Executed:          {result.steps_executed}")
    if result.recovery_attempts > 0:
        click.echo(f"Recovery Attempts:       {result.recovery_attempts}")
    if result.stagnation_type:
        click.echo(f"Stagnation Class:        {result.stagnation_type}")
    if result.detected_technology:
        click.echo(f"Detected Technology:     {result.detected_technology}")
    if result.verification_mode:
        mode_desc = "--verify (enabled)" if result.verification_mode == "verify" else "--no-verify (disabled)"
        click.echo(f"Verification Mode:       {mode_desc}")
    if result.verification_scope:
        click.echo(f"Verification Scope:      {result.verification_scope}")
    if result.verification_counts:
        counts = result.verification_counts
        click.echo(f"Required Checks:         {counts.get('required', 0)}")
        click.echo(f"Executed Checks:         {counts.get('executed', 0)}")
        click.echo(f"Passed Checks:           {counts.get('passed', 0)}")
        click.echo(f"Failed Checks:           {counts.get('failed', 0)}")
        click.echo(f"Skipped/Unavailable:     {counts.get('skipped_or_unavailable', 0)}")
        click.echo(f"Stale Evidence Count:    {counts.get('stale', 0)}")
    if result.overall_verification_status:
        click.echo(f"Overall Verification:    {result.overall_verification_status}")
    if result.completion_requested:
        click.echo("Completion Requested:    Yes")
        click.echo(f"Completion Accepted:     {'Yes' if result.completion_accepted else 'No'}")
    click.echo(f"Independently Verified:  {'Yes' if result.verified else 'No'}")
    if result.checkpoint_path:
        click.echo(f"Checkpoint Path:         {result.checkpoint_path}")
    if result.checkpoint_path or result.is_resumable:
        click.echo(f"Resumable Status:        {'Yes' if result.is_resumable else 'No'}")
    if result.is_resumable and result.resume_command:
        click.echo(f"Resume Command:          {result.resume_command}")
    if result.plan:
        objective = result.plan.get("objective", "")
        plan_steps = len(result.plan.get("steps", []) or [])
        click.echo(f"Plan Summary:            {objective} ({plan_steps} steps)")
    if result.model_invocations:
        click.echo(f"Model Calls Recorded:    {len(result.model_invocations)}")

    if result.tool_executions:
        click.echo("\nTool Executions:")
        for rec in result.tool_executions:
            if rec.approved is True:
                app_str = "Approved"
            elif rec.approved is False:
                app_str = "Denied"
            else:
                app_str = "N/A"

            if not rec.execution_started:
                exec_str = "Never started"
            elif rec.execution_started and not rec.executed:
                exec_str = "Started but interrupted"
            elif rec.executed:
                if rec.is_error is False:
                    exec_str = "Completed successfully"
                elif rec.is_error is True:
                    exec_str = "Completed with error"
                else:
                    exec_str = "Completed (unknown outcome)"
            else:
                exec_str = "Unknown"

            click.echo(
                f"  [Step {rec.step}] {rec.tool_name} "
                f"(Approval: {app_str}, State: {exec_str})"
            )
            if rec.is_error and rec.output:
                safe_out = redact_text(rec.output)
                first_line = safe_out.strip().splitlines()[0] if safe_out.strip() else ""
                if len(first_line) > 80:
                    first_line = first_line[:77] + "..."
                click.echo(f"    Detail: {first_line}")
    else:
        click.echo("Tool Executions: (none)")

    if result.error_message:
        click.echo(f"\nError Details:           {redact_text(result.error_message)}")

    if result.final_response:
        click.echo(f"\nFinal Response:\n{redact_text(result.final_response)}")

    if result.status == AgentStatus.COMPLETED:
        if any(rec.is_error is True for rec in result.tool_executions):
            click.echo("\nWARNING: One or more tool executions failed during this task run.")
            click.echo(
                "Review the execution history to determine whether those failures were recovered "
                "before relying on task completion claims."
            )

        if result.verified:
            click.echo("\n[Verification Scope Notice]")
            click.echo(
                f"Independent verification passed within reported scope "
                f"({result.verification_scope or 'verified'}; overall={result.overall_verification_status})."
            )
            click.echo(
                "Review executed checks above; runtime behaviors outside checked scope are not implied."
            )
        else:
            click.echo("\n[Task Verification Notice]")
            click.echo(
                "The framework does not independently verify task requirements.\n"
                "Users should review tool execution records and the final response before relying on completion claims."
            )

    if result.metrics is not None:
        try:
            metrics_obj = RunMetrics.model_validate(result.metrics)
            click.echo(
                "\n"
                + format_cli_metrics_summary(
                    metrics_obj,
                    detailed=detailed_metrics,
                    metrics_export_path=result.metrics_path,
                    trace_path=result.trace_path,
                )
            )
        except Exception:
            pass

    click.echo("------------------------------------------------------------\n")


@main.command("run")
@click.argument("task", required=False, default=None)
@click.option(
    "-w",
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Target workspace root directory for tool operations (defaults to current working directory).",
)
@click.option(
    "-m",
    "--model",
    default=None,
    help="Override single-model LLM name (e.g. 'qwen2.5:3b'). Conflicts with --dual-model.",
)
@click.option(
    "--dual-model",
    is_flag=True,
    default=False,
    help="Enable dual-model orchestration (TaskPlanner -> Coder ReAct loop).",
)
@click.option(
    "--planner-model",
    default=None,
    help="Override planner model name in dual-model mode (default: 'qwen3:4b').",
)
@click.option(
    "--coder-model",
    default=None,
    help="Override coder model name in dual-model mode (default: 'qwen2.5-coder:7b').",
)
@click.option(
    "--base-url",
    default=None,
    help="Override Ollama API base URL (e.g. 'http://localhost:11434').",
)
@click.option(
    "--max-steps",
    type=int,
    default=None,
    help="Override maximum ReAct reasoning steps before halting (defaults to 10).",
)
@click.option(
    "-y",
    "--yes",
    "--auto-approve",
    "auto_approve",
    is_flag=True,
    default=False,
    help=(
        "Automatically approve protected tool executions (directory creation via create_directory, "
        "file modifications via write_file, and arbitrary shell execution via run_command) "
        "without interactive confirmation. "
        "WARNING: Shell commands execute with current user permissions without container sandboxing."
    ),
)
@click.option(
    "-s",
    "--system-prompt",
    default=None,
    help="Additional system instructions to compose with the default coding agent prompt.",
)
@click.option(
    "--require-finish",
    "require_finish",
    flag_value=True,
    default=None,
    help="Require explicit finish_task tool invocation to complete the task.",
)
@click.option(
    "--no-require-finish",
    "require_finish",
    flag_value=False,
    help="Disable explicit finish_task completion mode.",
)
@click.option(
    "--verify",
    "verify",
    flag_value=True,
    default=None,
    help="Require test/execution verification command execution before task completion.",
)
@click.option(
    "--no-verify",
    "verify",
    flag_value=False,
    help="Disable verification command requirement.",
)
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help="Resume execution from <workspace>/.yok_ai/checkpoint.json without re-entering TASK.",
)
@click.option(
    "--extend-budget",
    "allow_budget_extension",
    is_flag=True,
    default=False,
    help="Explicitly permit extending step/recovery budgets when resuming a stopped checkpoint.",
)
@click.option(
    "--extra-retries",
    "additional_interventions",
    type=int,
    default=0,
    help="Additional stagnation interventions permitted on resume with --extend-budget.",
)
@click.option(
    "--metrics/--no-metrics",
    "enable_metrics",
    default=None,
    help="Enable or disable RunMetrics collection, reporting, and metrics export (default: enabled).",
)
@click.option(
    "--metrics-json",
    "metrics_json",
    type=click.Path(path_type=Path),
    default=None,
    help="Export redacted RunMetrics JSON explicitly to a target file path.",
)
@click.option(
    "--overwrite-metrics",
    "overwrite_metrics",
    is_flag=True,
    default=False,
    help="Allow overwriting an existing file specified via '--metrics-json'.",
)
@click.option(
    "--metrics-detail",
    "metrics_detail",
    is_flag=True,
    default=False,
    help="Render detailed per-role, per-tool, verification, and episode metrics in CLI output.",
)
@click.option(
    "--trace-level",
    "trace_level",
    type=click.Choice(["off", "metadata", "debug-redacted"], case_sensitive=False),
    metavar="LEVEL",
    default=None,
    help="Set execution trace verbosity: off, metadata (default), or debug-redacted.",
)
def run_command(
    task: Optional[str] = None,
    workspace: Optional[Path] = None,
    model: Optional[str] = None,
    dual_model: bool = False,
    planner_model: Optional[str] = None,
    coder_model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_steps: Optional[int] = None,
    auto_approve: bool = False,
    system_prompt: Optional[str] = None,
    require_finish: Optional[bool] = None,
    verify: Optional[bool] = None,
    resume: bool = False,
    allow_budget_extension: bool = False,
    additional_interventions: int = 0,
    enable_metrics: Optional[bool] = None,
    metrics_json: Optional[Path] = None,
    overwrite_metrics: bool = False,
    metrics_detail: bool = False,
    trace_level: Optional[str] = None,
) -> None:
    """Execute an autonomous task in the workspace using the ReAct agent."""
    if max_steps is not None and max_steps <= 0:
        raise click.BadParameter(
            f"max_steps must be greater than 0, got {max_steps}.",
            param_hint="--max-steps",
        )
    if additional_interventions < 0:
        raise click.BadParameter(
            f"additional_interventions must be >= 0, got {additional_interventions}.",
            param_hint="--extra-retries",
        )
    if additional_interventions > 0 and not allow_budget_extension:
        raise click.UsageError(
            "Option '--extra-retries' requires '--extend-budget'."
        )

    if dual_model and model is not None:
        raise click.UsageError(
            "Conflicting options: '--model' (single-model override) cannot be combined with "
            "'--dual-model'. Use '--planner-model' and '--coder-model' in dual-model mode."
        )

    if enable_metrics is False and metrics_json is not None:
        raise click.UsageError(
            "Conflicting options: '--no-metrics' cannot be combined with '--metrics-json'."
        )

    if metrics_json is not None:
        try:
            validate_metrics_export_path(metrics_json, overwrite=overwrite_metrics)
        except TelemetryError as err:
            raise click.ClickException(str(err))

    if resume:
        if task is not None and task.strip():
            raise click.UsageError(
                "Positional argument 'TASK' cannot be combined with '--resume'. "
                "The authoritative task is restored directly from checkpoint."
            )
    elif task is None or not task.strip():
        raise click.UsageError("Missing argument 'TASK'.")

    resumed_checkpoint: Optional[TaskCheckpoint] = None
    try:
        register_builtin_providers()

        overrides: Dict[str, Any] = {}
        if workspace is not None:
            overrides["workspace_root"] = Path(workspace).resolve()
        if base_url is not None:
            overrides["ollama_base_url"] = base_url
        if enable_metrics is not None:
            overrides["enable_metrics"] = enable_metrics
        if trace_level is not None:
            overrides["trace_level"] = trace_level

        if resume:
            pre_settings = load_settings(**overrides)
            ws_for_resume = (
                pre_settings.workspace_root
                if pre_settings.workspace_root is not None
                else Path.cwd().resolve()
            )
            ckpt_mgr = CheckpointManager(
                ws_for_resume,
                checkpoint_dir=pre_settings.checkpoint_dir,
                max_bytes=pre_settings.max_checkpoint_bytes,
            )
            loaded_ckpt = ckpt_mgr.load_checkpoint()
            ext_interventions = (
                additional_interventions
                if additional_interventions > 0
                else (1 if allow_budget_extension else 0)
            )
            resumed_checkpoint = ckpt_mgr.validate_for_resume(
                loaded_ckpt,
                requested_dual_model=True if dual_model else None,
                requested_model=model,
                requested_planner_model=planner_model,
                requested_coder_model=coder_model,
                requested_max_steps=max_steps,
                allow_budget_extension=allow_budget_extension,
                additional_interventions=ext_interventions,
            )
            authoritative_task = resumed_checkpoint.original_task

            # Restore exact saved models and non-secret runtime settings without silent drift
            overrides["workspace_root"] = Path(resumed_checkpoint.workspace_root).resolve()
            overrides["dual_model"] = resumed_checkpoint.architecture == "dual_model"
            overrides["model_name"] = resumed_checkpoint.model_name
            if resumed_checkpoint.planner_model is not None:
                overrides["planner_model"] = resumed_checkpoint.planner_model
            if resumed_checkpoint.coder_model is not None:
                overrides["coder_model"] = resumed_checkpoint.coder_model
            if base_url is None:
                overrides["ollama_base_url"] = resumed_checkpoint.provider_config.ollama_base_url
            overrides["llm_provider"] = resumed_checkpoint.provider_config.llm_provider
            overrides["request_timeout"] = resumed_checkpoint.provider_config.request_timeout
            overrides["num_ctx"] = resumed_checkpoint.provider_config.num_ctx
            overrides["temperature"] = resumed_checkpoint.provider_config.temperature
            overrides["max_tokens"] = resumed_checkpoint.provider_config.max_tokens
            overrides["shell_timeout"] = resumed_checkpoint.execution_config.shell_timeout
            overrides["enable_finish_tool"] = (
                require_finish
                if require_finish is not None
                else resumed_checkpoint.execution_config.enable_finish_tool
            )
            overrides["require_verification"] = (
                verify
                if verify is not None
                else resumed_checkpoint.execution_config.require_verification
            )
            overrides["max_agent_steps"] = (
                max_steps
                if (max_steps is not None and allow_budget_extension)
                else resumed_checkpoint.execution_config.max_agent_steps
            )
            settings = load_settings(**overrides)
        else:
            assert task is not None
            authoritative_task = task
            if model is not None:
                overrides["model_name"] = model
            if dual_model:
                overrides["dual_model"] = True
            if planner_model is not None:
                overrides["planner_model"] = planner_model
            if coder_model is not None:
                overrides["coder_model"] = coder_model
            if max_steps is not None:
                overrides["max_agent_steps"] = max_steps
            if require_finish is not None:
                overrides["enable_finish_tool"] = require_finish
            if verify is not None:
                overrides["require_verification"] = verify

            settings = load_settings(**overrides)

            if (planner_model is not None or coder_model is not None) and not settings.dual_model:
                raise click.UsageError(
                    "Conflicting options: '--planner-model' and '--coder-model' require "
                    "'--dual-model' (or dual_model enabled in configuration)."
                )
            if model is not None and settings.dual_model:
                raise click.UsageError(
                    "Conflicting configuration: '--model' (single-model override) conflicts with "
                    "enabled dual-model configuration."
                )

        validator = WorkspacePathValidator(settings.workspace_root)
        policy = ApprovalPolicy()
        registry = ToolRegistry()
        register_workspace_tools(
            registry=registry,
            workspace_root=validator.workspace_root,
            shell_timeout=settings.shell_timeout,
            include_validator=True,
            enable_syntax_validation=settings.enable_syntax_validation,
            syntax_validation_timeout=settings.syntax_validation_timeout,
            max_search_results=settings.max_search_results,
            policy=policy,
        )
        if settings.enable_finish_tool:
            from yok_ai.tools.finish import FinishTaskTool

            registry.register(FinishTaskTool())

        approval_cb = (lambda req: True) if auto_approve else _prompt_tool_approval
        _display_run_banner(
            settings=settings,
            task=authoritative_task,
            auto_approve=auto_approve,
            workspace_root=validator.workspace_root,
            resumed_checkpoint=resumed_checkpoint,
        )

        effective_system_prompt = _build_effective_system_prompt(
            system_prompt,
            enable_finish_tool=settings.enable_finish_tool,
            dual_model=settings.dual_model,
        )
        provider = create_provider(settings)
        tracer = RunTracer(
            trace_dir=Path(settings.trace_dir),
            verbosity=TraceVerbosity(settings.trace_level),
            max_bytes=settings.max_trace_bytes,
            max_text_chars=settings.max_trace_text_chars,
            max_output_chars=settings.max_trace_output_chars,
            redact_secrets=settings.redact_telemetry,
        )
        with provider:
            router = ModelRoleRouter(provider, settings)
            should_preflight = bool(
                settings.dual_model
                or isinstance(provider, OllamaProvider)
                or "model_name" in inspect.signature(provider.check_health).parameters
            )
            if should_preflight:
                router.validate_models(dual_model=settings.dual_model)

            if resumed_checkpoint is not None and resumed_checkpoint.context is not None:
                context = ConversationContext.from_dict(resumed_checkpoint.context)
            else:
                context = ConversationContext(system_prompt=effective_system_prompt)

            metrics_dir_arg = Path(settings.metrics_dir) if settings.enable_metrics else None
            agent = Agent(
                provider=provider,
                context=context,
                registry=registry,
                settings=settings,
                approval_callback=approval_cb,
                tracer=tracer,
                require_verification=settings.require_verification,
                router=router,
                validate_models_before_run=False,
                approval_policy=policy,
                auto_approve=auto_approve,
                enable_metrics=settings.enable_metrics,
                metrics_dir=metrics_dir_arg,
                metrics_json_path=metrics_json,
                metrics_overwrite=overwrite_metrics,
            )
            if resumed_checkpoint is not None:
                ext_cnt = (
                    additional_interventions
                    if additional_interventions > 0
                    else (1 if allow_budget_extension else 0)
                )
                result = agent.run(
                    resume_checkpoint=resumed_checkpoint,
                    allow_budget_extension=allow_budget_extension,
                    additional_interventions=ext_cnt,
                )
            else:
                result = agent.run(authoritative_task)

    except KeyboardInterrupt:
        click.echo("\nExecution interrupted by user.")
        sys.exit(130)
    except YokAIError as err:
        raise click.ClickException(str(err))

    _format_agent_result(result, detailed_metrics=metrics_detail)

    if result.status == AgentStatus.COMPLETED:
        sys.exit(0)
    elif result.status == AgentStatus.MAX_STEPS_EXCEEDED:
        sys.exit(2)
    elif result.status in (AgentStatus.CANCELLED, AgentStatus.INTERRUPTED):
        sys.exit(130)
    elif result.status in (AgentStatus.BLOCKED, AgentStatus.STALLED, AgentStatus.INCOMPLETE):
        sys.exit(1)
    else:  # AgentStatus.ERROR
        sys.exit(1)


def _resolve_metrics_search_dirs(
    workspace: Optional[Path],
    metrics_dir: Optional[Path],
) -> List[Path]:
    """Resolve candidate RunMetrics storage directories in deterministic lookup order."""
    if metrics_dir is not None:
        return [Path(metrics_dir)]

    try:
        cfg_dir: Optional[Path] = load_settings().metrics_dir
    except YokAIError:
        cfg_dir = None

    candidates: List[Path] = []
    if workspace is not None:
        ws_resolved = Path(workspace).resolve()
        candidates.append(ws_resolved / ".yok_ai" / "metrics")
        candidates.append(ws_resolved / "traces" / "metrics")
    if cfg_dir is not None:
        candidates.append(Path(cfg_dir))
    candidates.append(Path("traces") / "metrics")
    candidates.append(Path(".yok_ai") / "metrics")

    unique: List[Path] = []
    seen: set[str] = set()
    for folder in candidates:
        key = str(folder)
        if key not in seen:
            seen.add(key)
            unique.append(folder)
    return unique


@main.group("metrics")
def metrics_command() -> None:
    """Inspect, list, and compare stored YOK AI run telemetry records."""


@metrics_command.command("list")
@click.option(
    "-w",
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional workspace path to include when searching metrics directories.",
)
@click.option(
    "--metrics-dir",
    "metrics_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Explicit metrics directory to inspect.",
)
@click.option(
    "--json",
    "json_out",
    is_flag=True,
    default=False,
    help="Emit stored metrics summaries as formatted JSON.",
)
@click.option(
    "--limit",
    type=int,
    default=25,
    help="Maximum number of most recent runs to display (default: 25).",
)
def metrics_list_command(
    workspace: Optional[Path] = None,
    metrics_dir: Optional[Path] = None,
    json_out: bool = False,
    limit: int = 25,
) -> None:
    """List recorded runs and summary telemetry across local storage directories."""
    if limit <= 0:
        raise click.BadParameter(f"limit must be > 0, got {limit}.", param_hint="--limit")
    try:
        search_dirs = _resolve_metrics_search_dirs(workspace, metrics_dir)
        runs = list_stored_metrics(search_dirs=search_dirs)[:limit]
    except YokAIError as err:
        raise click.ClickException(str(err))

    if json_out:
        payload = [redact_payload(m.model_dump(mode="json")) for m in runs]
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(format_metrics_list_table(runs))


@metrics_command.command("show")
@click.argument("run_id_or_path")
@click.option(
    "-w",
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional workspace path to include when resolving run IDs.",
)
@click.option(
    "--metrics-dir",
    "metrics_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Explicit metrics directory to search.",
)
@click.option(
    "--json",
    "json_out",
    is_flag=True,
    default=False,
    help="Emit full redacted RunMetrics JSON payload.",
)
@click.option(
    "--detail/--summary",
    "detailed",
    default=True,
    help="Show detailed breakdowns or compact summary (default: detailed).",
)
def metrics_show_command(
    run_id_or_path: str,
    workspace: Optional[Path] = None,
    metrics_dir: Optional[Path] = None,
    json_out: bool = False,
    detailed: bool = True,
) -> None:
    """Display telemetry metrics for a stored run ID or metrics JSON file."""
    try:
        search_dirs = _resolve_metrics_search_dirs(workspace, metrics_dir)
        metrics_obj = load_run_metrics(run_id_or_path, search_dirs=search_dirs)
    except YokAIError as err:
        raise click.ClickException(str(err))

    if json_out:
        click.echo(json.dumps(redact_payload(metrics_obj.model_dump(mode="json")), indent=2))
        return

    click.echo(format_cli_metrics_summary(metrics_obj, detailed=detailed))


@metrics_command.command("compare")
@click.argument("run_a")
@click.argument("run_b")
@click.option(
    "-w",
    "--workspace",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional workspace path to include when resolving run IDs.",
)
@click.option(
    "--metrics-dir",
    "metrics_dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Explicit metrics directory to search.",
)
@click.option(
    "--json",
    "json_out",
    is_flag=True,
    default=False,
    help="Emit structured RunComparisonReport JSON instead of human-readable report.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional file path to export redacted JSON comparison report safely.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Allow overwriting an existing '--output' comparison report file.",
)
def metrics_compare_command(
    run_a: str,
    run_b: str,
    workspace: Optional[Path] = None,
    metrics_dir: Optional[Path] = None,
    json_out: bool = False,
    output_path: Optional[Path] = None,
    overwrite: bool = False,
) -> None:
    """Compare two stored YOK AI runs (by run ID or JSON path) with validity warnings."""
    try:
        search_dirs = _resolve_metrics_search_dirs(workspace, metrics_dir)
        metrics_a = load_run_metrics(run_a, search_dirs=search_dirs)
        metrics_b = load_run_metrics(run_b, search_dirs=search_dirs)
        report = compare_runs(metrics_a, metrics_b)
        report_payload = redact_payload(report.model_dump(mode="json"))

        dest: Optional[Path] = None
        if output_path is not None:
            dest = save_redacted_json(report_payload, output_path, overwrite=overwrite)
    except YokAIError as err:
        raise click.ClickException(str(err))

    if json_out:
        click.echo(json.dumps(report_payload, indent=2))
        return

    click.echo(format_comparison_report(report))
    if dest is not None:
        click.echo(f"\nComparison report exported to: {dest}")
