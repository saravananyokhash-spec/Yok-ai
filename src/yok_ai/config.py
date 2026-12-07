"""Centralized configuration management for YOK AI.

Utilizes Pydantic Settings v2 to load, validate, and manage application configuration
across explicit overrides (CLI/kwargs), YOK_* environment variables, .env files,
optional TOML/JSON configuration files, and built-in defaults.
"""

from contextvars import ContextVar
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from yok_ai.exceptions import ConfigurationError

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


_CONFIG_FILE_DATA: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "_yok_config_file_data", default=None
)

SUPPORTED_CONFIG_KEYS = {
    "app_name",
    "app_version",
    "llm_provider",
    "ollama_base_url",
    "model_name",
    "request_timeout",
    "max_agent_steps",
    "shell_timeout",
    "workspace_root",
    "num_ctx",
    "temperature",
    "max_tokens",
    "max_consecutive_text_replies",
    "max_finish_rejections",
    "max_tool_output_chars",
    "require_verification",
    "enable_finish_tool",
    "dual_model",
    "planner_model",
    "coder_model",
    "planner_temperature",
    "coder_temperature",
    "planner_max_tokens",
    "coder_max_tokens",
    "planner_timeout",
    "planner_max_retries",
    "planner_max_steps",
    "planner_thinking",
    "coder_thinking",
    "single_thinking",
    "model_thinking",
    "enable_syntax_validation",
    "syntax_validation_timeout",
    "max_search_results",
    "max_empty_response_retries",
    "max_truncated_response_retries",
    "max_malformed_response_retries",
    "max_stagnation_interventions",
    "max_total_recovery_attempts",
    "max_transient_provider_retries",
    "stagnation_window_size",
    "max_duplicate_actions",
    "max_noop_edits",
    "max_readonly_stagnation_calls",
    "enable_planner_replanning",
    "max_planner_replans",
    "verification_timeout",
    "enable_browser_verification",
    "max_fingerprint_files",
    "max_fingerprint_bytes",
    "checkpoint_dir",
    "enable_checkpointing",
    "max_checkpoint_bytes",
    "clear_checkpoint_on_complete",
    "archive_completed_checkpoints",
    "pause_on_missing_approval",
}


class _FileConfigSettingsSource(PydanticBaseSettingsSource):
    """Lowest-precedence non-default source reading validated file configuration data."""

    def get_field_value(
        self, field: Any, field_name: str
    ) -> Tuple[Any, str, bool]:
        data = _CONFIG_FILE_DATA.get() or {}
        return data.get(field_name), field_name, False

    def prepare_field_value(
        self, field_name: str, field: Any, value: Any, value_is_complex: bool
    ) -> Any:
        return value

    def __call__(self) -> Dict[str, Any]:
        data = _CONFIG_FILE_DATA.get()
        return dict(data) if data else {}


def _normalize_config_file_payload(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten structured TOML/JSON sections into Settings field keys with conflict checks."""
    if not isinstance(raw, dict):
        raise ConfigurationError("Configuration file root must be a table/object.")

    normalized: Dict[str, Any] = {}

    def _assign(key: str, value: Any) -> None:
        if key in normalized and normalized[key] != value:
            raise ConfigurationError(
                f"Contradictory configuration values specified for '{key}' "
                f"({normalized[key]!r} vs {value!r})."
            )
        normalized[key] = value

    # 1. Direct top-level flat settings keys
    for key, val in raw.items():
        if key in SUPPORTED_CONFIG_KEYS:
            _assign(key, val)
        elif key not in {
            "models",
            "execution",
            "planner",
            "coder",
            "thinking",
            "tools",
            "recovery",
            "verification",
            "checkpoint",
            "metrics",
            "trace",
        }:
            raise ConfigurationError(
                f"Unknown configuration key or section '{key}' in configuration file."
            )

    # 2. [models] section
    models_sec = raw.get("models")
    if models_sec is not None:
        if not isinstance(models_sec, dict):
            raise ConfigurationError("Configuration section '[models]' must be a table/object.")
        mapping = {
            "single": "model_name",
            "model": "model_name",
            "model_name": "model_name",
            "planner": "planner_model",
            "planner_model": "planner_model",
            "coder": "coder_model",
            "coder_model": "coder_model",
            "base_url": "ollama_base_url",
            "ollama_base_url": "ollama_base_url",
            "provider": "llm_provider",
            "llm_provider": "llm_provider",
        }
        for sub_k, sub_v in models_sec.items():
            if sub_k not in mapping:
                raise ConfigurationError(f"Unknown key 'models.{sub_k}' in configuration file.")
            _assign(mapping[sub_k], sub_v)

    # 3. [execution] section
    exec_sec = raw.get("execution")
    if exec_sec is not None:
        if not isinstance(exec_sec, dict):
            raise ConfigurationError("Configuration section '[execution]' must be a table/object.")
        mode_val = exec_sec.get("mode")
        dual_val = exec_sec.get("dual_model")
        if mode_val is not None:
            if not isinstance(mode_val, str):
                raise ConfigurationError("Configuration key 'execution.mode' must be a string.")
            mode_clean = mode_val.strip().lower()
            if mode_clean not in {"single", "dual"}:
                raise ConfigurationError(
                    f"Unsupported execution.mode '{mode_val}'. Allowed values: 'single', 'dual'."
                )
            implied_dual = mode_clean == "dual"
            if dual_val is not None and bool(dual_val) != implied_dual:
                raise ConfigurationError(
                    f"Contradictory configuration: execution.mode='{mode_val}' "
                    f"conflicts with execution.dual_model={dual_val!r}."
                )
            _assign("dual_model", implied_dual)
        elif dual_val is not None:
            _assign("dual_model", dual_val)

        exec_map = {
            "max_steps": "max_agent_steps",
            "max_agent_steps": "max_agent_steps",
            "shell_timeout": "shell_timeout",
            "request_timeout": "request_timeout",
            "require_verification": "require_verification",
            "enable_finish_tool": "enable_finish_tool",
        }
        for sub_k, sub_v in exec_sec.items():
            if sub_k in {"mode", "dual_model"}:
                continue
            if sub_k not in exec_map:
                raise ConfigurationError(
                    f"Unknown key 'execution.{sub_k}' in configuration file."
                )
            _assign(exec_map[sub_k], sub_v)

    # 4. [planner] section
    planner_sec = raw.get("planner")
    if planner_sec is not None:
        if not isinstance(planner_sec, dict):
            raise ConfigurationError("Configuration section '[planner]' must be a table/object.")
        planner_map = {
            "model": "planner_model",
            "planner_model": "planner_model",
            "temperature": "planner_temperature",
            "planner_temperature": "planner_temperature",
            "max_tokens": "planner_max_tokens",
            "planner_max_tokens": "planner_max_tokens",
            "timeout": "planner_timeout",
            "planner_timeout": "planner_timeout",
            "max_retries": "planner_max_retries",
            "planner_max_retries": "planner_max_retries",
            "max_steps": "planner_max_steps",
            "planner_max_steps": "planner_max_steps",
            "thinking": "planner_thinking",
            "planner_thinking": "planner_thinking",
        }
        for sub_k, sub_v in planner_sec.items():
            if sub_k not in planner_map:
                raise ConfigurationError(f"Unknown key 'planner.{sub_k}' in configuration file.")
            _assign(planner_map[sub_k], sub_v)

    # 5. [coder] section
    coder_sec = raw.get("coder")
    if coder_sec is not None:
        if not isinstance(coder_sec, dict):
            raise ConfigurationError("Configuration section '[coder]' must be a table/object.")
        coder_map = {
            "model": "coder_model",
            "coder_model": "coder_model",
            "temperature": "coder_temperature",
            "coder_temperature": "coder_temperature",
            "max_tokens": "coder_max_tokens",
            "coder_max_tokens": "coder_max_tokens",
            "thinking": "coder_thinking",
            "coder_thinking": "coder_thinking",
            "num_ctx": "num_ctx",
        }
        for sub_k, sub_v in coder_sec.items():
            if sub_k not in coder_map:
                raise ConfigurationError(f"Unknown key 'coder.{sub_k}' in configuration file.")
            _assign(coder_map[sub_k], sub_v)

    # 6. [thinking] section
    thinking_sec = raw.get("thinking")
    if thinking_sec is not None:
        if not isinstance(thinking_sec, dict):
            raise ConfigurationError("Configuration section '[thinking]' must be a table/object.")
        _assign("model_thinking", thinking_sec)

    # 7. [tools] section
    tools_sec = raw.get("tools")
    if tools_sec is not None:
        if not isinstance(tools_sec, dict):
            raise ConfigurationError("Configuration section '[tools]' must be a table/object.")
        tools_map = {
            "enable_syntax_validation": "enable_syntax_validation",
            "syntax_validation_timeout": "syntax_validation_timeout",
            "max_search_results": "max_search_results",
        }
        for sub_k, sub_v in tools_sec.items():
            if sub_k not in tools_map:
                raise ConfigurationError(f"Unknown key 'tools.{sub_k}' in configuration file.")
            _assign(tools_map[sub_k], sub_v)

    # 8. [recovery] section
    recovery_sec = raw.get("recovery")
    if recovery_sec is not None:
        if not isinstance(recovery_sec, dict):
            raise ConfigurationError("Configuration section '[recovery]' must be a table/object.")
        recovery_map = {
            "max_empty_response_retries": "max_empty_response_retries",
            "max_truncated_response_retries": "max_truncated_response_retries",
            "max_malformed_response_retries": "max_malformed_response_retries",
            "max_consecutive_text_replies": "max_consecutive_text_replies",
            "max_stagnation_interventions": "max_stagnation_interventions",
            "max_total_recovery_attempts": "max_total_recovery_attempts",
            "max_transient_provider_retries": "max_transient_provider_retries",
            "stagnation_window_size": "stagnation_window_size",
            "max_duplicate_actions": "max_duplicate_actions",
            "max_noop_edits": "max_noop_edits",
            "max_readonly_stagnation_calls": "max_readonly_stagnation_calls",
            "enable_planner_replanning": "enable_planner_replanning",
            "max_planner_replans": "max_planner_replans",
        }
        for sub_k, sub_v in recovery_sec.items():
            if sub_k not in recovery_map:
                raise ConfigurationError(f"Unknown key 'recovery.{sub_k}' in configuration file.")
            _assign(recovery_map[sub_k], sub_v)

    # 9. [verification] section
    verif_sec = raw.get("verification")
    if verif_sec is not None:
        if not isinstance(verif_sec, dict):
            raise ConfigurationError("Configuration section '[verification]' must be a table/object.")
        verif_map = {
            "require_verification": "require_verification",
            "verification_timeout": "verification_timeout",
            "enable_browser_verification": "enable_browser_verification",
            "max_fingerprint_files": "max_fingerprint_files",
            "max_fingerprint_bytes": "max_fingerprint_bytes",
        }
        for sub_k, sub_v in verif_sec.items():
            if sub_k not in verif_map:
                raise ConfigurationError(f"Unknown key 'verification.{sub_k}' in configuration file.")
            _assign(verif_map[sub_k], sub_v)

    # 10. [checkpoint] section
    ckpt_sec = raw.get("checkpoint")
    if ckpt_sec is not None:
        if not isinstance(ckpt_sec, dict):
            raise ConfigurationError("Configuration section '[checkpoint]' must be a table/object.")
        ckpt_map = {
            "checkpoint_dir": "checkpoint_dir",
            "enable_checkpointing": "enable_checkpointing",
            "max_checkpoint_bytes": "max_checkpoint_bytes",
            "clear_checkpoint_on_complete": "clear_checkpoint_on_complete",
            "archive_completed_checkpoints": "archive_completed_checkpoints",
            "pause_on_missing_approval": "pause_on_missing_approval",
        }
        for sub_k, sub_v in ckpt_sec.items():
            if sub_k not in ckpt_map:
                raise ConfigurationError(f"Unknown key 'checkpoint.{sub_k}' in configuration file.")
            _assign(ckpt_map[sub_k], sub_v)

    # 11. [metrics] section
    metrics_sec = raw.get("metrics")
    if metrics_sec is not None:
        if not isinstance(metrics_sec, dict):
            raise ConfigurationError("Configuration section '[metrics]' must be a table/object.")
        metrics_map = {
            "enable_metrics": "enable_metrics",
            "metrics_dir": "metrics_dir",
            "redact_telemetry": "redact_telemetry",
        }
        for sub_k, sub_v in metrics_sec.items():
            if sub_k not in metrics_map:
                raise ConfigurationError(f"Unknown key 'metrics.{sub_k}' in configuration file.")
            _assign(metrics_map[sub_k], sub_v)

    # 12. [trace] section
    trace_sec = raw.get("trace")
    if trace_sec is not None:
        if not isinstance(trace_sec, dict):
            raise ConfigurationError("Configuration section '[trace]' must be a table/object.")
        trace_map = {
            "trace_level": "trace_level",
            "verbosity": "trace_level",
            "trace_dir": "trace_dir",
            "max_trace_bytes": "max_trace_bytes",
            "max_trace_text_chars": "max_trace_text_chars",
            "max_trace_output_chars": "max_trace_output_chars",
            "redact_telemetry": "redact_telemetry",
        }
        for sub_k, sub_v in trace_sec.items():
            if sub_k not in trace_map:
                raise ConfigurationError(f"Unknown key 'trace.{sub_k}' in configuration file.")
            _assign(trace_map[sub_k], sub_v)

    return normalized


def read_config_file(config_path: Path) -> Dict[str, Any]:
    """Load and parse a TOML or JSON configuration file into normalized Settings keys."""
    resolved = Path(config_path).resolve()
    if not resolved.is_file():
        raise ConfigurationError(f"Configuration file not found: '{resolved}'.")

    suffix = resolved.suffix.lower()
    try:
        raw_bytes = resolved.read_bytes()
        if suffix == ".json":
            parsed = json.loads(raw_bytes.decode("utf-8-sig"))
        elif suffix in {".toml", ""}:
            if tomllib is None:
                raise ConfigurationError(
                    "TOML configuration files require Python 3.11+ (stdlib tomllib)."
                )
            parsed = tomllib.loads(raw_bytes.decode("utf-8-sig"))
        else:
            raise ConfigurationError(
                f"Unsupported configuration file format '{suffix}'. Use '.toml' or '.json'."
            )
    except ConfigurationError:
        raise
    except Exception as err:
        raise ConfigurationError(
            f"Failed to parse configuration file '{resolved}': {err}",
            cause=err,
        ) from err

    return _normalize_config_file_payload(parsed)


def discover_config_file(
    workspace_root: Optional[Path] = None,
) -> Optional[Path]:
    """Locate an optional project configuration file without creating anything on disk."""
    candidates = []
    if workspace_root is not None:
        ws = Path(workspace_root).resolve()
        candidates.extend([ws / ".yok_ai" / "config.toml", ws / "yok.toml"])
    cwd = Path.cwd().resolve()
    candidates.extend([cwd / ".yok_ai" / "config.toml", cwd / "yok.toml"])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


class Settings(BaseSettings):
    """Application settings for YOK AI with strict typing and validation."""

    model_config = SettingsConfigDict(
        env_prefix="YOK_",
        case_sensitive=False,
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        """Enforce explicit precedence: kwargs/CLI > YOK_* env > .env > config file > defaults."""
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _FileConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    app_name: str = Field(
        default="YOK AI",
        description="Human-readable name of the application",
        min_length=1,
    )
    app_version: str = Field(
        default="0.1.0",
        description="Application semantic version",
        min_length=1,
    )
    llm_provider: str = Field(
        default="ollama",
        description="LLM provider backend (e.g. 'ollama')",
        min_length=1,
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for Ollama REST API endpoints",
        min_length=1,
    )
    model_name: str = Field(
        default="qwen2.5:3b",
        description="Name of the default model in single-model mode",
        min_length=1,
    )
    dual_model: bool = Field(
        default=False,
        description="Enable dual-model orchestration (planner -> coder) instead of single-model mode",
    )
    planner_model: str = Field(
        default="qwen3:4b",
        description="Model identifier used by TaskPlanner in dual-model mode",
        min_length=1,
    )
    coder_model: str = Field(
        default="qwen2.5-coder:7b",
        description="Model identifier used by Coder ReAct agent in dual-model mode",
        min_length=1,
    )
    request_timeout: float = Field(
        default=120.0,
        gt=0,
        description="Timeout in seconds for LLM provider API requests (must be > 0)",
    )
    planner_timeout: Optional[float] = Field(
        default=None,
        gt=0,
        description="Optional timeout override in seconds for planner model requests",
    )
    max_agent_steps: int = Field(
        default=10,
        gt=0,
        description="Maximum execution iterations before safety halt (must be > 0)",
    )
    shell_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Timeout in seconds for shell command executions (must be > 0)",
    )
    workspace_root: Optional[Path] = Field(
        default=None,
        description="Target workspace root directory for agent operations",
    )
    num_ctx: int = Field(
        default=8192,
        gt=0,
        description="LLM context window size in tokens",
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature for single-model or fallback generation",
    )
    planner_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for structured task planning",
    )
    coder_temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional sampling temperature override for dual-model coder execution",
    )
    max_tokens: int = Field(
        default=4096,
        gt=0,
        description="Maximum tokens to generate per step in single-model or fallback mode",
    )
    planner_max_tokens: int = Field(
        default=1536,
        gt=0,
        description="Maximum output token budget for planner JSON generation",
    )
    coder_max_tokens: Optional[int] = Field(
        default=None,
        gt=0,
        description="Optional output token budget override for dual-model coder generation",
    )
    planner_max_retries: int = Field(
        default=3,
        ge=1,
        description="Maximum planning attempts (initial + retries) for malformed planner outputs",
    )
    planner_max_steps: int = Field(
        default=15,
        ge=1,
        le=50,
        description="Maximum number of implementation steps permitted in a TaskPlan",
    )
    planner_thinking: Optional[bool] = Field(
        default=False,
        description="Optional thinking toggle applied to thinking-capable planner models",
    )
    coder_thinking: Optional[bool] = Field(
        default=None,
        description="Optional thinking toggle applied to thinking-capable coder models",
    )
    single_thinking: Optional[bool] = Field(
        default=None,
        description="Optional thinking toggle applied to thinking-capable single models",
    )
    model_thinking: Dict[str, bool] = Field(
        default_factory=dict,
        description="Optional per-model thinking overrides keyed by model name",
    )
    max_consecutive_text_replies: int = Field(
        default=2,
        ge=1,
        description="Maximum consecutive plain text replies without tool calls before marking INCOMPLETE",
    )
    max_finish_rejections: int = Field(
        default=3,
        ge=1,
        description="Maximum finish tool rejections before marking INCOMPLETE",
    )
    max_tool_output_chars: int = Field(
        default=10000,
        gt=0,
        description="Maximum characters in tool result output before tail-capping",
    )
    require_verification: bool = Field(
        default=True,
        description="Whether finish_task requires non-empty verification_evidence and execution verification",
    )
    enable_finish_tool: bool = Field(
        default=True,
        description="Whether to register finish_task tool and enforce explicit completion in CLI",
    )
    enable_syntax_validation: bool = Field(
        default=True,
        description="Enable pre-commit syntax validation for supported source files (.py, .js/.mjs/.cjs)",
    )
    syntax_validation_timeout: float = Field(
        default=10.0,
        gt=0,
        description="Timeout in seconds for external syntax validators such as node --check",
    )
    max_search_results: int = Field(
        default=50,
        gt=0,
        le=500,
        description="Default maximum match cap for search_files tool",
    )
    max_empty_response_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum inline regeneration retries for empty LLM responses",
    )
    max_truncated_response_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum inline regeneration retries for length-truncated LLM responses",
    )
    max_malformed_response_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum inline regeneration retries for malformed tool-call outputs",
    )
    max_stagnation_interventions: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum stagnation intervention cycles before terminating STALLED",
    )
    max_total_recovery_attempts: int = Field(
        default=8,
        ge=0,
        le=30,
        description="Cumulative maximum recovery and intervention attempts across one agent run",
    )
    max_transient_provider_retries: int = Field(
        default=1,
        ge=0,
        le=5,
        description="Maximum inline retries for explicit transient timeouts or 429/502/503 errors",
    )
    stagnation_window_size: int = Field(
        default=12,
        ge=4,
        le=50,
        description="Sliding action history window size evaluated by StagnationDetector",
    )
    max_duplicate_actions: int = Field(
        default=2,
        ge=2,
        le=10,
        description="Repeated identical failing calls or finish rejections before stagnation triggers",
    )
    max_noop_edits: int = Field(
        default=2,
        ge=2,
        le=10,
        description="Repeated no-op file mutations before stagnation triggers",
    )
    max_readonly_stagnation_calls: int = Field(
        default=3,
        ge=2,
        le=10,
        description="Repeated read-only calls without new discoveries before stagnation triggers",
    )
    enable_planner_replanning: bool = Field(
        default=False,
        description="Enable optional bounded read-only planner replanning on stagnation (disabled by default)",
    )
    max_planner_replans: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Maximum planner replanning consultations when enable_planner_replanning is True",
    )
    verification_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Timeout in seconds for controller-run verification checks",
    )
    enable_browser_verification: bool = Field(
        default=False,
        description="Enable optional bounded headless browser checks when a supported runtime is installed",
    )
    max_fingerprint_files: int = Field(
        default=500,
        gt=0,
        le=5000,
        description="Maximum relevant files hashed during bounded verification freshness inspection",
    )
    max_fingerprint_bytes: int = Field(
        default=2 * 1024 * 1024,
        gt=0,
        description="Maximum per-file size in bytes hashed during verification freshness tracking",
    )
    checkpoint_dir: str = Field(
        default=".yok_ai",
        min_length=1,
        description="Workspace-relative metadata directory storing checkpoint.json",
    )
    enable_checkpointing: bool = Field(
        default=True,
        description="Persist safe resumable execution checkpoints under checkpoint_dir/checkpoint.json",
    )
    max_checkpoint_bytes: int = Field(
        default=2 * 1024 * 1024,
        gt=0,
        description="Maximum serialized checkpoint JSON size permitted on disk",
    )
    clear_checkpoint_on_complete: bool = Field(
        default=True,
        description="Remove active checkpoint.json after verified/accepted task completion",
    )
    archive_completed_checkpoints: bool = Field(
        default=False,
        description="Archive completed checkpoint snapshots instead of immediate deletion",
    )
    pause_on_missing_approval: bool = Field(
        default=False,
        description="Pause as BLOCKED with a resumable checkpoint when interactive approval callback is unavailable",
    )
    enable_metrics: bool = Field(
        default=True,
        description="Collect, aggregate, and persist structured Phase 6 RunMetrics telemetry",
    )
    metrics_dir: Path = Field(
        default=Path("traces") / "metrics",
        description="Local directory for persisting versioned per-run RunMetrics JSON summaries",
    )
    trace_level: str = Field(
        default="metadata",
        description="Execution trace verbosity ('off', 'metadata', or 'debug_redacted')",
    )
    trace_dir: Path = Field(
        default=Path("traces"),
        description="Local directory where structured run traces are stored when enabled",
    )
    max_trace_bytes: int = Field(
        default=2 * 1024 * 1024,
        gt=1024,
        description="Maximum serialized byte size permitted per structured trace file",
    )
    max_trace_text_chars: int = Field(
        default=2000,
        gt=0,
        description="Maximum redacted text field length saved inside trace records",
    )
    max_trace_output_chars: int = Field(
        default=4000,
        gt=0,
        description="Maximum redacted tool output length saved inside trace records",
    )
    redact_telemetry: bool = Field(
        default=True,
        description="Apply recursive secret and credential redaction to telemetry and trace outputs",
    )
    config_file: Optional[Path] = Field(
        default=None,
        description="Optional path to loaded configuration file",
    )

    @field_validator(
        "app_name",
        "app_version",
        "llm_provider",
        "model_name",
        "planner_model",
        "coder_model",
        mode="after",
    )
    @classmethod
    def validate_non_whitespace_identifiers(cls, v: str, info: Any) -> str:
        """Reject whitespace-only configuration identifiers."""
        if not v.strip():
            raise ValueError(f"Setting '{info.field_name}' cannot be empty or whitespace-only.")
        return v.strip()

    @field_validator("model_thinking", mode="before")
    @classmethod
    def validate_model_thinking_map(cls, v: Any) -> Dict[str, bool]:
        """Validate optional per-model thinking override mapping."""
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("Setting 'model_thinking' must be a mapping of model name to boolean.")
        cleaned: Dict[str, bool] = {}
        for key, flag in v.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Keys in 'model_thinking' must be non-empty strings.")
            if not isinstance(flag, bool):
                raise ValueError(
                    f"Value for model_thinking['{key}'] must be a boolean, got {type(flag).__name__}."
                )
            cleaned[key.strip()] = flag
        return cleaned

    @field_validator("trace_level", mode="before")
    @classmethod
    def validate_trace_level(cls, v: Any) -> str:
        """Normalize and validate structured execution trace verbosity levels."""
        if not isinstance(v, str):
            raise ValueError("Setting 'trace_level' must be a string.")
        cleaned = v.strip().lower().replace("-", "_")
        if cleaned not in {"off", "metadata", "debug_redacted"}:
            raise ValueError(
                f"Invalid trace_level '{v}'. Allowed values: 'off', 'metadata', 'debug_redacted' (or 'debug-redacted')."
            )
        return cleaned

    @field_validator("workspace_root", mode="after")
    @classmethod
    def validate_workspace_root(cls, v: Optional[Path]) -> Optional[Path]:
        """Resolve workspace root path to absolute path if specified."""
        if v is not None:
            return v.resolve()
        return None

    @model_validator(mode="after")
    def validate_consistent_settings(self) -> "Settings":
        """Ensure configuration values are internally consistent."""
        if self.config_file is not None:
            self.config_file = Path(self.config_file).resolve()
        return self

    @property
    def effective_coder_temperature(self) -> float:
        """Return configured coder temperature or fall back to Settings.temperature."""
        return self.coder_temperature if self.coder_temperature is not None else self.temperature

    @property
    def effective_coder_max_tokens(self) -> int:
        """Return configured coder token budget or fall back to Settings.max_tokens."""
        return self.coder_max_tokens if self.coder_max_tokens is not None else self.max_tokens

    @property
    def effective_planner_timeout(self) -> float:
        """Return planner timeout or fall back to Settings.request_timeout."""
        return self.planner_timeout if self.planner_timeout is not None else self.request_timeout

    def resolve_thinking_setting(
        self, model_name: str, role_default: Optional[bool]
    ) -> Optional[bool]:
        """Resolve per-model thinking setting with exact-name, prefix, then role fallback."""
        target = model_name.strip()
        if target in self.model_thinking:
            return self.model_thinking[target]
        lower_target = target.lower()
        for key, val in self.model_thinking.items():
            key_lower = key.lower()
            if key_lower == lower_target or (
                ":" not in key_lower and lower_target.split(":")[0] == key_lower
            ):
                return val
        return role_default


def load_settings(
    config_file: Optional[Path] = None,
    *,
    auto_discover_config: bool = False,
    **kwargs: Any,
) -> Settings:
    """Clean factory function returning a validated Settings instance.

    Precedence order:
        1. Keyword arguments / CLI flags
        2. Environment variables prefixed with YOK_
        3. .env file
        4. Configuration file (.toml / .json)
        5. Built-in defaults

    Raises ConfigurationError if config file parsing or settings validation fails.
    """
    file_data: Dict[str, Any] = {}
    resolved_config: Optional[Path] = None

    if config_file is not None:
        resolved_config = Path(config_file).resolve()
        file_data = read_config_file(resolved_config)
        kwargs.setdefault("config_file", resolved_config)
    elif auto_discover_config:
        ws_candidate = kwargs.get("workspace_root")
        discovered = discover_config_file(
            Path(ws_candidate) if ws_candidate is not None else None
        )
        if discovered is not None:
            resolved_config = discovered
            file_data = read_config_file(discovered)
            kwargs.setdefault("config_file", discovered)

    token = _CONFIG_FILE_DATA.set(file_data)
    try:
        return Settings(**kwargs)
    except ValidationError as err:
        raise ConfigurationError(
            f"Configuration validation failed: {err}", cause=err
        ) from err
    finally:
        _CONFIG_FILE_DATA.reset(token)

