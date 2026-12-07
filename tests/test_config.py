"""Unit tests for configuration management in YOK AI."""

import os
from pathlib import Path
import pytest
from pydantic import ValidationError

from yok_ai.config import Settings, load_settings
from yok_ai.exceptions import ConfigurationError


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch):
    """Isolate tests from any ambient YOK_* environment variables."""
    for key in list(os.environ.keys()):
        if key.upper().startswith("YOK_"):
            monkeypatch.delenv(key, raising=False)


def test_default_settings():
    """Verify that default settings conform to the architectural specification."""
    settings = Settings()

    assert settings.app_name == "YOK AI"
    assert settings.app_version == "0.1.0"
    assert settings.llm_provider == "ollama"
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.model_name == "qwen2.5:3b"
    assert settings.request_timeout == 120.0
    assert settings.max_agent_steps == 10
    assert settings.shell_timeout == 30.0
    assert settings.workspace_root is None


def test_env_variable_overrides(monkeypatch):
    """Verify that environment variables prefixed with YOK_ override defaults."""
    monkeypatch.setenv("YOK_APP_NAME", "Custom YOK Agent")
    monkeypatch.setenv("YOK_MODEL_NAME", "custom-coder:7b")
    monkeypatch.setenv("YOK_REQUEST_TIMEOUT", "45.5")
    monkeypatch.setenv("YOK_MAX_AGENT_STEPS", "20")
    monkeypatch.setenv("YOK_SHELL_TIMEOUT", "15")
    monkeypatch.setenv("YOK_OLLAMA_BASE_URL", "http://ollama-host:11434")

    settings = Settings()

    assert settings.app_name == "Custom YOK Agent"
    assert settings.model_name == "custom-coder:7b"
    assert settings.request_timeout == 45.5
    assert settings.max_agent_steps == 20
    assert settings.shell_timeout == 15.0
    assert settings.ollama_base_url == "http://ollama-host:11434"


@pytest.mark.parametrize("invalid_timeout", [0, -1, -50.0])
def test_invalid_request_timeout_rejection(invalid_timeout):
    """Verify that non-positive request timeouts are rejected."""
    with pytest.raises(ValidationError):
        Settings(request_timeout=invalid_timeout)

    with pytest.raises(ConfigurationError):
        load_settings(request_timeout=invalid_timeout)


@pytest.mark.parametrize("invalid_timeout", [0, -1, -10.0])
def test_invalid_shell_timeout_rejection(invalid_timeout):
    """Verify that non-positive shell timeouts are rejected."""
    with pytest.raises(ValidationError):
        Settings(shell_timeout=invalid_timeout)

    with pytest.raises(ConfigurationError):
        load_settings(shell_timeout=invalid_timeout)


@pytest.mark.parametrize("invalid_steps", [0, -1, -10])
def test_invalid_max_steps_rejection(invalid_steps):
    """Verify that non-positive max_agent_steps values are rejected."""
    with pytest.raises(ValidationError):
        Settings(max_agent_steps=invalid_steps)

    with pytest.raises(ConfigurationError):
        load_settings(max_agent_steps=invalid_steps)


def test_workspace_root_resolution(tmp_path):
    """Verify that workspace_root is properly validated and resolved as an absolute Path."""
    # Test with string path
    settings_str = Settings(workspace_root=str(tmp_path))
    assert isinstance(settings_str.workspace_root, Path)
    assert settings_str.workspace_root == tmp_path.resolve()

    # Test with Path instance
    settings_path = Settings(workspace_root=tmp_path)
    assert isinstance(settings_path.workspace_root, Path)
    assert settings_path.workspace_root == tmp_path.resolve()

    # Test with None (default)
    settings_none = Settings(workspace_root=None)
    assert settings_none.workspace_root is None


def test_load_settings_keyword_arguments():
    """Verify that load_settings accepts keyword arguments cleanly."""
    settings = load_settings(model_name="test-model", max_agent_steps=5)
    assert settings.model_name == "test-model"
    assert settings.max_agent_steps == 5


def test_dual_model_defaults_and_effective_helpers():
    """Verify dual-model defaults resolve to qwen3:4b planner and qwen2.5-coder:7b coder."""
    settings = Settings(dual_model=True)
    assert settings.dual_model is True
    assert settings.model_name == "qwen2.5:3b"
    assert settings.planner_model == "qwen3:4b"
    assert settings.coder_model == "qwen2.5-coder:7b"
    assert settings.planner_temperature == 0.0
    assert settings.effective_coder_temperature == settings.temperature
    assert settings.planner_max_tokens == 1536
    assert settings.effective_coder_max_tokens == settings.max_tokens
    assert settings.effective_planner_timeout == settings.request_timeout
    assert settings.planner_max_retries == 3
    assert settings.planner_thinking is False


def test_config_precedence_cli_env_toml_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify explicit precedence: kwargs > YOK_* env > config file > built-in defaults."""
    cfg_file = tmp_path / "yok.toml"
    cfg_file.write_text(
        """
[models]
single = "file-single:3b"
planner = "file-planner:4b"
coder = "file-coder:7b"
base_url = "http://file-host:11434"

[execution]
mode = "dual"
max_steps = 25

[planner]
temperature = 0.2
max_tokens = 1200
max_retries = 4
thinking = true

[coder]
temperature = 0.3
max_tokens = 2048

[thinking]
"custom-think:4b" = true
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("YOK_CODER_MODEL", "env-coder:7b")
    monkeypatch.setenv("YOK_MAX_AGENT_STEPS", "30")

    loaded = load_settings(
        config_file=cfg_file,
        planner_model="cli-planner:4b",
    )

    # CLI/kwarg wins over env and file
    assert loaded.planner_model == "cli-planner:4b"
    # Env wins over file
    assert loaded.coder_model == "env-coder:7b"
    assert loaded.max_agent_steps == 30
    # Config file wins over built-in defaults
    assert loaded.dual_model is True
    assert loaded.model_name == "file-single:3b"
    assert loaded.ollama_base_url == "http://file-host:11434"
    assert loaded.planner_temperature == 0.2
    assert loaded.planner_max_tokens == 1200
    assert loaded.planner_max_retries == 4
    assert loaded.planner_thinking is True
    assert loaded.effective_coder_temperature == 0.3
    assert loaded.effective_coder_max_tokens == 2048
    assert loaded.resolve_thinking_setting("custom-think:4b", False) is True


def test_contradictory_config_file_rejected(tmp_path: Path):
    """Verify contradictory mode/dual_model or unknown keys fail with ConfigurationError."""
    bad_cfg = tmp_path / "contradictory.toml"
    bad_cfg.write_text(
        """
[execution]
mode = "single"
dual_model = true
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="Contradictory configuration"):
        load_settings(config_file=bad_cfg)

    missing_cfg = tmp_path / "does_not_exist.toml"
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_settings(config_file=missing_cfg)


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"planner_model": "   "},
        {"coder_model": ""},
        {"model_name": "\t"},
        {"planner_max_tokens": 0},
        {"planner_max_retries": 0},
        {"planner_temperature": 2.5},
        {"coder_temperature": -0.1},
    ],
)
def test_invalid_dual_model_settings_rejected(bad_kwargs):
    """Verify invalid model names and out-of-range budgets raise ConfigurationError."""
    with pytest.raises(ConfigurationError):
        load_settings(**bad_kwargs)

