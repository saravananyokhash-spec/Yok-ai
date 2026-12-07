"""Unit tests for fail-closed ModelRoleRouter."""

from typing import List, Optional
import pytest

from yok_ai.config import Settings
from yok_ai.exceptions import (
    AgentExecutionError,
    ConfigurationError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.router import ModelRole, ModelRoleRouter
from yok_ai.llm.types import (
    FunctionCall,
    FunctionDefinition,
    GenerationHealthStatus,
    GenerationRequest,
    GenerationResponse,
    HealthStatus,
    Message,
    Role,
    ToolCall,
    ToolDefinition,
)


class ScriptedRouterProvider(LLMProvider):
    """Fake provider supporting parameterized check_health(model_name=...) and recording requests."""

    def __init__(
        self,
        settings: Settings,
        *,
        installed_models: Optional[set[str]] = None,
        reachable: bool = True,
        responses: Optional[List[GenerationResponse]] = None,
    ) -> None:
        super().__init__(settings)
        self.installed_models = (
            set(installed_models)
            if installed_models is not None
            else {settings.model_name, settings.planner_model, settings.coder_model}
        )
        self.reachable = reachable
        self.responses = list(responses or [])
        self.health_checks: List[str] = []
        self.requests: List[GenerationRequest] = []

    def check_health(self, model_name: Optional[str] = None) -> HealthStatus:
        target = model_name or self.settings.model_name
        self.health_checks.append(target)
        if not self.reachable:
            return HealthStatus(
                service_reachable=False,
                model_installed=False,
                base_url=self.settings.ollama_base_url,
                model_name=target,
                error_message=f"Could not connect to Ollama at '{self.settings.ollama_base_url}'",
            )
        present = target in self.installed_models
        return HealthStatus(
            service_reachable=True,
            model_installed=present,
            base_url=self.settings.ollama_base_url,
            model_name=target,
            error_message=None if present else f"Model '{target}' not found",
        )

    def check_generation(self) -> GenerationHealthStatus:
        return GenerationHealthStatus(generation_successful=True)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if self.responses:
            return self.responses.pop(0)
        return GenerationResponse(content="ok", model=request.model)


def test_router_validates_missing_planner_and_coder_models_fail_closed() -> None:
    """Missing planner or coder model raises actionable ProviderError without fallback."""
    settings = Settings(dual_model=True, planner_model="qwen3:4b", coder_model="qwen2.5-coder:7b")

    # Missing planner model
    prov_no_planner = ScriptedRouterProvider(settings, installed_models={"qwen2.5-coder:7b", "qwen2.5:3b"})
    router_no_planner = ModelRoleRouter(prov_no_planner, settings)
    with pytest.raises(ProviderError, match="ollama pull qwen3:4b"):
        router_no_planner.validate_models()

    # Missing coder model
    prov_no_coder = ScriptedRouterProvider(settings, installed_models={"qwen3:4b", "qwen2.5:3b"})
    router_no_coder = ModelRoleRouter(prov_no_coder, settings)
    with pytest.raises(ProviderError, match="ollama pull qwen2.5-coder:7b"):
        router_no_coder.validate_models()


def test_router_connection_failure_raises_provider_connection_error() -> None:
    """Offline Ollama service surfaces ProviderConnectionError before execution."""
    settings = Settings(dual_model=True)
    provider = ScriptedRouterProvider(settings, reachable=False)
    router = ModelRoleRouter(provider, settings)

    with pytest.raises(ProviderConnectionError, match="Could not connect"):
        router.validate_models()


def test_router_enforces_role_models_and_prevents_silent_switch() -> None:
    """Router binds role models/options and rejects conflicting explicit request model overrides."""
    settings = Settings(
        dual_model=True,
        planner_model="qwen3:4b",
        coder_model="qwen2.5-coder:7b",
        planner_temperature=0.0,
        coder_temperature=0.2,
    )
    provider = ScriptedRouterProvider(
        settings,
        responses=[
            GenerationResponse(content='{"objective": "x", "steps": ["a"]}', model="qwen3:4b"),
            GenerationResponse(content="Implemented", model="qwen2.5-coder:7b"),
        ],
    )
    router = ModelRoleRouter(provider, settings)

    p_resp = router.generate(
        ModelRole.PLANNER,
        GenerationRequest(messages=[Message(role=Role.USER, content="Plan task")]),
    )
    c_resp = router.generate(
        ModelRole.CODER,
        GenerationRequest(messages=[Message(role=Role.USER, content="Implement task")]),
    )

    assert p_resp.model == "qwen3:4b"
    assert c_resp.model == "qwen2.5-coder:7b"
    assert provider.requests[0].model == "qwen3:4b"
    assert provider.requests[0].temperature == 0.0
    assert provider.requests[0].think is False
    assert provider.requests[1].model == "qwen2.5-coder:7b"
    assert provider.requests[1].temperature == 0.2
    assert provider.requests[1].think is None

    # Request passing mismatched model is rejected fail-closed
    with pytest.raises(ConfigurationError, match="Silent model switching is forbidden"):
        router.generate(
            ModelRole.CODER,
            GenerationRequest(
                messages=[Message(role=Role.USER, content="Hi")],
                model="qwen2.5:3b",
            ),
        )


def test_router_prevents_planner_tools_dispatch_and_output_tool_calls() -> None:
    """Router forbids passing tools to PLANNER and rejects planner tool-call outputs."""
    settings = Settings(dual_model=True)
    tool_def = ToolDefinition(
        function=FunctionDefinition(
            name="write_file",
            description="Write file",
            parameters={"type": "object", "properties": {}},
        )
    )
    tool_resp = GenerationResponse(
        content=None,
        tool_calls=[ToolCall(id="bad", function=FunctionCall(name="write_file", arguments={}))],
    )
    provider = ScriptedRouterProvider(settings, responses=[tool_resp])
    router = ModelRoleRouter(provider, settings)

    # Attempting to supply tools to planner fails immediately
    with pytest.raises(AgentExecutionError, match="prohibited|cannot receive executable tools"):
        router.generate(
            ModelRole.PLANNER,
            GenerationRequest(
                messages=[Message(role=Role.USER, content="Plan")],
                tools=[tool_def],
            ),
        )
    assert len(provider.requests) == 0

    # If planner model hallucinates tool_calls in response, router rejects without dispatching
    with pytest.raises(ModelResponseError, match="prohibited"):
        router.generate(
            ModelRole.PLANNER,
            GenerationRequest(messages=[Message(role=Role.USER, content="Plan")]),
        )
