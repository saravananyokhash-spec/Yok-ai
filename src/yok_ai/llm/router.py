"""Fail-closed model role router for single-model and dual-model orchestration."""

from enum import Enum
import inspect
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from yok_ai.config import Settings
from yok_ai.exceptions import (
    AgentExecutionError,
    ConfigurationError,
    ModelResponseError,
    ProviderConnectionError,
    ProviderError,
)
from yok_ai.llm.base import LLMProvider
from yok_ai.llm.providers.ollama import supports_thinking_parameter
from yok_ai.llm.types import GenerationRequest, GenerationResponse, HealthStatus


class ModelRole(str, Enum):
    """Explicit execution roles supported by YOK AI."""

    SINGLE = "single"
    PLANNER = "planner"
    CODER = "coder"


class RoleGenerationConfig(BaseModel):
    """Resolved model and generation settings bound to a specific execution role."""

    role: ModelRole = Field(..., description="Execution role identifier")
    model: str = Field(..., min_length=1, description="Configured model name for this role")
    temperature: float = Field(..., ge=0.0, le=2.0, description="Sampling temperature")
    max_tokens: int = Field(..., gt=0, description="Maximum output token budget")
    num_ctx: int = Field(..., gt=0, description="Context window token budget")
    timeout: float = Field(..., gt=0, description="Request timeout in seconds")
    think: Optional[bool] = Field(
        default=None,
        description="Optional thinking toggle (applied only when model supports thinking)",
    )


class ModelRoleRouter:
    """Routes LLM requests to role-specific models with fail-closed validation.

    Guarantees:
    - Uses a single shared LLMProvider instance without duplicating HTTP pools.
    - Resolves and validates configured models upfront before execution.
    - Never silently switches models when a configured model fails or is missing.
    - Ensures PLANNER requests never expose or dispatch tools.
    - Never performs filesystem or shell operations.
    """

    def __init__(self, provider: LLMProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings

    def resolve_model(self, role: ModelRole) -> str:
        """Resolve the configured model name for the requested role."""
        if role == ModelRole.SINGLE:
            raw = self.settings.model_name
        elif role == ModelRole.PLANNER:
            raw = self.settings.planner_model
        elif role == ModelRole.CODER:
            raw = self.settings.coder_model
        else:  # pragma: no cover
            raise ConfigurationError(f"Unsupported model role: {role!r}")

        cleaned = raw.strip() if isinstance(raw, str) else ""
        if not cleaned:
            raise ConfigurationError(
                f"Configured model for role '{role.value}' cannot be empty."
            )
        return cleaned

    def get_role_config(self, role: ModelRole) -> RoleGenerationConfig:
        """Return resolved generation parameters and model identity for a role."""
        model = self.resolve_model(role)

        if role == ModelRole.SINGLE:
            role_think = self.settings.resolve_thinking_setting(
                model, self.settings.single_thinking
            )
            return RoleGenerationConfig(
                role=role,
                model=model,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                num_ctx=self.settings.num_ctx,
                timeout=self.settings.request_timeout,
                think=role_think,
            )

        if role == ModelRole.PLANNER:
            role_think = self.settings.resolve_thinking_setting(
                model, self.settings.planner_thinking
            )
            return RoleGenerationConfig(
                role=role,
                model=model,
                temperature=self.settings.planner_temperature,
                max_tokens=self.settings.planner_max_tokens,
                num_ctx=self.settings.num_ctx,
                timeout=self.settings.effective_planner_timeout,
                think=role_think,
            )

        if role == ModelRole.CODER:
            role_think = self.settings.resolve_thinking_setting(
                model, self.settings.coder_thinking
            )
            return RoleGenerationConfig(
                role=role,
                model=model,
                temperature=self.settings.effective_coder_temperature,
                max_tokens=self.settings.effective_coder_max_tokens,
                num_ctx=self.settings.num_ctx,
                timeout=self.settings.request_timeout,
                think=role_think,
            )

        raise ConfigurationError(f"Unsupported model role: {role!r}")  # pragma: no cover

    def active_roles(self, dual_model: Optional[bool] = None) -> List[ModelRole]:
        """Return ordered active roles for single-model or dual-model mode."""
        use_dual = self.settings.dual_model if dual_model is None else dual_model
        if use_dual:
            return [ModelRole.PLANNER, ModelRole.CODER]
        return [ModelRole.SINGLE]

    def _check_provider_health(self, target_model: str) -> HealthStatus:
        """Invoke provider.check_health passing model_name if supported by signature."""
        check_fn = self.provider.check_health
        try:
            sig = inspect.signature(check_fn)
            if "model_name" in sig.parameters:
                return check_fn(model_name=target_model)  # type: ignore[call-arg]
        except (TypeError, ValueError):
            pass
        return check_fn()

    def validate_role_model(self, role: ModelRole) -> HealthStatus:
        """Validate reachability and local installation of a role's configured model."""
        target_model = self.resolve_model(role)
        status = self._check_provider_health(target_model)

        if not status.service_reachable:
            raise ProviderConnectionError(
                status.error_message
                or (
                    f"Cannot reach Ollama service at '{status.base_url}' while checking "
                    f"{role.value} model '{target_model}'."
                )
            )

        if not status.model_installed:
            detail = f" {status.error_message}" if status.error_message else ""
            raise ProviderError(
                f"Required {role.value} model '{target_model}' is not available on provider "
                f"('{status.base_url}'). Action: Run 'ollama pull {target_model}'.{detail}"
            )

        return status

    def validate_models(
        self, dual_model: Optional[bool] = None
    ) -> Dict[ModelRole, HealthStatus]:
        """Fail-closed upfront validation for all models active in the chosen architecture."""
        statuses: Dict[ModelRole, HealthStatus] = {}
        for role in self.active_roles(dual_model=dual_model):
            statuses[role] = self.validate_role_model(role)
        return statuses

    def _effective_think(self, model_name: str, requested_think: Optional[bool]) -> Optional[bool]:
        """Enable `think` only when explicitly specified and supported by target model."""
        if requested_think is None:
            return None
        if hasattr(self.provider, "_model_supports_thinking"):
            try:
                supported = bool(self.provider._model_supports_thinking(model_name))
            except Exception:
                supported = supports_thinking_parameter(model_name)
        else:
            supported = supports_thinking_parameter(model_name)
        return requested_think if supported else None

    def generate(
        self, role: ModelRole, request: GenerationRequest
    ) -> GenerationResponse:
        """Route a generation request to the model bound to `role`.

        Enforces strict role isolation and refuses silent model fallback.
        """
        role_cfg = self.get_role_config(role)

        if request.model is not None and request.model.strip() != role_cfg.model:
            raise ConfigurationError(
                f"Request model '{request.model}' conflicts with {role.value} role model "
                f"'{role_cfg.model}'. Silent model switching is forbidden."
            )

        if role == ModelRole.PLANNER and request.tools:
            raise AgentExecutionError(
                "Planner role cannot receive executable tools."
            )

        candidate_think = request.think if request.think is not None else role_cfg.think
        effective_think = self._effective_think(role_cfg.model, candidate_think)

        routed_request = GenerationRequest(
            messages=request.messages,
            tools=None if role == ModelRole.PLANNER else request.tools,
            model=role_cfg.model,
            temperature=(
                request.temperature
                if request.temperature is not None
                else role_cfg.temperature
            ),
            max_tokens=(
                request.max_tokens
                if request.max_tokens is not None
                else role_cfg.max_tokens
            ),
            num_ctx=request.num_ctx if request.num_ctx is not None else role_cfg.num_ctx,
            response_format=request.response_format,
            think=effective_think,
            timeout=request.timeout if request.timeout is not None else role_cfg.timeout,
        )

        response = self.provider.generate(routed_request)

        if role == ModelRole.PLANNER and response.has_tool_calls:
            raise ModelResponseError(
                f"Planner model '{role_cfg.model}' returned tool calls, which are prohibited "
                "and cannot be dispatched in the planner role."
            )

        updates: Dict[str, Any] = {}
        if response.model is None or not str(response.model).strip():
            updates["model"] = role_cfg.model
        if updates:
            response = response.model_copy(update=updates)

        return response
