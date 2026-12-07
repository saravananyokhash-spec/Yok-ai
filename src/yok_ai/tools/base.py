"""Abstract base contract for YOK AI tools."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

from pydantic import BaseModel, ValidationError

from yok_ai.exceptions import ToolArgumentError, ToolRegistrationError
from yok_ai.llm.types import FunctionDefinition, ToolDefinition


class BaseTool(ABC):
    """Abstract base class defining the contract for all tools in YOK AI.

    Subclasses must declare `name`, `description`, and a Pydantic `args_schema`
    subclass, and implement the synchronous `execute(**kwargs) -> str` method.
    """

    name: str = ""
    description: str = ""
    args_schema: Optional[Type[BaseModel]] = None

    def __init__(
        self,
        name: Optional[str] = None,
        description: Optional[str] = None,
        args_schema: Optional[Type[BaseModel]] = None,
    ) -> None:
        """Initialize the tool, allowing optional attribute overrides.

        Validates that name, description, and args_schema are populated and valid.
        """
        if name is not None:
            self.name = name
        if description is not None:
            self.description = description
        if args_schema is not None:
            self.args_schema = args_schema

        self._validate_contract()

    def _validate_contract(self) -> None:
        """Validate that the tool contract attributes are properly defined."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ToolRegistrationError("Tool name must be a non-empty string.")
        if self.name != self.name.strip():
            raise ToolRegistrationError(
                f"Tool name '{self.name}' cannot have leading or trailing whitespace."
            )

        if not isinstance(self.description, str) or not self.description.strip():
            raise ToolRegistrationError("Tool description must be a non-empty string.")

        if self.args_schema is None or not (
            isinstance(self.args_schema, type) and issubclass(self.args_schema, BaseModel)
        ):
            raise ToolRegistrationError(
                f"Tool '{self.name}' args_schema must be a subclass of pydantic.BaseModel."
            )

    @property
    def parameters(self) -> Dict[str, Any]:
        """Derive JSON Schema from the tool's Pydantic args_schema."""
        if self.args_schema is None:
            raise ToolArgumentError(f"Tool '{self.name}' has no args_schema defined.")
        return self.args_schema.model_json_schema()

    @property
    def definition(self) -> ToolDefinition:
        """Generate standardized ToolDefinition for LLM request advertising."""
        try:
            return ToolDefinition(
                type="function",
                function=FunctionDefinition(
                    name=self.name,
                    description=self.description,
                    parameters=self.parameters,
                ),
            )
        except ValidationError as err:
            raise ToolRegistrationError(
                f"Failed to generate valid ToolDefinition for '{self.name}': {err}",
                cause=err,
            ) from err

    def validate_arguments(self, arguments: Any) -> Dict[str, Any]:
        """Validate raw arguments against args_schema before execution.

        Args:
            arguments: Dictionary of arguments supplied by the caller/LLM.

        Returns:
            Normalized dictionary of validated arguments.

        Raises:
            ToolArgumentError: If arguments fail type or schema validation.
        """
        if not isinstance(arguments, dict):
            raise ToolArgumentError(
                f"Arguments for tool '{self.name}' must be a dictionary, got {type(arguments).__name__}."
            )

        if self.args_schema is None:
            raise ToolArgumentError(f"Tool '{self.name}' has no args_schema defined.")

        try:
            validated_model = self.args_schema.model_validate(arguments)
            return validated_model.model_dump()
        except ValidationError as err:
            allowed_fields = sorted(self.args_schema.model_fields.keys())
            required_fields = sorted(
                name
                for name, field in self.args_schema.model_fields.items()
                if field.is_required()
            )
            contract_hint = (
                f"Allowed parameters: {allowed_fields or ['<none>']}; "
                f"Required parameters: {required_fields or ['<none>']}."
            )
            raise ToolArgumentError(
                f"Invalid arguments for tool '{self.name}': {err}\n{contract_hint}",
                cause=err,
            ) from err

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """Execute the tool with validated arguments and return output as a string.

        Args:
            **kwargs: Validated keyword arguments matching args_schema fields.

        Returns:
            String output of the tool execution.

        Raises:
            ToolExecutionError: If execution fails.
        """
        pass

