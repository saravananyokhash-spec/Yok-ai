"""Provider-independent Tool Registry for YOK AI."""

import time
from typing import Any, Dict, List, Optional

from yok_ai.exceptions import (
    ToolArgumentError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistrationError,
    WorkspaceSecurityError,
)
from yok_ai.llm.types import ToolDefinition
from yok_ai.tools.base import BaseTool
from yok_ai.tools.results import ToolErrorCategory, ToolExecutionOutcome


class ToolRegistry:
    """Central registry managing tool registration, lookup, schema export, and execution."""

    def __init__(self) -> None:
        """Initialize an empty ToolRegistry."""
        self._tools: Dict[str, BaseTool] = {}
        self.last_result: Optional[ToolExecutionOutcome] = None

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance in the registry.

        Args:
            tool: BaseTool instance to register.

        Raises:
            ToolRegistrationError: If tool is invalid, duplicate, or fails definition validation.
        """
        if not isinstance(tool, BaseTool):
            raise ToolRegistrationError(
                f"Expected instance of BaseTool, got {type(tool).__name__}."
            )

        name = tool.name
        if not isinstance(name, str) or not name.strip():
            raise ToolRegistrationError("Tool name must be a non-empty string.")
        if name != name.strip():
            raise ToolRegistrationError(
                f"Tool name '{name}' cannot have leading or trailing whitespace."
            )

        if not isinstance(tool.description, str) or not tool.description.strip():
            raise ToolRegistrationError(
                f"Tool '{name}' description must be a non-empty string."
            )

        # Validate that the tool can produce a valid ToolDefinition
        try:
            _ = tool.definition
        except Exception as err:
            raise ToolRegistrationError(
                f"Tool '{name}' definition validation failed: {err}",
                cause=err,
            ) from err

        if name in self._tools:
            raise ToolRegistrationError(f"Tool '{name}' is already registered.")

        self._tools[name] = tool

    def unregister(self, name: str) -> bool:
        """Unregister a tool by name.

        Args:
            name: Name of the tool to remove.

        Returns:
            True if the tool was removed, False if it was not registered.
        """
        if not isinstance(name, str) or not name.strip():
            return False
        return self._tools.pop(name.strip(), None) is not None

    def get(self, name: str) -> BaseTool:
        """Retrieve a registered tool by name.

        Args:
            name: Unique name of the tool.

        Returns:
            The registered BaseTool instance.

        Raises:
            ToolNotFoundError: If the tool is not registered.
        """
        if not isinstance(name, str) or not name.strip() or name.strip() not in self._tools:
            if self._tools:
                available = ", ".join(sorted(self._tools.keys()))
                raise ToolNotFoundError(
                    f"Tool '{name}' is not registered. Registered tools: {available}."
                )
            raise ToolNotFoundError(f"Tool '{name}' is not registered.")
        return self._tools[name.strip()]

    def has(self, name: str) -> bool:
        """Check whether a tool is registered by name.

        Args:
            name: Tool name to check.

        Returns:
            True if registered, False otherwise.
        """
        if not isinstance(name, str) or not name.strip():
            return False
        return name.strip() in self._tools

    def list_tools(self) -> List[BaseTool]:
        """Return a defensive list of all registered tool instances in registration order."""
        return list(self._tools.values())

    def get_definitions(self) -> List[ToolDefinition]:
        """Export standardized ToolDefinition instances for all registered tools."""
        return [tool.definition for tool in self._tools.values()]

    @staticmethod
    def _classify_exception(err: Exception) -> ToolErrorCategory:
        """Classify ToolError exceptions into normalized ToolErrorCategory values."""
        if isinstance(err, ToolNotFoundError):
            return ToolErrorCategory.NOT_FOUND
        if isinstance(err, ToolArgumentError):
            return ToolErrorCategory.ARGUMENT_ERROR
        if isinstance(err, WorkspaceSecurityError):
            return ToolErrorCategory.SECURITY_ERROR
        msg = str(err).lower()
        if "timed out" in msg or "timeout" in msg:
            return ToolErrorCategory.TIMEOUT
        if "syntax" in msg:
            return ToolErrorCategory.SYNTAX_ERROR
        if "not found" in msg or "does not exist" in msg:
            return ToolErrorCategory.NOT_FOUND
        if "failed to launch" in msg or "executable not found" in msg:
            return ToolErrorCategory.LAUNCH_FAILURE
        if isinstance(err, ToolExecutionError):
            return ToolErrorCategory.EXECUTION_ERROR
        return ToolErrorCategory.UNKNOWN

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        """Resolve a tool, validate arguments, invoke execution, and return string result.

        Args:
            name: Tool name to invoke.
            arguments: Dictionary of arguments for the tool.

        Returns:
            String output of the tool execution.

        Raises:
            ToolNotFoundError: If the tool is not registered.
            ToolArgumentError: If arguments fail schema validation.
            ToolExecutionError: If execution fails or returns a non-string result.
        """
        started = time.monotonic()
        path_arg = arguments.get("path") if isinstance(arguments, dict) else None
        path_str = str(path_arg) if path_arg is not None else None
        tool: Optional[BaseTool] = None

        try:
            tool = self.get(name)
            setattr(tool, "_last_outcome_meta", None)
            validated_kwargs = tool.validate_arguments(arguments)
            result = tool.execute(**validated_kwargs)
        except (KeyboardInterrupt, SystemExit):
            raise
        except ToolError as err:
            duration = max(0.0, time.monotonic() - started)
            tool_meta = getattr(tool, "_last_outcome_meta", None) if tool is not None else None
            meta_dict = dict(tool_meta) if isinstance(tool_meta, dict) else {}
            cat_override = meta_dict.pop("error_category", None)
            category = (
                cat_override
                if isinstance(cat_override, ToolErrorCategory)
                else self._classify_exception(err)
            )
            self.last_result = ToolExecutionOutcome(
                tool_name=tool.name if tool is not None else str(name),
                success=False,
                output="",
                error_category=category,
                error_message=str(err),
                path=meta_dict.pop("path", path_str),
                exit_code=meta_dict.pop("exit_code", None),
                duration_seconds=duration,
                truncated=bool(meta_dict.pop("truncated", False)),
                syntax_status=meta_dict.pop("syntax_status", None),
                metadata=meta_dict,
            )
            raise
        except Exception as err:
            duration = max(0.0, time.monotonic() - started)
            wrapped = ToolExecutionError(
                f"Tool '{tool.name if tool else name}' execution failed: {err}",
                cause=err,
            )
            self.last_result = ToolExecutionOutcome(
                tool_name=tool.name if tool is not None else str(name),
                success=False,
                output="",
                error_category=ToolErrorCategory.EXECUTION_ERROR,
                error_message=str(wrapped),
                path=path_str,
                duration_seconds=duration,
            )
            raise wrapped from err

        duration = max(0.0, time.monotonic() - started)
        if not isinstance(result, str):
            err_msg = f"Tool '{tool.name}' returned non-string result of type '{type(result).__name__}'."
            self.last_result = ToolExecutionOutcome(
                tool_name=tool.name,
                success=False,
                output="",
                error_category=ToolErrorCategory.EXECUTION_ERROR,
                error_message=err_msg,
                path=path_str,
                duration_seconds=duration,
            )
            raise ToolExecutionError(err_msg)

        tool_meta = getattr(tool, "_last_outcome_meta", None)
        meta_dict = dict(tool_meta) if isinstance(tool_meta, dict) else {}
        self.last_result = ToolExecutionOutcome(
            tool_name=tool.name,
            success=True,
            output=result,
            error_category=ToolErrorCategory.NONE,
            path=meta_dict.pop("path", path_str),
            approval_decision=meta_dict.pop("approval_decision", None),
            exit_code=meta_dict.pop("exit_code", None),
            duration_seconds=duration,
            truncated=bool(meta_dict.pop("truncated", False)),
            syntax_status=meta_dict.pop("syntax_status", None),
            metadata=meta_dict,
        )
        return result

    def execute_structured(
        self,
        name: str,
        arguments: Dict[str, Any],
        *,
        raise_on_error: bool = False,
    ) -> ToolExecutionOutcome:
        """Execute a tool and return a structured ToolExecutionOutcome instance."""
        try:
            self.execute(name, arguments)
            assert self.last_result is not None
            return self.last_result
        except ToolError:
            if raise_on_error:
                raise
            assert self.last_result is not None
            return self.last_result

