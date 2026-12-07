"""Comprehensive unit tests for BaseTool contract and ToolRegistry."""

from typing import Any, Dict
import pytest
from pydantic import BaseModel, ConfigDict, Field

from yok_ai.exceptions import (
    ToolArgumentError,
    ToolError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistrationError,
)
from yok_ai.tools.base import BaseTool
from yok_ai.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Test Fixture Dummy Tools
# ---------------------------------------------------------------------------

class EchoArgs(BaseModel):
    message: str = Field(..., description="Message to echo")
    repeat: int = Field(default=1, description="Number of times to repeat")


class EchoTool(BaseTool):
    name = "echo"
    description = "Echoes the provided message a given number of times."
    args_schema = EchoArgs

    def execute(self, message: str, repeat: int = 1) -> str:
        return message * repeat


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str


class StrictTool(BaseTool):
    name = "strict"
    description = "Strict tool rejecting extra arguments."
    args_schema = StrictArgs

    def execute(self, query: str) -> str:
        return f"Processed: {query}"


class EmptyArgs(BaseModel):
    pass


class FailingTool(BaseTool):
    name = "failing"
    description = "A tool that raises an unexpected exception."
    args_schema = EmptyArgs

    def execute(self) -> str:
        raise ValueError("Internal calculation failure")


class ExplicitToolErrorTool(BaseTool):
    name = "tool_err"
    description = "A tool that raises ToolExecutionError directly."
    args_schema = EmptyArgs

    def execute(self) -> str:
        raise ToolExecutionError("Direct tool execution failure")


class NonStringReturnTool(BaseTool):
    name = "bad_return"
    description = "A tool that returns an integer instead of a string."
    args_schema = EmptyArgs

    def execute(self) -> str:
        return 42  # type: ignore[return-value]


class KeyboardInterruptTool(BaseTool):
    name = "interrupt"
    description = "Raises KeyboardInterrupt."
    args_schema = EmptyArgs

    def execute(self) -> str:
        raise KeyboardInterrupt()


class SystemExitTool(BaseTool):
    name = "exit_tool"
    description = "Raises SystemExit."
    args_schema = EmptyArgs

    def execute(self) -> str:
        raise SystemExit(1)


# ---------------------------------------------------------------------------
# BaseTool Contract Tests
# ---------------------------------------------------------------------------

def test_basetool_cannot_be_instantiated_directly() -> None:
    """Verify that abstract BaseTool cannot be instantiated directly."""
    with pytest.raises(TypeError, match="Can't instantiate abstract class"):
        BaseTool()  # type: ignore[abstract]


def test_basetool_invalid_attributes_on_init() -> None:
    """Verify that a tool subclass with invalid or missing attributes fails initialization."""
    class IncompleteTool(BaseTool):
        name = ""
        description = "Some description"
        args_schema = EmptyArgs

        def execute(self) -> str:
            return "ok"

    with pytest.raises(ToolRegistrationError, match="name must be a non-empty string"):
        IncompleteTool()

    class WhitespaceNameTool(BaseTool):
        name = "  echo  "
        description = "Some description"
        args_schema = EmptyArgs

        def execute(self) -> str:
            return "ok"

    with pytest.raises(ToolRegistrationError, match="cannot have leading or trailing whitespace"):
        WhitespaceNameTool()

    class MissingDescTool(BaseTool):
        name = "valid_name"
        description = ""
        args_schema = EmptyArgs

        def execute(self) -> str:
            return "ok"

    with pytest.raises(ToolRegistrationError, match="description must be a non-empty string"):
        MissingDescTool()

    class InvalidSchemaTool(BaseTool):
        name = "valid_name"
        description = "valid description"
        args_schema = dict  # type: ignore[assignment]

        def execute(self) -> str:
            return "ok"

    with pytest.raises(ToolRegistrationError, match="args_schema must be a subclass of pydantic.BaseModel"):
        InvalidSchemaTool()


def test_tool_definition_generation() -> None:
    """Verify that definition produces a valid ToolDefinition matching FunctionDefinition schema."""
    tool = EchoTool()
    defn = tool.definition

    assert defn.type == "function"
    assert defn.function.name == "echo"
    assert defn.function.description == "Echoes the provided message a given number of times."
    assert "properties" in defn.function.parameters
    assert "message" in defn.function.parameters["properties"]
    assert "repeat" in defn.function.parameters["properties"]
    assert "message" in defn.function.parameters.get("required", [])


def test_pydantic_json_schema_derivation() -> None:
    """Verify that parameters property derives JSON schema from args_schema."""
    tool = EchoTool()
    params = tool.parameters

    assert params["type"] == "object"
    assert "message" in params["properties"]
    assert params["properties"]["message"]["type"] == "string"
    assert params["properties"]["repeat"]["type"] == "integer"


def test_validate_arguments_valid() -> None:
    """Verify valid arguments pass validation and return normalized values."""
    tool = EchoTool()
    validated = tool.validate_arguments({"message": "hello", "repeat": 2})
    assert validated == {"message": "hello", "repeat": 2}

    # Default values populated
    validated_default = tool.validate_arguments({"message": "world"})
    assert validated_default == {"message": "world", "repeat": 1}


def test_validate_arguments_non_dict_rejected() -> None:
    """Verify non-dict argument objects are rejected with ToolArgumentError."""
    tool = EchoTool()
    for bad_arg in ("not a dict", [1, 2], 42, None):
        with pytest.raises(ToolArgumentError, match="must be a dictionary"):
            tool.validate_arguments(bad_arg)


def test_validate_arguments_missing_required() -> None:
    """Verify missing required arguments raise ToolArgumentError."""
    tool = EchoTool()
    with pytest.raises(ToolArgumentError, match="Field required"):
        tool.validate_arguments({"repeat": 3})


def test_validate_arguments_type_mismatch() -> None:
    """Verify incompatible types raise ToolArgumentError."""
    tool = EchoTool()
    with pytest.raises(ToolArgumentError, match="Input should be a valid integer"):
        tool.validate_arguments({"message": "test", "repeat": "not_an_int"})


def test_validate_arguments_extra_forbidden() -> None:
    """Verify unexpected extra arguments are rejected when extra='forbid'."""
    tool = StrictTool()
    with pytest.raises(ToolArgumentError, match="Extra inputs are not permitted"):
        tool.validate_arguments({"query": "search term", "extra_param": 123})


# ---------------------------------------------------------------------------
# ToolRegistry Tests
# ---------------------------------------------------------------------------

def test_registry_successful_registration() -> None:
    """Verify registering a valid tool and checking has()."""
    registry = ToolRegistry()
    tool = EchoTool()

    assert not registry.has("echo")
    registry.register(tool)
    assert registry.has("echo")
    assert registry.get("echo") is tool


def test_registry_duplicate_registration_rejected() -> None:
    """Verify duplicate tool registration raises ToolRegistrationError."""
    registry = ToolRegistry()
    registry.register(EchoTool())

    with pytest.raises(ToolRegistrationError, match="already registered"):
        registry.register(EchoTool())


def test_registry_invalid_tool_rejected() -> None:
    """Verify registering non-BaseTool objects raises ToolRegistrationError."""
    registry = ToolRegistry()
    with pytest.raises(ToolRegistrationError, match="Expected instance of BaseTool"):
        registry.register("not a tool")  # type: ignore[arg-type]


def test_registry_lookup_success_and_failure() -> None:
    """Verify successful lookup and ToolNotFoundError for unknown tools."""
    registry = ToolRegistry()
    registry.register(EchoTool())

    assert registry.get("echo").name == "echo"

    with pytest.raises(ToolNotFoundError, match="Tool 'unknown' is not registered"):
        registry.get("unknown")

    with pytest.raises(ToolNotFoundError):
        registry.get("")


def test_registry_has_behavior() -> None:
    """Verify has() returns boolean cleanly for various inputs."""
    registry = ToolRegistry()
    registry.register(EchoTool())

    assert registry.has("echo") is True
    assert registry.has("nonexistent") is False
    assert registry.has("") is False
    assert registry.has(None) is False  # type: ignore[arg-type]


def test_registry_unregister() -> None:
    """Verify successful unregister and unregistering missing tools."""
    registry = ToolRegistry()
    registry.register(EchoTool())

    assert registry.unregister("echo") is True
    assert not registry.has("echo")
    assert registry.unregister("echo") is False
    assert registry.unregister("never_existed") is False


def test_registry_list_tools_order_and_immutability() -> None:
    """Verify list_tools preserves registration order and does not expose internal dict."""
    registry = ToolRegistry()
    tool1 = EchoTool()
    tool2 = StrictTool()

    registry.register(tool1)
    registry.register(tool2)

    tools = registry.list_tools()
    assert tools == [tool1, tool2]

    # Modifying the returned list should not affect the registry
    tools.pop()
    assert len(registry.list_tools()) == 2


def test_registry_get_definitions() -> None:
    """Verify get_definitions exports ToolDefinition instances in registration order."""
    registry = ToolRegistry()
    registry.register(EchoTool())
    registry.register(StrictTool())

    definitions = registry.get_definitions()
    assert len(definitions) == 2
    assert definitions[0].function.name == "echo"
    assert definitions[1].function.name == "strict"


def test_registry_execute_success() -> None:
    """Verify executing a tool through the registry returns the string result."""
    registry = ToolRegistry()
    registry.register(EchoTool())

    result = registry.execute("echo", {"message": "hello ", "repeat": 3})
    assert result == "hello hello hello "


def test_registry_execute_argument_validation() -> None:
    """Verify execute performs argument validation before calling tool."""
    registry = ToolRegistry()
    registry.register(EchoTool())

    with pytest.raises(ToolArgumentError, match="Field required"):
        registry.execute("echo", {})


def test_registry_execute_unknown_tool() -> None:
    """Verify executing an unknown tool raises ToolNotFoundError."""
    registry = ToolRegistry()
    with pytest.raises(ToolNotFoundError, match="Tool 'missing' is not registered"):
        registry.execute("missing", {"message": "hi"})


def test_registry_unknown_tool_lists_available_tools() -> None:
    """Verify ToolNotFoundError lists available registered tools when tools are present."""
    registry = ToolRegistry()
    registry.register(EchoTool())
    with pytest.raises(ToolNotFoundError, match="Registered tools: echo") as exc_info:
        registry.get("nonexistent_tool")
    assert "echo" in str(exc_info.value)


def test_registry_execute_runtime_failure_converted() -> None:
    """Verify unexpected runtime exceptions are converted to ToolExecutionError preserving cause."""
    registry = ToolRegistry()
    registry.register(FailingTool())

    with pytest.raises(ToolExecutionError, match="Internal calculation failure") as exc_info:
        registry.execute("failing", {})

    assert isinstance(exc_info.value.cause, ValueError)
    assert exc_info.value.__cause__ is exc_info.value.cause


def test_registry_execute_direct_tool_error_propagated() -> None:
    """Verify existing ToolError subclasses are re-raised directly without re-wrapping."""
    registry = ToolRegistry()
    registry.register(ExplicitToolErrorTool())

    with pytest.raises(ToolExecutionError) as exc_info:
        registry.execute("tool_err", {})

    assert exc_info.value.message == "Direct tool execution failure"
    assert exc_info.value.cause is None  # Not wrapped


def test_registry_execute_non_string_result_rejected() -> None:
    """Verify tools returning non-string results raise ToolExecutionError."""
    registry = ToolRegistry()
    registry.register(NonStringReturnTool())

    with pytest.raises(ToolExecutionError, match="returned non-string result of type 'int'"):
        registry.execute("bad_return", {})


def test_registry_execute_signal_exceptions_propagate() -> None:
    """Verify KeyboardInterrupt and SystemExit propagate unhindered."""
    registry = ToolRegistry()
    registry.register(KeyboardInterruptTool())
    registry.register(SystemExitTool())

    with pytest.raises(KeyboardInterrupt):
        registry.execute("interrupt", {})

    with pytest.raises(SystemExit) as exit_info:
        registry.execute("exit_tool", {})
    assert exit_info.value.code == 1

