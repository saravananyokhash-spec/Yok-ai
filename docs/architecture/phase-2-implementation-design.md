# Phase 2 — Implementation Design: CLI & Local Model Foundation

---

## 1. Executive Summary & Scope

In Phase 1, we established the requirements and high-level architecture for **YOK AI**, a native Python-based AI coding agent.

Phase 2 defines the detailed technical design for the **CLI Developer Interface** and the **Local Model Foundation (Ollama with Qwen2.5-Coder 3B)**. In accordance with project constraints:

- We do **not** implement all eight company requirements in this phase.
- The execution loop, workspace inspection, file editing, and shell execution tools will be integrated in subsequent phases on top of this foundation.
- Application code implementation is strictly deferred until this design document receives human approval.
- Model compatibility with structured tool calling will be **empirically validated** via test fixtures rather than assumed.

---

## 2. Dependency Analysis & Minimal Tech Stack

To prevent architectural bloat and keep the agent maintainable, every proposed dependency is strictly audited:

| Dependency | Purpose | Justification & Why Necessary | Rejected Alternatives |
|---|---|---|---|
| **Python 3.10+** (Active: 3.12.10) | Core runtime | Standard modern Python with native type union syntax (`X \| Y`), pattern matching, and performance enhancements. | Python <3.10 (lacks modern typing features). |
| **`httpx`** (or `requests`) | HTTP client for Ollama API | Provides clean, robust synchronous and asynchronous HTTP communication with Ollama's REST endpoints (`/api/chat`, `/api/tags`), supporting strict timeouts and streaming responses. | Standard `urllib` (too verbose for streaming/json/timeout handling); heavy SDK wrappers (unnecessary abstraction). |
| **`pydantic` (v2)** | Data validation & schemas | Enforces strict type boundaries for messages, tool declarations, JSON Schema generation, and configuration validation. Crucial for structured tool calling. | Standard `dataclasses` (lack automated JSON Schema generation and deep runtime validation needed for LLM tool calling). |
| **`click`** (or `argparse`) | CLI interface runner | Standard, declarative CLI framework providing structured subcommands (`run`, `test-model`, `config`), colored formatting, and clean error exits. | `argparse` (cumbersome for nested subcommands); `typer` (extra wrapper layer over click). |
| **`pytest` & `pytest-mock`** | Test suite runner | Industrial-standard test framework for unit and integration testing. | `unittest` (excessive boilerplate). |

### Explicitly Excluded Dependencies (Why They Are Omitted)
- **FastAPI / Flask**: The agent is a developer CLI tool, not a web server. Web layers introduce unnecessary network attack surface and deployment overhead.
- **LangChain / AutoGen / CrewAI**: These frameworks obscure the execution loop, change APIs frequently, and violate the capstone requirement to build the agent from first principles.
- **ChromaDB / Pinecone / Faiss**: Vector databases are premature optimization. File inspection and local search suffice for MVP coding tasks.
- **Ollama Python SDK (`ollama-python`)**: Writing direct HTTP client calls against Ollama's REST API ensures our `LLMProvider` interface remains provider-agnostic and makes migration to OpenAI/Gemini/Anthropic straightforward.

---

## 3. Python Package Structure

The project will follow a clean `src/` layout:

```
YOK AI/
│
├── docs/
│   ├── requirements.md
│   ├── architecture/
│   │   ├── initial-architecture.md
│   │   └── phase-2-implementation-design.md
│
├── src/
│   └── yok_ai/
│       ├── __init__.py               # Package metadata (__version__)
│       ├── __main__.py               # python -m yok_ai entry point
│       ├── cli.py                    # CLI command declarations (click group)
│       ├── config.py                 # Configuration loader (dataclass/pydantic)
│       ├── exceptions.py             # Custom domain exceptions
│       │
│       ├── llm/                      # LLM Provider Abstraction Subsystem
│       │   ├── __init__.py           # Factory method (get_provider)
│       │   ├── base.py               # Abstract Base Class LLMProvider
│       │   ├── types.py              # Normalized Message, ToolCall, Response schemas
│       │   └── providers/
│       │       ├── __init__.py
│       │       └── ollama_provider.py # Native Ollama HTTP provider
│       │
│       ├── tools/                    # Tool subsystem (Interface stubs for Phase 3)
│       │   ├── __init__.py
│       │   └── base.py               # Base tool definition & schema generator
│       │
│       └── agent/                    # Agent orchestration (Interface stubs for Phase 3)
│           ├── __init__.py
│           └── state.py              # Context & trajectory state tracking
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                   # Shared pytest fixtures (mocks, sample payloads)
│   ├── unit/
│   │   ├── test_config.py            # Configuration validation tests
│   │   ├── test_llm_types.py         # Serialization & schema generation tests
│   │   └── test_ollama_provider.py   # Mocked Ollama API client unit tests
│   └── integration/
│       └── test_ollama_compatibility.py # Live test for Ollama + Qwen2.5-Coder 3B
│
├── pyproject.toml                    # Build configuration, metadata & dependencies
├── pytest.ini                        # Pytest configuration
└── README.md                         # Project documentation and quickstart
```

---

## 4. Responsibility of Each Module

| Module | Responsibility | Public Interface / Key Functions |
|---|---|---|
| `yok_ai/cli.py` | Developer CLI entry point; handles user input, option flags, formatted terminal output, and error status exits. | `cli()`, `test_model_cmd()`, `run_cmd()`, `config_cmd()` |
| `yok_ai/config.py` | Loads and validates configuration settings from environment variables, config files, and defaults. | `Settings`, `load_settings()` |
| `yok_ai/exceptions.py` | Defines domain-specific exception taxonomy to avoid unhandled runtime crashes. | `YokAIError`, `LLMProviderError`, `OllamaConnectionError`, `ModelNotFoundError`, `ToolCallParseError` |
| `yok_ai/llm/types.py` | Defines provider-neutral data models for requests, responses, roles, tool schemas, and tool calls. | `Message`, `Role`, `ToolDefinition`, `ToolCall`, `ModelResponse`, `ModelCapabilities` |
| `yok_ai/llm/base.py` | Abstract Base Class contract that every model provider must implement. Decouples the agent from Ollama. | `LLMProvider.generate()`, `LLMProvider.check_health()`, `LLMProvider.get_capabilities()` |
| `yok_ai/llm/providers/ollama_provider.py` | Direct HTTP adapter for Ollama REST API (`/api/chat`, `/api/tags`). Translates agnostic schemas to/from Ollama JSON. | `OllamaProvider(settings)` |
| `yok_ai/llm/__init__.py` | Provider factory returning the configured `LLMProvider` instance based on configuration. | `get_llm_provider(settings: Settings) -> LLMProvider` |

---

## 5. LLM Provider Interface Design

To ensure strict provider independence, the agent core interacts only with the `LLMProvider` abstract base class. Switching from Ollama to Gemini, OpenAI, or Anthropic requires zero modifications to the agent controller.

```mermaid
classDiagram
    class LLMProvider {
        <<abstract>>
        +check_health() bool
        +get_capabilities() ModelCapabilities
        +generate(messages: list[Message], tools: list[ToolDefinition], options: GenerationOptions) ModelResponse
    }

    class OllamaProvider {
        -Settings settings
        -Client http_client
        +check_health() bool
        +get_capabilities() ModelCapabilities
        +generate(messages: list[Message], tools: list[ToolDefinition], options: GenerationOptions) ModelResponse
        -_translate_messages(messages) list
        -_translate_tools(tools) list
        -_parse_response(raw_json) ModelResponse
    }

    class OpenAIProvider {
        <<future>>
        +generate(...) ModelResponse
    }

    class GeminiProvider {
        <<future>>
        +generate(...) ModelResponse
    }

    LLMProvider <|-- OllamaProvider
    LLMProvider <|-- OpenAIProvider
    LLMProvider <|-- GeminiProvider
```

### 5.1 Abstract Base Class Contract (`src/yok_ai/llm/base.py`)

```python
from abc import ABC, abstractmethod
from typing import Sequence
from yok_ai.llm.types import (
    Message,
    ToolDefinition,
    ModelResponse,
    ModelCapabilities,
    GenerationOptions
)

class LLMProvider(ABC):
    """Abstract interface defining required behavior for any LLM backend."""

    @abstractmethod
    def check_health(self) -> bool:
        """Verify provider is running and reachable."""
        pass

    @abstractmethod
    def get_capabilities(self) -> ModelCapabilities:
        """Return model metadata (e.g. context window size, tool support)."""
        pass

    @abstractmethod
    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition] | None = None,
        options: GenerationOptions | None = None,
    ) -> ModelResponse:
        """
        Execute a completion request with optional tool declarations.
        
        Must return a normalized ModelResponse containing either text content
        or one or more structured ToolCall requests.
        """
        pass
```

---

## 6. Model Request & Response Data Structures (`src/yok_ai/llm/types.py`)

All data structures use Pydantic v2 models to guarantee validation and JSON serialization:

```python
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

class FunctionCall(BaseModel):
    name: str = Field(..., description="Name of the function to call")
    arguments: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Parsed JSON dictionary of arguments"
    )

class ToolCall(BaseModel):
    id: str = Field(default="", description="Unique identifier for the tool call")
    type: str = Field(default="function")
    function: FunctionCall

class Message(BaseModel):
    role: Role
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None  # Populated when role == TOOL

class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON Schema definition of parameters

class ToolDefinition(BaseModel):
    type: str = "function"
    function: FunctionDefinition

class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ModelResponse(BaseModel):
    content: Optional[str] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)
    finish_reason: str = "stop"  # "stop", "tool_calls", "length"
    usage: Optional[TokenUsage] = None
    raw_response: Optional[Dict[str, Any]] = None

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0

class ModelCapabilities(BaseModel):
    model_name: str
    supports_structured_tools: bool
    context_window: int = 32768
```

---

## 7. Ollama Provider Implementation Design (`ollama_provider.py`)

Ollama provides a native `/api/chat` endpoint supporting tools formatted identically to the OpenAI tool specification.

### 7.1 Protocol Translation

#### Outgoing Request to `POST /api/chat`:
```json
{
  "model": "qwen2.5-coder:3b",
  "messages": [
    {"role": "system", "content": "You are a coding agent..."},
    {"role": "user", "content": "Read file main.py"}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read file contents",
        "parameters": {
          "type": "object",
          "properties": {
            "path": {"type": "string", "description": "Path to file"}
          },
          "required": ["path"]
        }
      }
    }
  ],
  "stream": false,
  "options": {
    "temperature": 0.0
  }
}
```

#### Incoming Response from Ollama:
```json
{
  "model": "qwen2.5-coder:3b",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "function": {
          "name": "read_file",
          "arguments": {
            "path": "main.py"
          }
        }
      }
    ]
  },
  "done": true,
  "prompt_eval_count": 142,
  "eval_count": 28
}
```

#### Normalization:
The provider converts Ollama's `message.tool_calls` into our normalized `List[ToolCall]`. If Ollama returns tool arguments as a raw JSON string, the adapter parses it into a typed dictionary and raises `ToolCallParseError` if JSON is corrupted.

---

## 8. Configuration Management (`src/yok_ai/config.py`)

Configuration follows a 3-tier hierarchy:
1. **Defaults**: Sane out-of-the-box defaults.
2. **Environment Variables**: Prefixed with `YOK_` (e.g., `YOK_OLLAMA_BASE_URL`).
3. **CLI Flags**: Command-line arguments override environment and defaults.

```python
from pydantic import BaseModel, Field
from pathlib import Path
import os

class Settings(BaseModel):
    # LLM Settings
    llm_provider: str = Field(default="ollama")
    model_name: str = Field(default="qwen2.5-coder:3b")
    ollama_base_url: str = Field(default="http://localhost:11434")
    request_timeout_seconds: float = Field(default=60.0)
    temperature: float = Field(default=0.0)
    
    # Execution Guardrails
    max_iterations: int = Field(default=15)
    command_timeout_seconds: int = Field(default=30)
    
    # Workspace Boundary
    workspace_root: Path = Field(default_factory=Path.cwd)
```

---

## 9. CLI Command Design (`src/yok_ai/cli.py`)

Using `click`, the CLI provides three primary commands for Phase 2:

```
$ yok-ai --help
Usage: yok-ai [OPTIONS] COMMAND [ARGS]...

  YOK AI — Autonomous AI Coding Agent

Options:
  --version  Show the version and exit.
  --help     Show this message and exit.

Commands:
  test-model  Validate local Ollama connection and structured tool calling.
  config      Display active configuration and environment status.
  run         Run an autonomous agent coding task (Phase 3+).
```

### 9.1 `yok-ai test-model` Specification
This command is the critical verification gate for Phase 2:
1. Pings `http://localhost:11434/api/tags` to verify Ollama daemon is active.
2. Checks if `qwen2.5-coder:3b` is present in local models. If not, outputs a clear instruction: `Run: ollama pull qwen2.5-coder:3b`.
3. Dispatches an end-to-end synthetic tool-calling test to verify Qwen2.5-Coder 3B correctly triggers a function call.
4. Outputs status:
   ```
   [✓] Ollama daemon reachable at http://localhost:11434
   [✓] Model 'qwen2.5-coder:3b' is installed
   [✓] Synthetic tool call dispatched: 'get_weather(city="Tokyo")'
   [✓] Model successfully returned structured tool call:
       - Function: get_weather
       - Arguments: {"city": "Tokyo"}
   [SUCCESS] Model foundation and structured tool calling are operational!
   ```

---

## 10. Error Handling Strategy (`src/yok_ai/exceptions.py`)

A structured hierarchy prevents unhandled tracebacks from leaking to the developer:

```mermaid
classDiagram
    class YokAIError {
        +message: str
    }
    class ConfigurationError
    class LLMProviderError
    class OllamaConnectionError
    class ModelNotFoundError
    class ToolCallParseError
    class ExecutionTimeoutError

    YokAIError <|-- ConfigurationError
    YokAIError <|-- LLMProviderError
    LLMProviderError <|-- OllamaConnectionError
    LLMProviderError <|-- ModelNotFoundError
    LLMProviderError <|-- ToolCallParseError
    YokAIError <|-- ExecutionTimeoutError
```

### Actionable Failure Messages
- **Connection Refused**: If Ollama daemon is stopped:
  > `[ERROR] Cannot connect to Ollama at http://localhost:11434.`  
  > `Action: Ensure Ollama is running on your machine (e.g., launch Ollama from Start Menu or run 'ollama serve').`
- **Model Missing**: If candidate model is not downloaded:
  > `[ERROR] Model 'qwen2.5-coder:3b' not found in local Ollama library.`  
  > `Action: Run 'ollama pull qwen2.5-coder:3b' in your terminal and retry.`
- **Unstructured / Corrupted Tool Output**: If model emits plain text instead of JSON:
  > The provider detects the missing tool call and raises `ToolCallParseError`, which the future agent controller will feed back as a system clarification rather than crashing.

---

## 11. Testing Strategy

### 11.1 Unit Tests (Mocked API)
Located in `tests/unit/`:
- `test_config.py`: Verifies default overrides, environment variable binding, and path resolutions.
- `test_llm_types.py`: Validates Pydantic serialization of `Message`, `ToolCall`, and `ToolDefinition`.
- `test_ollama_provider.py`: Uses `pytest-mock` or `httpx_mock` to simulate Ollama responses without needing a running server:
  - Standard text completion.
  - Single tool call return.
  - Multiple parallel tool calls.
  - Connection error simulation.
  - HTTP 500 error handling.

### 11.2 Integration Test: Live Ollama Tool-Calling Compatibility
Located in `tests/integration/test_ollama_compatibility.py`:
- Marked with `@pytest.mark.integration`.
- Executes a live request against Ollama with Qwen2.5-Coder 3B:
  ```python
  def test_qwen_tool_calling_compatibility():
      provider = OllamaProvider(Settings(model_name="qwen2.5-coder:3b"))
      
      # 1. Define synthetic tool
      test_tool = ToolDefinition(
          function=FunctionDefinition(
              name="get_file_size",
              description="Get the size of a file in bytes",
              parameters={
                  "type": "object",
                  "properties": {
                      "filename": {"type": "string", "description": "Path to file"}
                  },
                  "required": ["filename"]
              }
          )
      )
      
      # 2. Issue prompt specifically prompting tool use
      messages = [
          Message(role=Role.USER, content="Check the size of 'src/main.py'")
      ]
      
      response = provider.generate(messages=messages, tools=[test_tool])
      
      # 3. Empirically verify structured output
      assert response.has_tool_calls, "Model failed to produce a structured tool call"
      assert response.tool_calls[0].function.name == "get_file_size"
      assert response.tool_calls[0].function.arguments.get("filename") == "src/main.py"
  ```

---

## 12. Windows-Specific Setup & Verification Instructions

Because the host operating system is **Windows**, the following procedures are designed specifically for PowerShell:

### 12.1 Ollama Status on Host
- **Verified status**: Ollama `v0.34.2` is already installed on the host.
- **Model Check**: Existing local model list includes `qwen2.5:3b`.
- **Target Model Setup**:
  To pull the specific coding variant:
  ```powershell
  ollama pull qwen2.5-coder:3b
  ```

### 12.2 Python Virtual Environment Setup
In PowerShell at `d:\YOK AI`:
```powershell
# 1. Create a clean virtual environment
python -m venv .venv

# 2. Activate the virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip
```

### 12.3 Windows Path & Subprocess Nuances
1. **Backslash vs Forward Slash**: All internal tool paths will use Python's `pathlib.Path` to remain agnostic. Windows backslashes (`\`) will be resolved transparently.
2. **Line Endings (`\r\n`)**: File inspection and write tools must preserve or normalize LF/CRLF to prevent spurious git diffs.
3. **Shell Execution**: In future shell execution tools, commands will be invoked using `powershell.exe -NoProfile -NonInteractive -Command "<cmd>"` or `cmd.exe /c` with explicit timeout guards.

---

## 13. Summary of Deliverables for Phase 2 Implementation

Upon receiving human approval, Phase 2 implementation will produce:
1. `pyproject.toml` with minimal required dependencies (`httpx`, `pydantic`, `click`, `pytest`).
2. Virtual environment activation and package installation in editable mode (`pip install -e .`).
3. Core domain modules: `exceptions.py`, `config.py`, `llm/types.py`, `llm/base.py`, and `llm/providers/ollama_provider.py`.
4. CLI implementation: `cli.py` with `test-model`, `config`, and `run` command stubs.
5. Verification suite: Unit tests and the live `test_ollama_compatibility.py` validation.

