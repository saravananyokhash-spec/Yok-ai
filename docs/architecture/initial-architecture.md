# Initial Architecture Specification: AI Coding Agent

---

## 1. Architectural Principles & Philosophy

The architecture of this AI Coding Agent is guided by four foundational principles:

1. **First-Principles Simplicity**: Avoid heavy third-party agent frameworks that obscure the control flow. The agentic loop is directly implemented in transparent, inspectable code.
2. **Deterministic Control Loop**: The outer loop controls execution, error boundaries, state persistence, and safety limits. The LLM acts purely as a reasoning and action-selection engine within this loop.
3. **Pluggable & Extensible Tool Subsystem**: All agent interactions with the external world (filesystem, terminal, compilers) are mediated via standardized tool interfaces with strict schema contracts.
4. **Safety & Ground-Truth Verification**: The agent does not assume code works based on LLM intuition. Every code modification must be verifiable via runtime feedback (shell commands, tests, linters).

---

## 2. High-Level System Architecture

The system consists of six decoupled modules:

```
+-----------------------------------------------------------------------------------+
|                                  USER / DEVELOPER                                 |
+-----------------------------------------------------------------------------------+
                                          | Task Prompt & Options
                                          v
+-----------------------------------------------------------------------------------+
|                               CLI / INTERFACE RUNNER                              |
|   - Parses CLI arguments                                                          |
|   - Renders step-by-step agent thoughts, tool calls, and outputs                   |
|   - Displays final task summary and status                                        |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                           AGENT ORCHESTRATOR / CONTROLLER                         |
|   - Manages the Sense-Think-Act-Evaluate execution loop                           |
|   - Evaluates termination conditions (done flag, max iterations, errors)          |
|   - Coordinates between LLM Client, Context Engine, and Tool Registry            |
+-----------------------------------------------------------------------------------+
       |                                   |                                  |
       | Query / Response                  | Manage History                   | Dispatch Call
       v                                   v                                  v
+---------------------+     +----------------------------+     +--------------------+
|  MODEL API ADAPTER  |     |   CONTEXT & MEMORY ENGINE  |     |   TOOL REGISTRY    |
| - Provider Client   |     | - System Prompt Assembly   |     | - Schema Exporter  |
| - Tool Call Format  |     | - Message History Buffer   |     | - Tool Validator   |
| - Rate & Error Retry|     | - Tool Result Injection    |     | - Dispatch Router  |
+---------------------+     +----------------------------+     +--------------------+
                                                                          |
                                      +-----------------------------------+
                                      |
       +------------------------------+-------------------------------+
       |                                                              |
       v                                                              v
+----------------------------------+         +-------------------------------------+
|         FILESYSTEM TOOLS         |         |             SHELL TOOL              |
|  - list_directory(path)          |         |  - run_command(command, timeout)    |
|  - read_file(path, start, end)   |         |  - Sandboxed working directory      |
|  - write_file(path, content)     |         |  - Captured stdout, stderr, code    |
+----------------------------------+         +-------------------------------------+
       |                                                              |
       +------------------------------+-------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------------+
|                               WORKSPACE ENVIRONMENT                               |
|                     (Source Code, Tests, Compilers, Linters)                      |
+-----------------------------------------------------------------------------------+
```

---

## 3. Essential Component Breakdown

### 3.1 CLI / Interface Runner (`cli.py` or entry point)
- **Role**: Entry point for developer invocation.
- **Responsibilities**:
  - Accept user prompt (e.g., `agent run "Fix bug in test_auth.py"`).
  - Configure workspace root directory and environment variables (API keys).
  - Stream agent activity to terminal: thinking summaries, tool calls, outputs, and status.

### 3.2 Agent Orchestrator / Loop Controller (`agent.py`)
- **Role**: The core driver implementing the ReAct (Reason + Act) loop.
- **Algorithm**:
  ```python
  iteration = 0
  context.append_user_message(user_prompt)

  while iteration < MAX_ITERATIONS:
      iteration += 1
      
      # 1. Sense & Think: Call Model with current message history and tool schemas
      response = model_adapter.generate(context.get_messages(), tools=tool_registry.get_schemas())
      
      # 2. Check if model produced a final answer (no tool calls)
      if response.is_final():
          return AgentResult(status="SUCCESS", output=response.content)
      
      # 3. Act: Execute each tool call requested by the model
      context.append_assistant_message(response.raw_message)
      for tool_call in response.tool_calls:
          tool_result = tool_registry.execute(tool_call.name, tool_call.arguments)
          
          # 4. Evaluate / Feedback: Inject tool result back into context
          context.append_tool_result(tool_call.id, tool_call.name, tool_result)

  return AgentResult(status="MAX_ITERATIONS_REACHED", error="Loop limit exceeded")
  ```

### 3.3 Model API Adapter (`model_adapter.py`)
- **Role**: Standardized abstraction layer over external LLM providers (Google Gemini, Anthropic, or OpenAI).
- **Responsibilities**:
  - Format messages and native tool declarations according to provider specifications.
  - Normalize provider responses into a unified `ModelResponse` object containing text content and structured `ToolCall` items.
  - Handle transient API errors, network retries, and rate limiting.

### 3.4 Context & Memory Engine (`context.py`)
- **Role**: Maintains conversation state and token budget.
- **Responsibilities**:
  - **System Prompt**: Injects operational instructions, tool usage rules, workspace boundary guidelines, and persona constraints.
  - **Trajectory History**: Stores the sequence of `system`, `user`, `assistant`, and `tool` messages.
  - **Budgeting / Pruning**: Truncates lengthy tool outputs (e.g. large test runs or file dumps) to protect against context window overflows.

### 3.5 Tool Subsystem & Registry (`tools/`)
- **Role**: Exposes secure capabilities to the agent.
- **Components**:
  - **Tool Registry**: Maintains mapping from tool names to Python handler functions and JSON schemas.
  - **Path Sandbox Guard**: Validates that all file operations resolve within the configured workspace root, blocking directory traversal attacks (`../`).
  - **Core Tools**:
    1. `list_directory(directory_path=".")`: Returns a listing of files and directories.
    2. `read_file(file_path, start_line=1, end_line=None)`: Reads file contents with optional line boundaries.
    3. `write_file(file_path, content)`: Writes or overwrites a file with new content.
    4. `run_command(command, timeout_seconds=30)`: Executes a non-interactive shell command and returns `{stdout, stderr, exit_code}`.

---

## 4. End-to-End Data Flow & Sequence

The following sequence illustrates the flow of data across components during a single bug-fixing cycle:

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant CLI as CLI Runner
    participant Orch as Agent Orchestrator
    participant Ctx as Context Engine
    participant Model as Model Adapter
    participant Reg as Tool Registry
    participant Env as Workspace / Shell

    Dev->>CLI: Submit task ("Fix test failure in test_app.py")
    CLI->>Orch: start_task(task_prompt)
    Orch->>Ctx: initialize(system_prompt, task_prompt)
    
    loop Agent Execution Cycle (until completion or max iterations)
        Orch->>Ctx: get_conversation_history()
        Ctx-->>Orch: messages[]
        Orch->>Model: generate(messages, tool_schemas)
        Model-->>Orch: response (thought + tool_call: run_command("pytest"))
        
        Orch->>Ctx: append_assistant_message(response)
        Orch->>Reg: execute("run_command", {command: "pytest"})
        Reg->>Env: execute shell process (with 30s timeout)
        Env-->>Reg: exit_code: 1, stderr: "AssertionError in line 12"
        Reg-->>Orch: ToolResult(exit_code=1, output="AssertionError in line 12")
        
        Orch->>Ctx: append_tool_result(call_id, ToolResult)
        
        Orch->>Ctx: get_conversation_history()
        Ctx-->>Orch: messages[]
        Orch->>Model: generate(messages, tool_schemas)
        Model-->>Orch: response (thought + tool_call: read_file("app.py"))
        
        Orch->>Ctx: append_assistant_message(response)
        Orch->>Reg: execute("read_file", {file_path: "app.py"})
        Reg->>Env: read filesystem
        Env-->>Reg: file content string
        Reg-->>Orch: ToolResult(content="def compute(): return 0")
        
        Orch->>Ctx: append_tool_result(call_id, ToolResult)
        
        Orch->>Ctx: get_conversation_history()
        Ctx-->>Orch: messages[]
        Orch->>Model: generate(messages, tool_schemas)
        Model-->>Orch: response (thought + tool_call: write_file("app.py", "def compute(): return 1"))
        
        Orch->>Ctx: append_assistant_message(response)
        Orch->>Reg: execute("write_file", args)
        Reg->>Env: write to filesystem
        Env-->>Reg: write success
        Reg-->>Orch: ToolResult(status="ok")
        
        Orch->>Ctx: append_tool_result(call_id, ToolResult)

        Orch->>Ctx: get_conversation_history()
        Ctx-->>Orch: messages[]
        Orch->>Model: generate(messages, tool_schemas)
        Model-->>Orch: response (thought + tool_call: run_command("pytest"))
        
        Orch->>Ctx: append_assistant_message(response)
        Orch->>Reg: execute("run_command", {command: "pytest"})
        Reg->>Env: execute shell process
        Env-->>Reg: exit_code: 0, stdout: "1 passed"
        Reg-->>Orch: ToolResult(exit_code=0, output="1 passed")
        
        Orch->>Ctx: append_tool_result(call_id, ToolResult)
        
        Orch->>Ctx: get_conversation_history()
        Ctx-->>Orch: messages[]
        Orch->>Model: generate(messages, tool_schemas)
        Model-->>Orch: response (final text: "Bug fixed; test passed successfully.")
        Orch->>CLI: Task completed (result summary)
    end
    
    CLI->>Dev: Display final output & diff summary
```

---

## 5. State Machine Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Idle: Application Start
    Idle --> Initializing: Developer submits prompt
    Initializing --> PromptingModel: Assemble system prompt & history
    
    state ExecutionLoop {
        PromptingModel --> EvaluatingResponse: LLM returns completion
        EvaluatingResponse --> ExecutingTool: Tool call requested
        ExecutingTool --> HandlingToolResult: Tool returns output / error
        HandlingToolResult --> CheckingLimits: Append result to history
        CheckingLimits --> PromptingModel: Iterations < MAX_ITERATIONS
    }

    EvaluatingResponse --> Completed: LLM returns final response (no tools)
    CheckingLimits --> Failed: Iterations >= MAX_ITERATIONS
    ExecutingTool --> Failed: Critical environment error / unhandled exception
    
    Completed --> Idle: Return summary to user
    Failed --> Idle: Return error trace to user
```

---

## 6. Progressive Extensibility Roadmap

The design uses strict interfaces to ensure that new capabilities can be added incrementally without rewriting the core loop:

```
+-------------------------------------------------------------------+
| Phase 1: MVP Core (Current Milestone)                            |
| - Sense-Think-Act-Evaluate loop                                   |
| - list_directory, read_file, write_file, run_command              |
| - Single-agent controller, CLI runner                             |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Phase 2: Enhanced Code Editing & Inspection                       |
| - Diff-based patch editing (replace block rather than rewrite file)|
| - Grep / pattern search across project files                      |
| - Output truncation and smart context window manager              |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Phase 3: Developer Experience & Safety                            |
| - Human-in-the-loop confirmation before destructive commands      |
| - Session saving & resume capabilities                            |
| - Git status / diff inspection tools                              |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Phase 4: Advanced Architectures (Optional)                        |
| - Multi-agent planning/verification pairs                         |
| - AST semantic code navigation                                    |
| - Vector embedding search for large codebases                     |
+-------------------------------------------------------------------+
```

