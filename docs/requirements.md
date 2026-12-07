# Software Engineering Capstone: Build Your Own AI Coding Agent
## Phase 1 — Requirements Analysis

---

## 1. Executive Summary & Objective

The objective of this project is to architect and implement an **AI Coding Agent** from the ground up. Rather than relying on heavy off-the-shelf multi-agent frameworks or third-party wrappers, the system is designed from first principles. It begins with a robust, deterministic **agentic execution loop** (Sense $\rightarrow$ Think $\rightarrow$ Act $\rightarrow$ Evaluate) and progressively incorporates coding-specific capabilities (codebase inspection, file editing, shell command execution, iterative self-correction, and verification).

This document forms the **Requirements Analysis** for Phase 1. It establishes the baseline criteria, separates mandatory deliverables from optional enhancements, defines the Minimum Viable Agent (MVP), analyzes risks, and outlines the testing strategy.

---

## 2. Core Requirements Analysis

### 2.1 Problem Statement
Developers spend significant time navigating repositories, inspecting errors, editing boilerplate code, and running tests. A traditional LLM chat interface requires human-in-the-loop copying and pasting of error traces, code snippets, and terminal outputs. 

An **AI Coding Agent** bridges this gap by directly perceiving the codebase, taking actions (modifying files, running commands), observing actual tool outputs, and iteratively working toward fulfilling a programming objective with minimal human intervention.

### 2.2 Functional Requirements Matrix

| Requirement ID | Requirement Description | Category | Justification |
|---|---|---|---|
| **REQ-F01** | **Agentic Execution Loop**: Continuous cycle of Prompt $\rightarrow$ Plan/Reason $\rightarrow$ Tool Call $\rightarrow$ Environment Feedback $\rightarrow$ Reflection until completion. | **Mandatory** | Foundational requirement for autonomous agency; without it, the system is merely a chatbot. |
| **REQ-F02** | **Model API Gateway**: Abstracted interface to an LLM provider supporting structured tool/function calling. | **Mandatory** | Provides the reasoning engine for the agent while isolating LLM provider specifics. |
| **REQ-F03** | **Workspace File Inspection Tools**: Tools to list directory contents, inspect project structure, and read file content. | **Mandatory** | Agent must be able to explore the project environment and understand codebase context. |
| **REQ-F04** | **Workspace File Modification Tools**: Tools to create new files and write/update existing files. | **Mandatory** | Agent must be able to enact changes to source code and configuration. |
| **REQ-F05** | **Execution / Shell Tool**: Ability to run shell commands (tests, linters, builds) and capture `stdout`, `stderr`, and exit codes. | **Mandatory** | Ground-truth verification mechanism. Allows the agent to validate its changes and observe error traces. |
| **REQ-F06** | **Context & History Management**: Structured tracking of message history, system instructions, tool invocations, and tool results. | **Mandatory** | Maintains state across turns within a task execution session. |
| **REQ-F07** | **Execution Guardrails & Stopping Criteria**: Safe iteration limits (max steps), timeout limits, and explicit termination conditions. | **Mandatory** | Prevents runaway costs, infinite recursion, and hung processes. |
| **REQ-F08** | **CLI Developer Interface**: Console interface to submit tasks, monitor agent thoughts/tool actions, and inspect final outcomes. | **Mandatory** | Primary developer interaction channel for running and observing the agent. |
| **REQ-O01** | **Multi-Agent Orchestration / Swarms**: Multiple sub-agents specialized in planning, coding, or reviewing. | *Optional Enhancement* | Adds complexity not required for core coding agency; explicitly non-mandatory. |
| **REQ-O02** | **Vector Search / Codebase RAG**: Vector embeddings and semantic chunking of codebases. | *Optional Enhancement* | Simple file search and directory traversal suffice for MVP repositories. |
| **REQ-O03** | **Web / Browser GUI Interface**: Web-based frontend or browser extension. | *Optional Enhancement* | Out of scope; CLI provides lower friction and faster verification. |
| **REQ-O04** | **AST-Based Code Editing / Tree-Sitter**: Semantic structural AST patch application. | *Optional Enhancement* | Line-based or full-file updates are sufficient for early phases. |
| **REQ-O05** | **Git Integration & PR Automation**: Automatic branch creation, commits, and pull requests. | *Optional Enhancement* | Downstream workflow enhancement to be layered on top of a working core. |
| **REQ-O06** | **Local Model Inference**: Running offline models via Ollama/llama.cpp. | *Optional Enhancement* | Requires significant local compute and setup; API gateway abstraction allows later addition. |

---

## 3. Mandatory vs. Optional Separation

```
+-------------------------------------------------------------------------+
|                              MANDATORY (MVP)                            |
|                                                                         |
|  +---------------------+   +---------------------+   +---------------+  |
|  | Agent Execution     |   | Workspace Tools     |   | Execution     |  |
|  | Loop (ReAct)        |   | (Read, Write, List) |   | & Shell Tool  |  |
|  +---------------------+   +---------------------+   +---------------+  |
|                                                                         |
|  +---------------------+   +---------------------+   +---------------+  |
|  | Context & History   |   | Safety Guardrails   |   | Developer CLI |  |
|  | Management          |   | & Limits            |   | Interface     |  |
|  +---------------------+   +---------------------+   +---------------+  |
+-------------------------------------------------------------------------+
                                    |
                                    v  Progressive Extension
+-------------------------------------------------------------------------+
|                           OPTIONAL ENHANCEMENTS                         |
|                                                                         |
|  * Multi-Agent Swarms             * Vector Database / Code RAG          |
|  * Web / Browser GUI              * Local Model Self-Hosting            |
|  * Tree-Sitter AST Refactoring    * Automated Git / PR Workflows        |
+-------------------------------------------------------------------------+
```

### 3.1 Mandatory Requirements (The Core Engine)
1. **Deterministic Execution Loop**: An explicit loop (`while not finished and step < MAX_STEPS`) managing the progression from user goal to tool execution to resolution.
2. **Standardized Tool Contracts**: Strict input/output schemas for all tools. Tools must return structured strings/objects containing stdout, stderr, or error descriptions.
3. **Robust Error Feedback Loop**: When a tool fails (e.g. file not found, command non-zero exit code), the error must be fed back into the context buffer so the LLM can diagnose and self-correct.
4. **Safety & Security Constraints**:
   - Sandboxed / bounded working directory (preventing directory traversal outside the target workspace).
   - Maximum execution step count (hard ceiling to prevent infinite loops).
   - Execution timeout on shell commands (e.g., maximum 30 seconds per command).

### 3.2 Optional Features Explicitly Deferred
- **Multi-Agent Systems**: A single well-prompted agent with strong tool access is far more reliable and debuggable than multi-agent communication overhead for standard coding tasks.
- **Heavy Third-Party Agent Frameworks**: We will not introduce external orchestration frameworks (e.g., LangChain, AutoGen, CrewAI) that hide control flow. The agent loop must be built natively.
- **Local Model Downloads**: We will not burden the capstone environment with gigabytes of local model weights or CUDA dependencies during the architectural phase.

---

## 4. Minimum Viable AI Coding Agent (MVP Definition)

The **Minimum Viable AI Coding Agent** is defined as the smallest functional implementation that can independently solve a real-world coding bug or implement a targeted feature.

### 4.1 Target MVP Workflow
An MVP agent must be able to execute the following end-to-end task without human intervention:
1. **Input**: User provides a goal: *"Run pytest on `tests/test_math.py`, analyze the failure, fix the bug in `src/math_utils.py`, and ensure tests pass."*
2. **Step 1 (Explore & Reproduce)**:
   - Agent issues a tool call: `run_command("pytest tests/test_math.py")`.
   - Environment runs the test and returns exit code 1 with the traceback.
3. **Step 2 (Locate & Inspect)**:
   - Agent interprets the traceback pointing to line 14 of `src/math_utils.py`.
   - Agent calls: `read_file("src/math_utils.py")`.
   - Environment returns the file contents.
4. **Step 3 (Reason & Modify)**:
   - Agent identifies the logical error (e.g., incorrect division by zero handling).
   - Agent calls: `write_file("src/math_utils.py", updated_contents)`.
   - Environment confirms write success.
5. **Step 4 (Verify)**:
   - Agent calls: `run_command("pytest tests/test_math.py")`.
   - Environment returns exit code 0 (`1 passed`).
6. **Step 5 (Complete)**:
   - Agent analyzes the passing output, recognizes success, and outputs a concise final summary to the developer.

### 4.2 MVP Feature Checklist
- [x] Command-Line entry point (`agent run "<prompt>"`).
- [x] LLM client with tool-calling schema support.
- [x] Core Tool Suite:
  - `list_directory(path)`
  - `read_file(path, start_line, end_line)`
  - `write_file(path, content)`
  - `run_command(command, timeout)`
- [x] State manager storing `system`, `user`, `assistant`, and `tool` messages.
- [x] Loop controller enforcing safety caps (`MAX_ITERATIONS = 15`).

---

## 5. Agent vs. Chatbot Paradigm Analysis

Understanding the architectural boundary between an AI Chatbot and an AI Agent is critical:

| Dimension | Standard AI Chatbot | AI Coding Agent |
|---|---|---|
| **Environment Interaction** | **Disconnected / Passive**. Can only receive text and output text. Has no access to files or shell. | **Coupled / Active**. Senses the environment (reads files, directory trees) and alters it (writes code, runs tests). |
| **Control Flow** | **Open-Loop (Single Turn)**: User prompt $\rightarrow$ LLM response. Feedback requires the human to manually test and reply. | **Closed-Loop (Iterative ReAct)**: LLM selects an action $\rightarrow$ Environment executes $\rightarrow$ Feedback is fed back $\rightarrow$ LLM adjusts. |
| **Verification & Ground Truth** | Relies on internal probability distributions; cannot verify if generated code compiles or passes tests. | Executes code in the actual runtime; relies on real compiler/test outputs for ground truth. |
| **Error Handling** | Hallucinations go unnoticed until the developer attempts to run the code manually. | Self-healing: if an edit produces a syntax error or failed test, the agent reads the error trace and repairs it. |
| **State Progression** | Conversation history contains textual chat; workspace state remains unchanged. | State progression is reflected both in the conversation trajectory and the persistent workspace disk state. |

---

## 6. Implementation Risks & Mitigation Strategies

| Risk ID | Risk Description | Severity | Impact | Mitigation Strategy |
|---|---|---|---|---|
| **RSK-01** | **Infinite Execution Loop** | High | Runaway API cost, unresponsive process. | Implement a hard maximum iteration cap (e.g., 10–15 turns) and monitor token usage per step. |
| **RSK-02** | **Destructive Filesystem Operations** | High | Accidental overwriting or deletion of critical project files. | Sandbox paths strictly within the target project root; reject absolute paths outside root or parent directory traversals (`../`). |
| **RSK-03** | **Unbounded / Blocking Shell Commands** | High | CLI hangs indefinitely (e.g., interactive prompt, `npm start`, infinite while-loop). | Enforce mandatory process timeout (e.g., 30s); run commands non-interactively; pipe `stdin` to null. |
| **RSK-04** | **Context Window Exhaustion** | Medium | API rejects request due to exceeding token limits (e.g., reading huge log or binary file). | Enforce file read limits (chunking, max line read); truncate tool outputs to a safe character budget (e.g., 8,000 chars). |
| **RSK-05** | **Malformed Tool Calls / Parsing Failures** | Medium | Agent crashes when model generates invalid JSON arguments. | Implement rigorous schema validation with fallback error responses delivered back to the model as tool results. |
| **RSK-06** | **Flaky Self-Correction (Thrashing)** | Medium | Agent alternates back and forth between two invalid edits. | Track tool invocation history; detect repetitive edits or commands and inject an intervention prompt. |

---

## 7. Testing Requirements & Verification Strategy

### 7.1 Unit Testing
- **Tool System**:
  - Test `read_file` with valid files, non-existent files, and line-range slicing.
  - Test `write_file` with directory creation, overwriting, and permission constraints.
  - Test `run_command` with passing commands, failing commands, stdout/stderr separation, and timeout enforcement.
- **Path Guard / Sandboxing**:
  - Test rejection of paths escaping workspace root (e.g., `../../etc/passwd` or `C:\Windows`).
- **Context & Message Serialization**:
  - Validate conversion between native internal representations and provider tool-call schemas.

### 7.2 Integration Testing (Mocked LLM)
- Test the execution loop with a deterministic Mock LLM:
  - Sequence: Model requests `read_file` $\rightarrow$ Runner delivers content $\rightarrow$ Model requests `write_file` $\rightarrow$ Runner writes $\rightarrow$ Model returns final answer.
  - Verify that the loop terminates immediately upon receiving a final text answer without tool calls.
  - Verify that exceeding `MAX_ITERATIONS` raises an orderly termination message rather than an unhandled exception.

### 7.3 End-to-End Functional Benchmark
- Create a testbed directory with a single failing Python function and an existing `pytest` test file.
- Execute the agent with the prompt: *"Fix the bug in `calculator.py` so that all tests pass."*
- Success Criteria:
  1. Process exits with status 0.
  2. Final test run passes.
  3. Git diff indicates only the relevant bug fix was made.
  4. Execution completes within $\le 5$ turns.

