# YOK AI — Autonomous AI Coding Agent

YOK AI is a native Python-based autonomous AI coding agent designed from first principles for software engineering workflows.

---

## 1. Project Description & Objective

The primary objective of **YOK AI** is to build a coding agent capable of:
- Understanding developer tasks specified in natural language.
- Autonomously inspecting and navigating codebases.
- Editing existing code and creating new files.
- Executing shell commands (unit tests, builds, linters) to observe real runtime feedback.
- Iteratively reasoning, debugging, and self-correcting until tests pass and the task objective is verified.

YOK AI avoids heavy third-party agent orchestration frameworks, implementing a clean, transparent, deterministic agentic execution loop (Sense $\rightarrow$ Think $\rightarrow$ Act $\rightarrow$ Evaluate).

---

## 2. Technology Stack

- **Runtime**: Python 3.10+ (Tested with Python 3.12.10)
- **Local Model Runtime**: Ollama (v0.34.2+)
- **Candidate Local Model**: `qwen2.5-coder:3b`
- **Data Validation & Typing**: Pydantic v2 & Pydantic-Settings
- **HTTP Client**: HTTPX (direct REST communication with Ollama)
- **CLI Framework**: Click
- **Testing**: Pytest & Pytest-Mock
- **Build Backend**: Setuptools (Standard PEP 517/621 `src/` layout)

---

## 3. Project Status & Roadmap

### Current Development Phase: **Phase 6 — Metrics, Observability & Execution Tracing (Completed)**

| Status | Feature / Component | Description |
|---|---|---|
| **IMPLEMENTED** | **Project Foundation & Dual-Model Architecture** | Clean `src/` layout (`yok_ai`), `pyproject.toml`, single-model (`qwen2.5:3b`) & dual-model (`qwen3:4b` -> `qwen2.5-coder:7b`) orchestration. |
| **IMPLEMENTED** | **Hardened Tool Engine & Security Policy** | Strict schemas, atomic `write_file`/`edit_file` (with Windows CRLF handling), pre-commit AST/`node --check` validation, `WorkspacePathValidator`, non-bypassable `ApprovalPolicy`. |
| **IMPLEMENTED** | **Recovery & Stagnation Engine** | `RecoveryBudgetTracker` and `StagnationDetector` handling response anomalies, loops, and bounded interruptions (`AgentStatus.STALLED`). |
| **IMPLEMENTED** | **Technology-Aware Verifier (`src/yok_ai/verifier/`)** | Modular detection & planning for Python, Node/JS, and static HTML/CSS/JS websites; controller-owned `VerificationEvidenceRegistry` + SHA-256 freshness invalidation (`--verify` / `--no-verify`). |
| **IMPLEMENTED** | **Atomic Checkpointing & `--resume`** | `CheckpointManager` (`.yok_ai/checkpoint.json` v1) with secret fail-closed redaction, `yok run --resume`, `--extend-budget`, and authorization-aware re-evaluation. |
| **IMPLEMENTED** | **Metrics, Observability & Tracing (`src/yok_ai/metrics/`)** | Versioned `RunMetrics` v1 & `ExecutionEvent` v1, Ollama ns timings, inclusive latency percentiles, recursive trace/CLI secret redaction, `TraceVerbosity` (`off` \| `metadata` \| `debug-redacted`), JSON export/overwrite guards, and `yok metrics list \| show \| compare` (`910 passed, 3 skipped`). |

### Key CLI Commands (`yok run`)

```powershell
# Standard verified execution (--verify default)
yok run "Implement calculator.py and pytest unit tests" --workspace "D:\path\to\repo"

# Dual-model execution (qwen3:4b planner -> qwen2.5-coder:7b coder)
yok run "Build feature and tests" --dual-model --workspace "D:\path\to\repo"

# Resume interrupted or blocked run without re-entering TASK
yok run --resume --workspace "D:\path\to\repo"

# Resume stopped/stalled run with explicit budget extension
yok run --resume --workspace "D:\path\to\repo" --extend-budget --max-steps 20 --extra-retries 2

# Unverified exploratory run (strictly reports Verified: No; never masks known errors)
yok run "Prototype script" --no-verify --workspace "D:\path\to\repo"

# Detailed metrics output & safe atomic JSON export
yok run "Build module" -w "D:\path\to\repo" --metrics-detail --metrics-json "D:\path\to\metrics.json"

# Inspect and compare stored run telemetry
yok metrics list -w "D:\path\to\repo"
yok metrics show <run_id> --json
yok metrics compare <run_a> <run_b> --output "D:\path\to\comparison.json"
```

---

## 4. Directory Structure

```text
YOK-AI/
│
├── src/
│   └── yok_ai/
│       ├── __init__.py         # Package root & version
│       ├── llm/                # LLM provider integrations, timing metadata, router
│       ├── agent/              # ReAct controller, planner, recovery, stagnation, checkpoint, tracer
│       ├── metrics/            # Phase 6 RunMetrics, events, redaction, exporter, comparison
│       ├── tools/              # Workspace inspection, file operations, shell execution, policy
│       └── verifier/           # Technology-aware stack verification and freshness evidence
│
├── tests/
│   └── __init__.py             # Test suite
│
├── docs/
│   ├── requirements.md         # Phase 1 Requirements Analysis
│   └── architecture/
│       ├── initial-architecture.md
│       └── phase-2-implementation-design.md
│
├── pyproject.toml              # Build backend and dependencies
├── .gitignore                  # Git exclusions
└── README.md                   # Project overview and status
```

---

## 5. Installation & Setup (PowerShell on Windows)

### 1. Prerequisites
- Python 3.10+ installed and added to `PATH`
- Ollama installed and running (`ollama serve` or desktop app)

### 2. Create and Activate Virtual Environment
```powershell
# Navigate to the project root
cd "d:\YOK AI"

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install Package in Editable Mode
```powershell
# Upgrade pip
python -m pip install --upgrade pip

# Install package with development dependencies
pip install -e ".[dev]"
```

---

## 6. License
MIT License.

