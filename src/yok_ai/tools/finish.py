"""Explicit task completion tool for YOK AI."""

from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

from yok_ai.exceptions import ToolArgumentError
from yok_ai.tools.base import BaseTool


class FinishTaskArgs(BaseModel):
    """Arguments for the finish_task completion tool."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(
        ...,
        description=(
            "Summary of completed deliverables, actions taken, and verified results. "
            "Must not be empty or whitespace-only."
        ),
    )
    verification_evidence: Optional[str] = Field(
        default=None,
        description=(
            "Optional summary reference to observed verification results "
            "(the controller independently validates actual recorded verification evidence)."
        ),
    )


class FinishTaskTool(BaseTool):
    """Tool used by the autonomous agent to explicitly signal task completion.

    Call this tool ONLY when all requested deliverables (directories, files, scripts, configurations)
    have been created, modified, executed, and independently verified.
    """

    name = "finish_task"
    description = (
        "Explicitly signal task completion. Call this tool ONLY after all requested deliverables "
        "have been created, modified, executed, and independently verified. "
        "Do not call this tool if errors remain unresolved or verification commands failed."
    )
    args_schema = FinishTaskArgs

    def execute(self, summary: str, verification_evidence: Optional[str] = None) -> str:
        """Execute task completion recording."""
        if not summary or not summary.strip():
            raise ToolArgumentError("Summary cannot be empty or whitespace-only.")

        cleaned_summary = summary.strip()
        if verification_evidence and verification_evidence.strip():
            return f"Task completed: {cleaned_summary} | Verification: {verification_evidence.strip()}"
        return f"Task completed: {cleaned_summary}"
