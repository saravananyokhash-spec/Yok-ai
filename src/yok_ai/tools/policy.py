"""Composable pre-execution authorization policy for YOK AI tools.

This policy layer enforces non-bypassable safety boundaries around tool invocations
(read-only, workspace mutations, and host shell execution). Static shell inspection
provides defense-in-depth ONLY and is explicitly NOT a complete OS sandbox or containment
boundary.
"""

from enum import Enum
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field


class ApprovalDecision(str, Enum):
    """Tri-state authorization outcome produced by ApprovalPolicy."""

    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


class ToolRiskClass(str, Enum):
    """High-level risk classification for workspace and agent tools."""

    READ_ONLY = "read_only"
    VALIDATION = "validation"
    COMPLETION = "completion"
    MUTATING = "mutating"
    SHELL_EXECUTION = "shell_execution"


class PolicyDecision(BaseModel):
    """Structured authorization decision evaluated prior to tool execution."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(..., description="Target tool name")
    risk_class: ToolRiskClass = Field(..., description="Assigned risk class for the tool")
    decision: ApprovalDecision = Field(
        ..., description="Authorization decision: allow, require_approval, or deny"
    )
    reason: str = Field(..., description="Human-readable rationale for the policy decision")
    rule_id: str = Field(..., description="Deterministic rule identifier matched by the policy")
    auto_approvable: bool = Field(
        default=False,
        description="Whether auto-approve mode may satisfy REQUIRE_APPROVAL (always False for DENY)",
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Non-fatal security/operational advisories surfaced to operators",
    )


DEFAULT_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"list_directory", "read_file", "search_files"}
)
DEFAULT_VALIDATION_TOOLS: frozenset[str] = frozenset({"validate_project"})
DEFAULT_COMPLETION_TOOLS: frozenset[str] = frozenset({"finish_task"})
DEFAULT_MUTATING_TOOLS: frozenset[str] = frozenset(
    {"write_file", "edit_file", "create_directory"}
)
DEFAULT_SHELL_TOOLS: frozenset[str] = frozenset({"run_command"})


# Non-bypassable deny patterns evaluated against shell commands before execution.
# Note: Static pattern rules are defense-in-depth and NOT a complete security boundary.
_SHELL_DENY_RULES: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "shell.deny.encoded_command",
        re.compile(
            r"(?:^|[\s;|&])(?:powershell(?:\.exe)?|pwsh(?:\.exe)?)\b[^\r\n]*"
            r"\s-(?:e|en|enc|enco|encod|encode|encoded|encodedc|encodedco|encodedcom|"
            r"encodedcomm|encodedcomma|encodedcomman|encodedcommand)\b",
            re.IGNORECASE,
        ),
        "Encoded PowerShell commands are non-bypassably denied by policy.",
    ),
    (
        "shell.deny.frombase64_iex",
        re.compile(
            r"\b(?:frombase64string|invoke-expression)\b|(?<![a-z0-9_$-])iex(?:\s*\(|\s+)",
            re.IGNORECASE,
        ),
        "Dynamic in-memory script decoding/evaluation (Invoke-Expression/FromBase64String) is denied.",
    ),
    (
        "shell.deny.remote_pipe_exec",
        re.compile(
            r"\b(?:curl|wget|iwr|invoke-webrequest|invoke-restmethod)\b[^\r\n]*\|\s*"
            r"(?:sh|bash|zsh|pwsh|powershell|cmd|python|iex|invoke-expression)\b",
            re.IGNORECASE,
        ),
        "Piping remote downloaded content directly into an interpreter/shell is denied.",
    ),
    (
        "shell.deny.destructive_rm",
        re.compile(
            r"(?:^|[\s;|&])rm\s+(?:-[a-z]*r[a-z]*\s+-[a-z]*f[a-z]*|-[a-z]*f[a-z]*r[a-z]*|-[a-z]*r[a-z]*f[a-z]*)\s+"
            r"(?:/(?:\*|$|\s)|~(?:/|$|\s)|\\(?:\s|$)|[a-z]:[\\/]\s*$|\.\.(?:[/\\]|\s|$))",
            re.IGNORECASE,
        ),
        "Destructive recursive deletion targeting root, home, drive root, or parent traversal is denied.",
    ),
    (
        "shell.deny.destructive_windows_del",
        re.compile(
            r"(?:^|[\s;|&])(?:del|erase|rmdir|rd|remove-item|ri)\b[^\r\n]*"
            r"(?:[a-z]:\\(?:windows|users|program\s+files|\s|$)|/(?:s|q)|-recurse|-force)\b[^\r\n]*"
            r"(?:\b[a-z]:\\\b|c:\\windows|c:\\users|\.\.[/\\])",
            re.IGNORECASE,
        ),
        "Destructive recursive Windows deletion targeting system or external paths is denied.",
    ),
    (
        "shell.deny.disk_system_admin",
        re.compile(
            r"(?:^|[\s;|&])(?:format\s+[a-z]:|diskpart\b|bcdedit\b|vssadmin\s+delete\b|"
            r"cipher\s+/w|shutdown\s+[-/](?:s|r|h)\b|stop-computer\b|restart-computer\b|"
            r"mkfs\.[a-z0-9]+\b|dd\s+if=|reg\s+(?:delete|add)\s+hklm\\)",
            re.IGNORECASE,
        ),
        "Host disk formatting, shutdown, boot/VSS tampering, or HKLM registry modification is denied.",
    ),
    (
        "shell.deny.fork_bomb",
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "Fork-bomb shell construct is denied.",
    ),
    (
        "shell.deny.device_or_unc_path",
        re.compile(
            r"(?:^|[\s'\"=;])(?:\\\\[.?][\\/]|//[.?]/|\\\\[a-z0-9_.$@-]+\\|//[a-z0-9_.$@-]+/)",
            re.IGNORECASE,
        ),
        "UNC network share or Windows device namespace paths in shell commands are denied.",
    ),
    (
        "shell.deny.path_traversal",
        re.compile(r"(?:^|[\s'\"=;])(?:\.\.[/\\]|[/\\]\.\.(?:[/\\]|$|\s|['\"]))"),
        "Parent-directory traversal ('../' or '..\\') in shell command arguments is denied.",
    ),
    (
        "shell.deny.external_system_redirection",
        re.compile(
            r"(?:>>?|out-file|set-content|add-content|tee-object)\s+['\"]?"
            r"(?:c:\\windows\\|c:\\program files|/etc/|/usr/bin/|/root/|~/\.ssh)",
            re.IGNORECASE,
        ),
        "Redirection or file write targeting system or credential directories outside workspace is denied.",
    ),
)

_CHAINING_RE = re.compile(r"&&|\|\||;")
_REDIRECTION_RE = re.compile(r"(?:^|[^>&])(?:>>?|<)(?![&\d])|\b(?:out-file|set-content|add-content)\b", re.IGNORECASE)
_NESTED_INTERPRETER_RE = re.compile(
    r"\b(?:cmd(?:\.exe)?\s*/[ck]|powershell(?:\.exe)?\s+-(?:command|c|file)|"
    r"pwsh(?:\.exe)?\s+-(?:command|c|file)|(?:ba|z|da)?sh\s+-c)\b",
    re.IGNORECASE,
)
_ENV_MANIP_RE = re.compile(
    r"(?:\$env:[a-z0-9_]+\s*=|^\s*(?:set|export)\s+[a-z0-9_]+=|\b[a-z0-9_]+=[^\s]+\s+[a-z])",
    re.IGNORECASE | re.MULTILINE,
)


class ApprovalPolicy:
    """Composable tool authorization policy separating allow, approve, and hard deny rules.

    Security contract:
    1. `DENY` is strictly non-bypassable: neither `auto_approve=True` nor an interactive
       approval callback returning `True` may execute a denied tool invocation.
    2. `REQUIRE_APPROVAL` requires explicit authorization via `approval_callback`, unless
       `auto_approve=True` (for `auto_approvable=True` decisions).
    3. `ALLOW` executes without interactive prompting.
    4. Shell command inspection is defense-in-depth ONLY; shell execution remains host-privileged
       and is NOT OS-sandboxed.
    """

    def __init__(
        self,
        *,
        read_only_tools: Optional[Iterable[str]] = None,
        mutating_tools: Optional[Iterable[str]] = None,
        shell_tools: Optional[Iterable[str]] = None,
        denied_tools: Optional[Iterable[str]] = None,
        deny_shell_chaining: bool = False,
        deny_nested_interpreters: bool = False,
        extra_shell_deny_patterns: Optional[Sequence[Tuple[str, str, str]]] = None,
    ) -> None:
        self.read_only_tools: Set[str] = set(
            DEFAULT_READ_ONLY_TOOLS if read_only_tools is None else read_only_tools
        )
        self.mutating_tools: Set[str] = set(
            DEFAULT_MUTATING_TOOLS if mutating_tools is None else mutating_tools
        )
        self.shell_tools: Set[str] = set(
            DEFAULT_SHELL_TOOLS if shell_tools is None else shell_tools
        )
        self.denied_tools: Set[str] = set(denied_tools or ())
        self.deny_shell_chaining = bool(deny_shell_chaining)
        self.deny_nested_interpreters = bool(deny_nested_interpreters)
        self.extra_shell_deny_rules: List[Tuple[str, re.Pattern[str], str]] = [
            (rule_id, re.compile(pattern, re.IGNORECASE), reason)
            for rule_id, pattern, reason in (extra_shell_deny_patterns or ())
        ]

    @property
    def protected_tools(self) -> Set[str]:
        """Return the set of tools gated behind approval or denial."""
        return self.mutating_tools | self.shell_tools | self.denied_tools

    def evaluate(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> PolicyDecision:
        """Evaluate authorization policy for a tool invocation without applying auto-approve."""
        args = arguments or {}

        if tool_name in self.denied_tools:
            risk = (
                ToolRiskClass.SHELL_EXECUTION
                if tool_name in self.shell_tools
                else ToolRiskClass.MUTATING
            )
            return PolicyDecision(
                tool_name=tool_name,
                risk_class=risk,
                decision=ApprovalDecision.DENY,
                reason=f"Tool '{tool_name}' is explicitly denied by policy.",
                rule_id="tool.explicit_deny",
                auto_approvable=False,
            )

        if tool_name in self.shell_tools:
            return self._evaluate_shell(tool_name, args)

        if tool_name in self.mutating_tools:
            return PolicyDecision(
                tool_name=tool_name,
                risk_class=ToolRiskClass.MUTATING,
                decision=ApprovalDecision.REQUIRE_APPROVAL,
                reason=f"Mutating workspace tool '{tool_name}' requires authorization.",
                rule_id="mutating.require_approval",
                auto_approvable=True,
            )

        if tool_name in DEFAULT_VALIDATION_TOOLS:
            return PolicyDecision(
                tool_name=tool_name,
                risk_class=ToolRiskClass.VALIDATION,
                decision=ApprovalDecision.ALLOW,
                reason="Read-only project validation tool is allowed.",
                rule_id="validation.allow",
                auto_approvable=True,
            )

        if tool_name in DEFAULT_COMPLETION_TOOLS:
            return PolicyDecision(
                tool_name=tool_name,
                risk_class=ToolRiskClass.COMPLETION,
                decision=ApprovalDecision.ALLOW,
                reason="Task completion signal tool is allowed.",
                rule_id="completion.allow",
                auto_approvable=True,
            )

        if tool_name in self.read_only_tools:
            return PolicyDecision(
                tool_name=tool_name,
                risk_class=ToolRiskClass.READ_ONLY,
                decision=ApprovalDecision.ALLOW,
                reason="Read-only inspection tool is allowed.",
                rule_id="read_only.allow",
                auto_approvable=True,
            )

        # Preserve backward compatibility for benign custom tools not declared protected.
        return PolicyDecision(
            tool_name=tool_name,
            risk_class=ToolRiskClass.READ_ONLY,
            decision=ApprovalDecision.ALLOW,
            reason=f"Custom tool '{tool_name}' is not in protected set.",
            rule_id="custom.allow",
            auto_approvable=True,
        )

    def _evaluate_shell(self, tool_name: str, args: Dict[str, Any]) -> PolicyDecision:
        """Evaluate shell invocation against non-bypassable deny rules and risk advisories."""
        command = args.get("command")
        cmd_str = str(command) if command is not None else ""
        warnings: List[str] = []

        if _CHAINING_RE.search(cmd_str):
            warnings.append("Command contains shell chaining operators (&&, ||, or ;).")
            if self.deny_shell_chaining:
                return PolicyDecision(
                    tool_name=tool_name,
                    risk_class=ToolRiskClass.SHELL_EXECUTION,
                    decision=ApprovalDecision.DENY,
                    reason="Shell command chaining is denied by strict policy configuration.",
                    rule_id="shell.deny.chaining",
                    auto_approvable=False,
                    warnings=warnings,
                )

        if _NESTED_INTERPRETER_RE.search(cmd_str):
            warnings.append("Command invokes a nested command/shell interpreter.")
            if self.deny_nested_interpreters:
                return PolicyDecision(
                    tool_name=tool_name,
                    risk_class=ToolRiskClass.SHELL_EXECUTION,
                    decision=ApprovalDecision.DENY,
                    reason="Nested shell interpreter invocation is denied by strict policy configuration.",
                    rule_id="shell.deny.nested_interpreter",
                    auto_approvable=False,
                    warnings=warnings,
                )

        if _REDIRECTION_RE.search(cmd_str):
            warnings.append("Command uses stream or file redirection.")
        if _ENV_MANIP_RE.search(cmd_str):
            warnings.append("Command references or modifies environment variables.")

        for rule_id, pattern, reason in (*_SHELL_DENY_RULES, *self.extra_shell_deny_rules):
            if pattern.search(cmd_str):
                return PolicyDecision(
                    tool_name=tool_name,
                    risk_class=ToolRiskClass.SHELL_EXECUTION,
                    decision=ApprovalDecision.DENY,
                    reason=reason,
                    rule_id=rule_id,
                    auto_approvable=False,
                    warnings=warnings,
                )

        cwd = args.get("cwd")
        if isinstance(cwd, str) and (cwd.strip().startswith("\\\\") or cwd.strip().startswith("//")):
            return PolicyDecision(
                tool_name=tool_name,
                risk_class=ToolRiskClass.SHELL_EXECUTION,
                decision=ApprovalDecision.DENY,
                reason="UNC/network path cwd in run_command is denied.",
                rule_id="shell.deny.unc_cwd",
                auto_approvable=False,
                warnings=warnings,
            )

        return PolicyDecision(
            tool_name=tool_name,
            risk_class=ToolRiskClass.SHELL_EXECUTION,
            decision=ApprovalDecision.REQUIRE_APPROVAL,
            reason="Host shell command execution requires explicit authorization (not OS-sandboxed).",
            rule_id="shell.require_approval",
            auto_approvable=True,
            warnings=warnings,
        )

    def authorize(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        auto_approve: bool = False,
        approval_callback: Optional[Callable[[Any], bool]] = None,
        approval_request: Any = None,
    ) -> Tuple[bool, Optional[bool], str, PolicyDecision]:
        """Resolve final authorization for a tool call.

        Returns:
            (is_authorized, approved_record_value, reason, policy_decision)

        Invariants:
        - Policy `DENY` ALWAYS returns `(False, False, ..., decision)`, regardless of
          `auto_approve` or whether `approval_callback` would return `True`.
        - `ALLOW` returns `(True, None, ..., decision)`.
        - `REQUIRE_APPROVAL` checks `auto_approve` (only if `decision.auto_approvable`),
          then falls back to `approval_callback`.
        """
        decision = self.evaluate(tool_name, arguments)

        if decision.decision == ApprovalDecision.DENY:
            return (
                False,
                False,
                f"Denied by security policy ({decision.rule_id}): {decision.reason}",
                decision,
            )

        if decision.decision == ApprovalDecision.ALLOW:
            return True, None, decision.reason, decision

        # REQUIRE_APPROVAL
        if auto_approve and decision.auto_approvable:
            return True, True, "Approved by auto-approve policy", decision

        if approval_callback is None:
            return (
                False,
                None,
                "tool requires explicit approval but no approval callback is configured",
                decision,
            )

        approved = approval_callback(approval_request)
        if not isinstance(approved, bool):
            return (
                False,
                None,
                f"approval callback returned non-boolean: {approved!r}",
                decision,
            )
        if not approved:
            return False, False, "denied by approval policy or user", decision

        return True, True, "Approved", decision
