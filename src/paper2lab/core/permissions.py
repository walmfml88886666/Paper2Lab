"""Three-layer permission gate (deny-rule pre-filter, parameter policy check, and blocking approval)."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import Any
from pydantic import BaseModel


class PermissionLevel(str, Enum):
    L0_ALLOW = "L0"
    L1_SANDBOX_WRITE = "L1"
    L2_APPROVAL_REQUIRED = "L2"
    DENY = "DENY"


class PermissionDecision(BaseModel):
    level: PermissionLevel
    allowed_without_prompt: bool
    reason: str
    requires_interrupt: bool = False


_HARD_DENY_PATTERNS = (
    re.compile(r"\brm\s+-rf\s+/(\s|$)"),
    re.compile(r"\bmkfs\b"),
    re.compile(r"\bdd\s+if="),
    re.compile(r":\(\)\s*\{\s*:\|\:&\s*\};:"),
)

_L2_COMMAND_PATTERNS = (
    re.compile(r"\brm\s+"),
    re.compile(r"\bmv\s+"),
    re.compile(r"\b(pip|uv\s+pip|conda)\s+(install|uninstall|remove)\b"),
    re.compile(r"\bsudo\b"),
    re.compile(r"\bapt(-get)?\s+"),
    re.compile(r"--full-train\b"),
)

_READ_ONLY_TOOLS = {
    "read_file",
    "list_dir",
    "search_paper",
    "query_ledger",
    "run_manim_probe",
    "run_threejs_probe",
    "tool_search",
}

_SANDBOX_WRITE_TOOLS = {
    "write_sandbox_file",
    "edit_sandbox_file",
    "run_smoke_python",
    "render_manim_draft",
    "render_threejs_draft",
}


def filter_tools_by_deny_rules(
    tools: list[dict[str, Any]], deny_rules: list[str]
) -> list[dict[str, Any]]:
    """Layer 1 gate: pre-filter denied tools without scrambling primary ordering."""
    deny_set = set(deny_rules)
    return [t for t in tools if t.get("name") not in deny_set]


def _is_within(path_str: str, root: Path) -> bool:
    try:
        target = Path(path_str).resolve()
        return target == root.resolve() or root.resolve() in target.parents
    except OSError:
        return False


def can_use_tool(
    tool_name: str,
    args: dict[str, Any],
    workspace_dir: Path,
    deny_rules: list[str] | None = None,
) -> PermissionDecision:
    """Layer 2/3 gate: parameter-level semantic check returning L0/L1/L2/DENY."""
    if deny_rules and tool_name in set(deny_rules):
        return PermissionDecision(
            level=PermissionLevel.DENY,
            allowed_without_prompt=False,
            reason=f"Tool {tool_name} matched static deny rules",
        )

    cmd = str(args.get("command", ""))
    for pat in _HARD_DENY_PATTERNS:
        if pat.search(cmd):
            return PermissionDecision(
                level=PermissionLevel.DENY,
                allowed_without_prompt=False,
                reason=f"Command matched destructive block pattern: {pat.pattern}",
            )

    if tool_name in _READ_ONLY_TOOLS:
        return PermissionDecision(
            level=PermissionLevel.L0_ALLOW,
            allowed_without_prompt=True,
            reason="Read-only lookup or deterministic probe auto-allowed at L0",
        )

    target_path = args.get("path") or args.get("target_path")
    if target_path and not _is_within(str(target_path), workspace_dir):
        return PermissionDecision(
            level=PermissionLevel.L2_APPROVAL_REQUIRED,
            allowed_without_prompt=False,
            requires_interrupt=True,
            reason=f"Target path {target_path} escapes workspace {workspace_dir}; approval required",
        )

    if tool_name in _SANDBOX_WRITE_TOOLS:
        timeout_s = int(args.get("timeout_seconds", 60))
        if timeout_s > 300:
            return PermissionDecision(
                level=PermissionLevel.L2_APPROVAL_REQUIRED,
                allowed_without_prompt=False,
                requires_interrupt=True,
                reason=f"Timeout {timeout_s}s exceeds smoke-test limit (300s); L2 approval required",
            )
        return PermissionDecision(
            level=PermissionLevel.L1_SANDBOX_WRITE,
            allowed_without_prompt=True,
            reason="Scoped workspace write or short run auto-allowed at L1",
        )

    for pat in _L2_COMMAND_PATTERNS:
        if pat.search(cmd):
            return PermissionDecision(
                level=PermissionLevel.L2_APPROVAL_REQUIRED,
                allowed_without_prompt=False,
                requires_interrupt=True,
                reason=f"Command matched L2 approval rule: {pat.pattern}",
            )

    return PermissionDecision(
        level=PermissionLevel.L2_APPROVAL_REQUIRED,
        allowed_without_prompt=False,
        requires_interrupt=True,
        reason=f"Unknown or elevated tool {tool_name} defaults to L2 approval",
    )
