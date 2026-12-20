"""Risk classification, dangerous-command detection, and interactive permissions."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from enum import StrEnum
from typing import Any


class RiskLevel(StrEnum):
    """Risk tier assigned to each tool."""

    READ = "read"
    WRITE = "write"
    EXEC = "exec"


_DANGEROUS_COMMAND_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\brm\s+(?:-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*)\b",
            re.IGNORECASE,
        ),
        "Recursive forced deletion (rm -rf)",
    ),
    (
        re.compile(
            r"\brm\b(?=.*\s(?:-r|--recursive)\b)(?=.*\s(?:-f|--force)\b)",
            re.IGNORECASE,
        ),
        "Recursive forced deletion (rm -r -f)",
    ),
    (re.compile(r"\bsudo\b", re.IGNORECASE), "Privilege escalation (sudo)"),
    (re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE), "Filesystem formatting (mkfs)"),
    (re.compile(r"\bdd\b.*\bif=", re.IGNORECASE), "Raw disk/block write (dd if=)"),
    (
        re.compile(r"\bchmod\b.*\b0?777\b", re.IGNORECASE),
        "World-writable permissions (chmod 777)",
    ),
    (
        re.compile(
            r"\b(?:curl|wget)\b.*\|\s*(?:sh|bash|zsh|dash|ksh|pwsh|powershell)\b",
            re.IGNORECASE,
        ),
        "Piped remote script execution (curl/wget | sh)",
    ),
    (re.compile(r"\bgit\s+reset\b.*\s--hard\b", re.IGNORECASE), "Destructive git reset (--hard)"),
    (
        re.compile(r"\bgit\s+push\b.*(?:\s--force(?:\s|$)|\s-f(?:\s|$))", re.IGNORECASE),
        "Force push (git push --force / -f)",
    ),
    (re.compile(r"\b(?:shutdown|reboot)\b", re.IGNORECASE), "System shutdown or reboot"),
    (
        re.compile(r"\b(?:rd|rmdir)\b.*\s/s(?:\s|$)", re.IGNORECASE),
        "Recursive Windows directory deletion (rd /s)",
    ),
    (
        re.compile(r"\bdel\b(?=.*\s/f(?:\s|$))(?=.*\s/s(?:\s|$))", re.IGNORECASE),
        "Recursive forced Windows file deletion (del /f /s)",
    ),
    (
        re.compile(r"\bformat-volume\b", re.IGNORECASE),
        "Windows volume formatting (Format-Volume)",
    ),
]


def is_dangerous_command(command: str) -> str | None:
    """Return a short warning reason if a shell command matches a destructive pattern."""
    for pattern, reason in _DANGEROUS_COMMAND_RULES:
        if pattern.search(command):
            return reason
    return None


def _summarize_args(args: dict[str, Any], max_len: int = 240) -> str:
    """Format tool arguments concisely for user approval prompts."""
    try:
        rendered = json.dumps(args, ensure_ascii=False)
    except TypeError:
        rendered = str(args)
    if len(rendered) > max_len:
        return rendered[: max_len - 3] + "..."
    return rendered


class PermissionManager:
    """Handles tool execution approvals with fail-safe non-interactive defaults."""

    def __init__(
        self,
        input_fn: Callable[[str], str] | None = None,
        output_fn: Callable[[str], None] | None = None,
        is_tty: Callable[[], bool] | None = None,
    ) -> None:
        self._has_custom_input = input_fn is not None
        self._input_fn: Callable[[str], str] = input_fn if input_fn is not None else input
        self._output_fn: Callable[[str], None] = output_fn if output_fn is not None else print
        self._is_tty: Callable[[], bool] = is_tty if is_tty is not None else sys.stdin.isatty
        self._always_allowed: set[RiskLevel] = set()

    def check(self, tool_name: str, risk_level: RiskLevel, args: dict[str, Any]) -> bool:
        """Return True if the tool call is permitted, prompting the user when required."""
        if risk_level == RiskLevel.READ:
            return True

        danger_reason: str | None = None
        if risk_level == RiskLevel.EXEC:
            command = str(args.get("command", ""))
            danger_reason = is_dangerous_command(command)

        if danger_reason is None and risk_level in self._always_allowed:
            return True

        if not self._has_custom_input and not self._is_tty():
            self._output_fn(
                f"Permission denied for '{tool_name}' ({risk_level.value}): "
                "non-interactive session."
            )
            return False

        if danger_reason is not None:
            command = str(args.get("command", ""))
            self._output_fn("============================================================")
            self._output_fn(f"HIGH-RISK COMMAND WARNING: {danger_reason}")
            self._output_fn(f"Tool: {tool_name} ({risk_level.value})")
            self._output_fn(f"Command: {command}")
            self._output_fn("Always-allow is disabled for dangerous commands.")
            self._output_fn("============================================================")
            reply = self._safe_prompt("Allow this HIGH-RISK command once? [y/n]: ")
            if reply in {"y", "yes"}:
                return True
            if reply in {"a", "always"}:
                self._output_fn(
                    "High-risk commands cannot be auto-allowed for the session; denying."
                )
            return False

        self._output_fn(
            f"Permission required: {tool_name} ({risk_level.value}) args={_summarize_args(args)}"
        )
        reply = self._safe_prompt(
            f"Allow {tool_name} ({risk_level.value})? [y=yes / n=no / a=always]: "
        )
        if reply in {"y", "yes"}:
            return True
        if reply in {"a", "always"}:
            self._always_allowed.add(risk_level)
            return True
        return False

    def _safe_prompt(self, prompt: str) -> str:
        try:
            return self._input_fn(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "n"
