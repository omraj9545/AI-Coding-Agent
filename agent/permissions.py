"""Risk classification, dangerous-command detection, and HITL approval prompting."""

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


def _safe_prompt(input_fn: Callable[[str], str], prompt: str) -> str:
    try:
        return input_fn(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return "n"


def prompt_for_approvals(
    approvals: list[dict[str, Any]],
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
    is_tty: Callable[[], bool] | None = None,
) -> dict[str, str]:
    """Prompt the user for a LangGraph HITL batch and return ``{tool_call_id: decision}``."""
    has_custom_input = input_fn is not None
    read_input: Callable[[str], str] = input_fn if input_fn is not None else input
    emit: Callable[[str], None] = output_fn if output_fn is not None else print
    check_tty: Callable[[], bool] = is_tty if is_tty is not None else sys.stdin.isatty

    decisions: dict[str, str] = {}
    batch_allowed: set[str] = set()

    for item in approvals:
        call_id = str(item["id"])
        tool_name = str(item["name"])
        risk_value = str(item["risk_level"])
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        danger_reason = item.get("danger_reason")

        if danger_reason is None and risk_value in batch_allowed:
            decisions[call_id] = "y"
            continue

        if not has_custom_input and not check_tty():
            emit(
                f"Permission denied for '{tool_name}' ({risk_value}): "
                "non-interactive session."
            )
            decisions[call_id] = "n"
            continue

        if danger_reason is not None:
            command = str(args.get("command", ""))
            emit("============================================================")
            emit(f"HIGH-RISK COMMAND WARNING: {danger_reason}")
            emit(f"Tool: {tool_name} ({risk_value})")
            emit(f"Command: {command}")
            emit("Always-allow is disabled for dangerous commands.")
            emit("============================================================")
            reply = _safe_prompt(read_input, "Allow this HIGH-RISK command once? [y/n]: ")
            if reply in {"y", "yes"}:
                decisions[call_id] = "y"
            else:
                if reply in {"a", "always"}:
                    emit("High-risk commands cannot be auto-allowed for the session; denying.")
                decisions[call_id] = "n"
            continue

        emit(f"Permission required: {tool_name} ({risk_value}) args={_summarize_args(args)}")
        reply = _safe_prompt(
            read_input,
            f"Allow {tool_name} ({risk_value})? [y=yes / n=no / a=always]: ",
        )
        if reply in {"y", "yes"}:
            decisions[call_id] = "y"
        elif reply in {"a", "always"}:
            batch_allowed.add(risk_value)
            decisions[call_id] = "a"
        else:
            decisions[call_id] = "n"

    return decisions
