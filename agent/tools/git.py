"""Read-only workspace-scoped Git LangChain tools (shell=False)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.permissions import RiskLevel
from agent.tools.base import SandboxError, is_sensitive_path, resolve_safe_path

_MAX_ARG_BATCH_CHARS = 8000


class GitStatusArgs(BaseModel):
    """Arguments for inspecting git working tree status."""


class GitDiffArgs(BaseModel):
    """Arguments for inspecting git diffs."""

    path: str | None = Field(
        default=None,
        description="Optional file or directory path relative to the workspace.",
    )
    staged: bool = Field(
        default=False,
        description="If true, inspect staged changes (--cached) instead of unstaged changes.",
    )


class GitLogArgs(BaseModel):
    """Arguments for viewing compact git commit history."""

    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of commits to show (1-50).",
    )
    path: str | None = Field(
        default=None,
        description="Optional file or directory path relative to the workspace.",
    )


def _run_git(
    workspace: Path,
    args: list[str],
    timeout: int,
) -> tuple[int, str, str] | str:
    """Execute ``git`` without a shell and with optional index locks disabled."""
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        proc = subprocess.run(
            ["git", *args],
            shell=False,
            cwd=workspace.resolve(),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError:
        return "Error: git executable not found on PATH."
    except subprocess.TimeoutExpired:
        return f"Error: git command timed out after {timeout}s."
    return proc.returncode, proc.stdout, proc.stderr


def _format_git_error(code: int, stdout: str, stderr: str) -> str:
    detail = stderr.strip() or stdout.strip() or f"git exited with code {code}"
    return f"Error: {detail}"


def _validate_git_path(workspace: Path, raw_path: str | None) -> tuple[str | None, str | None]:
    """Validate an optional git path against flag injection, sandbox escapes, and secrets."""
    if raw_path is None:
        return None, None
    cleaned = raw_path.strip()
    if not cleaned:
        return None, None
    if cleaned.startswith("-"):
        return None, f"Error: Invalid path (cannot start with '-'): {raw_path}"
    try:
        resolved = resolve_safe_path(workspace, cleaned)
    except SandboxError as exc:
        return None, f"Error: {exc}"
    return resolved.relative_to(workspace.resolve()).as_posix(), None


def _chunk_paths(paths: list[str], max_chars: int = _MAX_ARG_BATCH_CHARS) -> list[list[str]]:
    chunks: list[list[str]] = []
    current: list[str] = []
    size = 0
    for item in paths:
        item_len = len(item) + 1
        if current and size + item_len > max_chars:
            chunks.append(current)
            current = []
            size = 0
        current.append(item)
        size += item_len
    if current:
        chunks.append(current)
    return chunks


def make_git_status_tool(workspace: Path, timeout: int = 60) -> StructuredTool:
    """Create the read-only ``git_status`` LangChain tool."""

    def git_status() -> str:
        result = _run_git(workspace, ["status", "--short", "--branch", "--", "."], timeout)
        if isinstance(result, str):
            return result
        code, stdout, stderr = result
        if code != 0:
            return _format_git_error(code, stdout, stderr)
        output = stdout.rstrip("\n")
        return output if output else "(clean working tree)"

    return StructuredTool.from_function(
        func=git_status,
        name="git_status",
        description="Show concise git branch and working tree status for the workspace.",
        args_schema=GitStatusArgs,
        metadata={"risk_level": RiskLevel.READ},
    )


def make_git_diff_tool(workspace: Path, timeout: int = 60) -> StructuredTool:
    """Create the read-only ``git_diff`` LangChain tool with sensitive-file filtering."""

    def git_diff(path: str | None = None, staged: bool = False) -> str:
        rel_path, err = _validate_git_path(workspace, path)
        if err is not None:
            return err

        base = ["diff", "--relative"]
        if staged:
            base.append("--cached")

        if rel_path is not None:
            result = _run_git(workspace, [*base, "--", rel_path], timeout)
            if isinstance(result, str):
                return result
            code, stdout, stderr = result
            if code != 0:
                return _format_git_error(code, stdout, stderr)
            output = stdout.rstrip("\n")
            return output if output else "(no changes)"

        names_result = _run_git(workspace, [*base, "--name-only", "-z", "--", "."], timeout)
        if isinstance(names_result, str):
            return names_result
        code, names_stdout, names_stderr = names_result
        if code != 0:
            return _format_git_error(code, names_stdout, names_stderr)

        seen: set[str] = set()
        safe_paths: list[str] = []
        skipped_sensitive = 0
        for entry in names_stdout.split("\x00"):
            if not entry or entry in seen:
                continue
            seen.add(entry)
            if is_sensitive_path(Path(entry)):
                skipped_sensitive += 1
                continue
            safe_paths.append(entry)

        if not safe_paths:
            if skipped_sensitive:
                return f"(no non-sensitive changes; skipped {skipped_sensitive} sensitive file(s))"
            return "(no changes)"

        diff_parts: list[str] = []
        for batch in _chunk_paths(safe_paths):
            batch_result = _run_git(workspace, [*base, "--", *batch], timeout)
            if isinstance(batch_result, str):
                return batch_result
            code, stdout, stderr = batch_result
            if code != 0:
                return _format_git_error(code, stdout, stderr)
            if stdout:
                diff_parts.append(stdout.rstrip("\n"))

        combined = "\n".join(diff_parts)
        if not combined:
            if skipped_sensitive:
                return f"(no non-sensitive changes; skipped {skipped_sensitive} sensitive file(s))"
            return "(no changes)"
        if skipped_sensitive:
            return f"[skipped {skipped_sensitive} sensitive file(s) from diff]\n{combined}"
        return combined

    return StructuredTool.from_function(
        func=git_diff,
        name="git_diff",
        description=(
            "Show unstaged or staged git diff for the workspace (automatically skips "
            "sensitive credential/key files)."
        ),
        args_schema=GitDiffArgs,
        metadata={"risk_level": RiskLevel.READ},
    )


def make_git_log_tool(workspace: Path, timeout: int = 60) -> StructuredTool:
    """Create the read-only ``git_log`` LangChain tool."""

    def git_log(limit: int = 10, path: str | None = None) -> str:
        rel_path, err = _validate_git_path(workspace, path)
        if err is not None:
            return err

        target = rel_path if rel_path is not None else "."
        result = _run_git(workspace, ["log", "--oneline", "-n", str(limit), "--", target], timeout)
        if isinstance(result, str):
            return result
        code, stdout, stderr = result
        if code != 0:
            if "does not have any commits" in stderr.lower():
                return "(no commits found)"
            return _format_git_error(code, stdout, stderr)
        output = stdout.rstrip("\n")
        return output if output else "(no commits found)"

    return StructuredTool.from_function(
        func=git_log,
        name="git_log",
        description="Show concise git commit history (--oneline) for the workspace.",
        args_schema=GitLogArgs,
        metadata={"risk_level": RiskLevel.READ},
    )
