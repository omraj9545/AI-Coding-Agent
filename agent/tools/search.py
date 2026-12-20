"""Workspace-sandboxed pure-Python text search tool."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from agent.permissions import RiskLevel
from agent.tools.base import PydanticTool, is_sensitive_path, resolve_safe_path

_SKIP_DIRS = frozenset({".git", ".venv", "__pycache__", "node_modules"})


class SearchArgs(BaseModel):
    """Arguments for searching text across workspace files."""

    pattern: str = Field(description="Text or regex pattern to search for.")
    path: str = Field(default=".", description="File or directory path relative to the workspace.")
    is_regex: bool = Field(default=False, description="Interpret pattern as a regular expression.")
    case_sensitive: bool = Field(default=True, description="Perform case-sensitive matching.")


def _is_binary_file(file_path: Path) -> bool:
    """Return True if the file appears to contain binary data."""
    try:
        with file_path.open("rb") as handle:
            return b"\x00" in handle.read(8192)
    except OSError:
        return True


class SearchTool(PydanticTool):
    """Search for literal text or regex matches inside the workspace."""

    name = "search"
    description = "Search for text or regex matches inside files in the workspace."
    risk_level = RiskLevel.READ
    args_model = SearchArgs

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    def run(self, args: SearchArgs) -> str:
        """Recursively search workspace text files, skipping ignored and sensitive paths."""
        if args.pattern == "":
            return "Error: pattern must not be empty."

        target = resolve_safe_path(self.workspace, args.path)
        if not target.exists():
            return f"Error: Path not found: {args.path}"

        flags = 0 if args.case_sensitive else re.IGNORECASE
        expr = args.pattern if args.is_regex else re.escape(args.pattern)
        try:
            compiled = re.compile(expr, flags)
        except re.error as exc:
            return f"Error: Invalid regex pattern: {exc}"

        workspace_root = self.workspace.resolve()
        files: list[Path] = []
        if target.is_file():
            files.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_DIRS]
                for filename in sorted(filenames):
                    files.append(Path(dirpath) / filename)

        matches: list[str] = []
        for file_path in files:
            resolved = file_path.resolve()
            if not resolved.is_relative_to(workspace_root):
                continue
            if not resolved.is_file() or _is_binary_file(resolved):
                continue
            rel = resolved.relative_to(workspace_root)
            if is_sensitive_path(rel):
                continue
            try:
                content = resolved.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel_path = rel.as_posix()
            for line_no, line in enumerate(content.splitlines(), start=1):
                if compiled.search(line):
                    matches.append(f"{rel_path}:{line_no}: {line}")

        return "\n".join(matches) if matches else "No matches found."
