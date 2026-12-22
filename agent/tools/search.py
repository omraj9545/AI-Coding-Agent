"""Workspace-sandboxed pure-Python text search LangChain tool."""

from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.permissions import RiskLevel
from agent.tools.base import (
    DEFAULT_SKIP_DIRS,
    MAX_TEXT_FILE_BYTES,
    is_sensitive_path,
    matches_glob,
    resolve_safe_path,
)


class SearchArgs(BaseModel):
    """Arguments for searching text across workspace files."""

    pattern: str = Field(description="Text or regex pattern to search for.")
    path: str = Field(default=".", description="File or directory path relative to the workspace.")
    is_regex: bool = Field(default=False, description="Interpret pattern as a regular expression.")
    case_sensitive: bool = Field(default=True, description="Perform case-sensitive matching.")
    file_glob: str | None = Field(
        default=None,
        description="Optional glob filter for relative paths or filenames (e.g. '*.py').",
    )
    max_results: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Maximum number of matching lines to return (1-500).",
    )
    context_lines: int = Field(
        default=0,
        ge=0,
        le=3,
        description="Number of context lines before and after each match (0-3).",
    )


def _is_binary_file(file_path: Path) -> bool:
    """Return True if the file appears to contain binary data."""
    try:
        with file_path.open("rb") as handle:
            return b"\x00" in handle.read(8192)
    except OSError:
        return True


def make_search_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``search`` LangChain tool."""

    def search(
        pattern: str,
        path: str = ".",
        is_regex: bool = False,
        case_sensitive: bool = True,
        file_glob: str | None = None,
        max_results: int = 100,
        context_lines: int = 0,
    ) -> str:
        if pattern == "":
            return "Error: pattern must not be empty."

        target = resolve_safe_path(workspace, path)
        if not target.exists():
            return f"Error: Path not found: {path}"

        flags = 0 if case_sensitive else re.IGNORECASE
        expr = pattern if is_regex else re.escape(pattern)
        try:
            compiled = re.compile(expr, flags)
        except re.error as exc:
            return f"Error: Invalid regex pattern: {exc}"

        glob_filter = file_glob.strip() if file_glob and file_glob.strip() else None
        workspace_root = workspace.resolve()
        target_is_dir = target.is_dir()
        files: list[Path] = []
        if not target_is_dir:
            files.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in sorted(dirnames) if d not in DEFAULT_SKIP_DIRS]
                for filename in sorted(filenames):
                    files.append(Path(dirpath) / filename)

        blocks: list[str] = []
        match_count = 0
        truncated = False
        for file_path in files:
            resolved = file_path.resolve()
            if not resolved.is_relative_to(workspace_root):
                continue
            if not resolved.is_file():
                continue
            rel = resolved.relative_to(workspace_root)
            if is_sensitive_path(rel):
                continue
            rel_path = rel.as_posix()
            if glob_filter is not None:
                match_target = (
                    resolved.relative_to(target).as_posix() if target_is_dir else rel_path
                )
                if not matches_glob(match_target, glob_filter):
                    continue
            try:
                if resolved.stat().st_size > MAX_TEXT_FILE_BYTES:
                    continue
            except OSError:
                continue
            if _is_binary_file(resolved):
                continue
            try:
                content = resolved.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            lines = content.splitlines()
            matched_indices: list[int] = []
            for idx, line in enumerate(lines):
                if compiled.search(line):
                    if match_count >= max_results:
                        truncated = True
                        break
                    matched_indices.append(idx)
                    match_count += 1

            if matched_indices:
                if context_lines <= 0:
                    for idx in matched_indices:
                        blocks.append(f"{rel_path}:{idx + 1}: {lines[idx]}")
                else:
                    matched_set = set(matched_indices)
                    ranges: list[list[int]] = []
                    for idx in matched_indices:
                        start = max(0, idx - context_lines)
                        end = min(len(lines) - 1, idx + context_lines)
                        if ranges and start <= ranges[-1][1] + 1:
                            ranges[-1][1] = max(ranges[-1][1], end)
                        else:
                            ranges.append([start, end])
                    for start, end in ranges:
                        hunk = [
                            f"{rel_path}:{i + 1}: {lines[i]}"
                            if i in matched_set
                            else f"{rel_path}-{i + 1}- {lines[i]}"
                            for i in range(start, end + 1)
                        ]
                        blocks.append("\n".join(hunk))

            if truncated:
                break

        if not blocks:
            return "No matches found."

        separator = "\n--\n" if context_lines > 0 else "\n"
        output = separator.join(blocks)
        if truncated:
            output += (
                f"\n[... showing first {max_results} matches; refine pattern or file_glob ...]"
            )
        return output

    return StructuredTool.from_function(
        func=search,
        name="search",
        description="Search for text or regex matches inside files in the workspace.",
        args_schema=SearchArgs,
        metadata={"risk_level": RiskLevel.READ},
    )
