"""Workspace-sandboxed filesystem LangChain tools."""

from __future__ import annotations

import os
import shutil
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

_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv"})


class ReadFileArgs(BaseModel):
    """Arguments for reading a file."""

    path: str = Field(description="Path to the file relative to the workspace.")
    start_line: int | None = Field(default=None, description="1-based inclusive start line.")
    end_line: int | None = Field(default=None, description="1-based inclusive end line.")


class WriteFileArgs(BaseModel):
    """Arguments for writing a file."""

    path: str = Field(description="Path to the file relative to the workspace.")
    content: str = Field(description="UTF-8 content to write to the file.")


class EditFileArgs(BaseModel):
    """Arguments for exact string replacement inside a file."""

    path: str = Field(description="Path to the file relative to the workspace.")
    old_string: str = Field(description="Exact text to replace.")
    new_string: str = Field(description="Replacement text.")
    replace_all: bool = Field(default=False, description="Replace all occurrences if true.")


class ListDirArgs(BaseModel):
    """Arguments for listing directory contents."""

    path: str = Field(default=".", description="Directory path relative to the workspace.")


class DeleteFileArgs(BaseModel):
    """Arguments for deleting a single file."""

    path: str = Field(description="Path to the file relative to the workspace.")


class MoveFileArgs(BaseModel):
    """Arguments for moving or renaming a file or directory."""

    source: str = Field(description="Existing path relative to the workspace.")
    destination: str = Field(description="Target path relative to the workspace.")
    overwrite: bool = Field(
        default=False,
        description="Replace an existing destination file if true.",
    )


class GlobFilesArgs(BaseModel):
    """Arguments for recursively finding files by glob pattern."""

    pattern: str = Field(
        description="Glob pattern relative to path (e.g. '*.py', '**/*.ts', 'src/**/*.md')."
    )
    path: str = Field(default=".", description="Base directory relative to the workspace.")
    max_results: int = Field(
        default=200,
        ge=1,
        le=500,
        description="Maximum number of matching file paths to return (1-500).",
    )


def make_read_file_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``read_file`` LangChain tool."""

    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        if start_line is not None and start_line < 1:
            return "Error: start_line must be >= 1."
        if end_line is not None and end_line < 1:
            return "Error: end_line must be >= 1."
        if start_line is not None and end_line is not None and start_line > end_line:
            return f"Error: Invalid line range ({start_line} > {end_line})."

        target = resolve_safe_path(workspace, path)
        if not target.exists():
            return f"Error: File not found: {path}"
        if target.is_dir():
            return f"Error: Path is a directory, not a file: {path}"

        try:
            size_bytes = target.stat().st_size
        except OSError as exc:
            return f"Error: Could not stat file {path}: {exc}"
        if size_bytes > MAX_TEXT_FILE_BYTES:
            return (
                f"Error: File exceeds 2 MiB read limit ({size_bytes} bytes): {path}"
            )

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: File is not valid UTF-8 text: {path}"

        lines = content.splitlines()
        total = len(lines)
        if total == 0:
            return ""

        start = start_line if start_line is not None else 1
        end = end_line if end_line is not None else total
        if start > total:
            return f"Error: start_line {start} exceeds file length ({total})."

        end = min(end, total)
        return "\n".join(
            f"{line_no}: {line}"
            for line_no, line in enumerate(lines[start - 1 : end], start=start)
        )

    return StructuredTool.from_function(
        func=read_file,
        name="read_file",
        description="Read a file inside the workspace with optional 1-based inclusive line range.",
        args_schema=ReadFileArgs,
        metadata={"risk_level": RiskLevel.READ},
    )


def make_write_file_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``write_file`` LangChain tool."""

    def write_file(path: str, content: str) -> str:
        target = resolve_safe_path(workspace, path)
        if target.exists() and target.is_dir():
            return f"Error: Path is a directory, not a file: {path}"

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}."

    return StructuredTool.from_function(
        func=write_file,
        name="write_file",
        description=(
            "Write UTF-8 content to a file inside the workspace, creating parent directories."
        ),
        args_schema=WriteFileArgs,
        metadata={"risk_level": RiskLevel.WRITE},
    )


def make_edit_file_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``edit_file`` LangChain tool."""

    def edit_file(
        path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        if old_string == "":
            return "Error: old_string must not be empty."

        target = resolve_safe_path(workspace, path)
        if not target.exists():
            return f"Error: File not found: {path}"
        if target.is_dir():
            return f"Error: Path is a directory, not a file: {path}"

        try:
            size_bytes = target.stat().st_size
        except OSError as exc:
            return f"Error: Could not stat file {path}: {exc}"
        if size_bytes > MAX_TEXT_FILE_BYTES:
            return (
                f"Error: File exceeds 2 MiB read limit ({size_bytes} bytes): {path}"
            )

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: File is not valid UTF-8 text: {path}"

        count = content.count(old_string)
        if count == 0:
            return f"Error: old_string not found in {path}."
        if count > 1 and not replace_all:
            return (
                f"Error: old_string matched {count} locations in {path}. "
                "Provide more context or set replace_all=True."
            )

        if replace_all:
            updated = content.replace(old_string, new_string)
            replaced = count
        else:
            updated = content.replace(old_string, new_string, 1)
            replaced = 1

        target.write_text(updated, encoding="utf-8")
        return f"Replaced {replaced} occurrence(s) in {path}."

    return StructuredTool.from_function(
        func=edit_file,
        name="edit_file",
        description="Replace exact text inside a file in the workspace.",
        args_schema=EditFileArgs,
        metadata={"risk_level": RiskLevel.WRITE},
    )


def make_list_dir_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``list_dir`` LangChain tool."""

    def list_dir(path: str = ".") -> str:
        target = resolve_safe_path(workspace, path)
        if not target.exists():
            return f"Error: Directory not found: {path}"
        if not target.is_dir():
            return f"Error: Path is not a directory: {path}"

        entries = [entry for entry in target.iterdir() if entry.name not in _SKIP_DIRS]
        entries.sort(key=lambda p: p.name)
        if not entries:
            return "(empty directory)"

        return "\n".join(f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries)

    return StructuredTool.from_function(
        func=list_dir,
        name="list_dir",
        description="List files and directories inside a workspace directory.",
        args_schema=ListDirArgs,
        metadata={"risk_level": RiskLevel.READ},
    )


def make_delete_file_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``delete_file`` LangChain tool."""

    def delete_file(path: str) -> str:
        target = resolve_safe_path(workspace, path)
        if not target.exists():
            return f"Error: File not found: {path}"
        if target.is_dir():
            return (
                "Error: Refusing to delete directory; delete_file only removes single files: "
                f"{path}"
            )
        try:
            target.unlink()
        except OSError as exc:
            return f"Error: Could not delete {path}: {exc}"
        return f"Deleted {path}."

    return StructuredTool.from_function(
        func=delete_file,
        name="delete_file",
        description="Delete a single file inside the workspace (refuses directories).",
        args_schema=DeleteFileArgs,
        metadata={"risk_level": RiskLevel.WRITE},
    )


def make_move_file_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``move_file`` LangChain tool."""

    def move_file(source: str, destination: str, overwrite: bool = False) -> str:
        src = resolve_safe_path(workspace, source)
        dst = resolve_safe_path(workspace, destination)
        if not src.exists():
            return f"Error: Source path not found: {source}"
        if src == dst:
            return "Error: Source and destination are the same path."
        if dst.exists():
            if dst.is_dir():
                return f"Error: Destination is an existing directory: {destination}"
            if src.is_dir():
                return f"Error: Cannot overwrite an existing file with a directory: {destination}"
            if not overwrite:
                return (
                    f"Error: Destination already exists: {destination} "
                    "(set overwrite=True to replace)."
                )

        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                os.replace(src, dst)
            else:
                shutil.move(str(src), str(dst))
        except OSError as exc:
            return f"Error: Could not move {source} to {destination}: {exc}"
        return f"Moved {source} to {destination}."

    return StructuredTool.from_function(
        func=move_file,
        name="move_file",
        description="Move or rename a file or directory inside the workspace.",
        args_schema=MoveFileArgs,
        metadata={"risk_level": RiskLevel.WRITE},
    )


def make_glob_files_tool(workspace: Path) -> StructuredTool:
    """Create the workspace-sandboxed ``glob_files`` LangChain tool."""

    def glob_files(pattern: str, path: str = ".", max_results: int = 200) -> str:
        cleaned_pattern = pattern.strip()
        if not cleaned_pattern:
            return "Error: pattern must not be empty."

        target = resolve_safe_path(workspace, path)
        if not target.exists():
            return f"Error: Path not found: {path}"
        if not target.is_dir():
            return f"Error: Path is not a directory: {path}"

        workspace_root = workspace.resolve()
        matched: list[str] = []
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = [d for d in sorted(dirnames) if d not in DEFAULT_SKIP_DIRS]
            for filename in sorted(filenames):
                candidate = Path(dirpath) / filename
                resolved = candidate.resolve()
                if not resolved.is_relative_to(workspace_root):
                    continue
                if not resolved.is_file():
                    continue
                rel_ws = resolved.relative_to(workspace_root)
                if is_sensitive_path(rel_ws):
                    continue
                rel_base = resolved.relative_to(target).as_posix()
                if matches_glob(rel_base, cleaned_pattern):
                    matched.append(rel_ws.as_posix())

        if not matched:
            return "No files matched."

        matched.sort()
        total = len(matched)
        shown = matched[:max_results]
        output = "\n".join(shown)
        if total > max_results:
            output += f"\n[... showing first {max_results} of {total} matches ...]"
        return output

    return StructuredTool.from_function(
        func=glob_files,
        name="glob_files",
        description="Recursively find workspace files matching a glob pattern.",
        args_schema=GlobFilesArgs,
        metadata={"risk_level": RiskLevel.READ},
    )
