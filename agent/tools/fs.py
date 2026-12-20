"""Workspace-sandboxed filesystem tools."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agent.permissions import RiskLevel
from agent.tools.base import PydanticTool, resolve_safe_path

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


class ReadFileTool(PydanticTool):
    """Read a UTF-8 text file with 1-based line numbers."""

    name = "read_file"
    description = "Read a file inside the workspace with optional 1-based inclusive line range."
    risk_level = RiskLevel.READ
    args_model = ReadFileArgs

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    def run(self, args: ReadFileArgs) -> str:
        """Read and return numbered lines from the target file."""
        if args.start_line is not None and args.start_line < 1:
            return "Error: start_line must be >= 1."
        if args.end_line is not None and args.end_line < 1:
            return "Error: end_line must be >= 1."
        if (
            args.start_line is not None
            and args.end_line is not None
            and args.start_line > args.end_line
        ):
            return f"Error: Invalid line range ({args.start_line} > {args.end_line})."

        target = resolve_safe_path(self.workspace, args.path)
        if not target.exists():
            return f"Error: File not found: {args.path}"
        if target.is_dir():
            return f"Error: Path is a directory, not a file: {args.path}"

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: File is not valid UTF-8 text: {args.path}"

        lines = content.splitlines()
        total = len(lines)
        if total == 0:
            return ""

        start = args.start_line if args.start_line is not None else 1
        end = args.end_line if args.end_line is not None else total
        if start > total:
            return f"Error: start_line {start} exceeds file length ({total})."

        end = min(end, total)
        return "\n".join(
            f"{line_no}: {line}"
            for line_no, line in enumerate(lines[start - 1 : end], start=start)
        )


class WriteFileTool(PydanticTool):
    """Create or overwrite a UTF-8 file inside the workspace."""

    name = "write_file"
    description = "Write UTF-8 content to a file inside the workspace, creating parent directories."
    risk_level = RiskLevel.WRITE
    args_model = WriteFileArgs

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    def run(self, args: WriteFileArgs) -> str:
        """Create parent directories if needed and write content as UTF-8."""
        target = resolve_safe_path(self.workspace, args.path)
        if target.exists() and target.is_dir():
            return f"Error: Path is a directory, not a file: {args.path}"

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8")
        return f"Wrote {len(args.content)} chars to {args.path}."


class EditFileTool(PydanticTool):
    """Replace an exact string inside a workspace file."""

    name = "edit_file"
    description = "Replace exact text inside a file in the workspace."
    risk_level = RiskLevel.WRITE
    args_model = EditFileArgs

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    def run(self, args: EditFileArgs) -> str:
        """Apply a safe exact replacement in the target file."""
        if args.old_string == "":
            return "Error: old_string must not be empty."

        target = resolve_safe_path(self.workspace, args.path)
        if not target.exists():
            return f"Error: File not found: {args.path}"
        if target.is_dir():
            return f"Error: Path is a directory, not a file: {args.path}"

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return f"Error: File is not valid UTF-8 text: {args.path}"

        count = content.count(args.old_string)
        if count == 0:
            return f"Error: old_string not found in {args.path}."
        if count > 1 and not args.replace_all:
            return (
                f"Error: old_string matched {count} locations in {args.path}. "
                "Provide more context or set replace_all=True."
            )

        if args.replace_all:
            updated = content.replace(args.old_string, args.new_string)
            replaced = count
        else:
            updated = content.replace(args.old_string, args.new_string, 1)
            replaced = 1

        target.write_text(updated, encoding="utf-8")
        return f"Replaced {replaced} occurrence(s) in {args.path}."


class ListDirTool(PydanticTool):
    """List sorted entries in a workspace directory."""

    name = "list_dir"
    description = "List files and directories inside a workspace directory."
    risk_level = RiskLevel.READ
    args_model = ListDirArgs

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace

    def run(self, args: ListDirArgs) -> str:
        """Return sorted directory entries with trailing '/' for subdirectories."""
        target = resolve_safe_path(self.workspace, args.path)
        if not target.exists():
            return f"Error: Directory not found: {args.path}"
        if not target.is_dir():
            return f"Error: Path is not a directory: {args.path}"

        entries = [entry for entry in target.iterdir() if entry.name not in _SKIP_DIRS]
        entries.sort(key=lambda p: p.name)
        if not entries:
            return "(empty directory)"

        return "\n".join(f"{entry.name}/" if entry.is_dir() else entry.name for entry in entries)
