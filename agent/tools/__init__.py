"""Built-in tool implementations and default registry builder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent.tools.base import (
    BaseTool,
    PydanticTool,
    SandboxError,
    ToolRegistry,
    resolve_safe_path,
    truncate_output,
)
from agent.tools.fs import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from agent.tools.search import SearchTool
from agent.tools.shell import RunCommandTool

if TYPE_CHECKING:
    from agent.config import Settings

__all__ = [
    "BaseTool",
    "EditFileTool",
    "ListDirTool",
    "PydanticTool",
    "ReadFileTool",
    "RunCommandTool",
    "SandboxError",
    "SearchTool",
    "ToolRegistry",
    "WriteFileTool",
    "build_default_registry",
    "resolve_safe_path",
    "truncate_output",
]


def build_default_registry(settings: Settings) -> ToolRegistry:
    """Create a ``ToolRegistry`` populated with all built-in tools."""
    registry = ToolRegistry(max_output_chars=settings.max_tool_output_chars)
    workspace = settings.workspace_dir

    registry.register(ReadFileTool(workspace=workspace))
    registry.register(WriteFileTool(workspace=workspace))
    registry.register(EditFileTool(workspace=workspace))
    registry.register(ListDirTool(workspace=workspace))
    registry.register(SearchTool(workspace=workspace))
    registry.register(
        RunCommandTool(
            workspace=workspace,
            timeout=settings.command_timeout,
        )
    )
    return registry
