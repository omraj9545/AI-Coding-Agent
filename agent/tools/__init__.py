"""Built-in LangChain tool factories and default toolset builder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool

from agent.permissions import RiskLevel
from agent.tools.base import (
    DEFAULT_SKIP_DIRS,
    MAX_TEXT_FILE_BYTES,
    SandboxError,
    is_sensitive_path,
    matches_glob,
    resolve_safe_path,
    truncate_output,
)
from agent.tools.fs import (
    make_delete_file_tool,
    make_edit_file_tool,
    make_glob_files_tool,
    make_list_dir_tool,
    make_move_file_tool,
    make_read_file_tool,
    make_write_file_tool,
)
from agent.tools.git import make_git_diff_tool, make_git_log_tool, make_git_status_tool
from agent.tools.search import make_search_tool
from agent.tools.shell import make_run_command_tool
from agent.tools.web import make_web_fetch_tool, make_web_search_tool

if TYPE_CHECKING:
    from agent.config import Settings

__all__ = [
    "DEFAULT_SKIP_DIRS",
    "MAX_TEXT_FILE_BYTES",
    "SandboxError",
    "build_default_tools",
    "get_tool_risk_levels",
    "is_sensitive_path",
    "make_delete_file_tool",
    "make_edit_file_tool",
    "make_git_diff_tool",
    "make_git_log_tool",
    "make_git_status_tool",
    "make_glob_files_tool",
    "make_list_dir_tool",
    "make_move_file_tool",
    "make_read_file_tool",
    "make_run_command_tool",
    "make_search_tool",
    "make_web_fetch_tool",
    "make_web_search_tool",
    "make_write_file_tool",
    "matches_glob",
    "resolve_safe_path",
    "truncate_output",
]


def build_default_tools(settings: Settings) -> list[BaseTool]:
    """Build all built-in LangChain tools configured for ``settings``."""
    workspace = settings.workspace_dir
    return [
        make_read_file_tool(workspace=workspace),
        make_write_file_tool(workspace=workspace),
        make_edit_file_tool(workspace=workspace),
        make_delete_file_tool(workspace=workspace),
        make_move_file_tool(workspace=workspace),
        make_list_dir_tool(workspace=workspace),
        make_glob_files_tool(workspace=workspace),
        make_search_tool(workspace=workspace),
        make_git_status_tool(workspace=workspace, timeout=settings.command_timeout),
        make_git_diff_tool(workspace=workspace, timeout=settings.command_timeout),
        make_git_log_tool(workspace=workspace, timeout=settings.command_timeout),
        make_run_command_tool(workspace=workspace, timeout=settings.command_timeout),
        make_web_search_tool(timeout=settings.web_timeout),
        make_web_fetch_tool(timeout=settings.web_timeout),
    ]


def get_tool_risk_levels(tools: Sequence[BaseTool]) -> dict[str, RiskLevel]:
    """Extract ``RiskLevel`` metadata for each tool, defaulting missing metadata to ``EXEC``."""
    risk_levels: dict[str, RiskLevel] = {}
    for tool in tools:
        raw_risk = (tool.metadata or {}).get("risk_level")
        if isinstance(raw_risk, RiskLevel):
            risk_levels[tool.name] = raw_risk
        elif isinstance(raw_risk, str):
            risk_levels[tool.name] = RiskLevel(raw_risk)
        else:
            # Fail safe if a custom tool forgets to declare risk metadata.
            risk_levels[tool.name] = RiskLevel.EXEC
    return risk_levels
