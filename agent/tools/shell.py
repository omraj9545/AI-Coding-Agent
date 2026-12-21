"""Local shell command execution LangChain tool."""

from __future__ import annotations

import subprocess
from pathlib import Path

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.permissions import RiskLevel


class RunCommandArgs(BaseModel):
    """Arguments for running a shell command."""

    command: str = Field(description="Shell command to execute.")


def _format_result(exit_code: int, stdout: str, stderr: str) -> str:
    """Format command exit status and output streams consistently."""
    return f"exit_code: {exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}"


def make_run_command_tool(workspace: Path, timeout: int = 60) -> StructuredTool:
    """Create the local ``run_command`` LangChain tool."""

    def run_command(command: str) -> str:
        if not command.strip():
            return "Error: command must not be empty."

        workspace_root = workspace.resolve()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=workspace_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after {timeout}s."

        return _format_result(proc.returncode, proc.stdout, proc.stderr)

    return StructuredTool.from_function(
        func=run_command,
        name="run_command",
        description="Execute a shell command locally inside the workspace directory.",
        args_schema=RunCommandArgs,
        metadata={"risk_level": RiskLevel.EXEC},
    )
