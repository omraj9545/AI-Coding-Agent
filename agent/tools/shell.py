"""Local shell command execution tool."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from agent.permissions import RiskLevel
from agent.tools.base import PydanticTool


class RunCommandArgs(BaseModel):
    """Arguments for running a shell command."""

    command: str = Field(description="Shell command to execute.")


def _format_result(exit_code: int, stdout: str, stderr: str) -> str:
    """Format command exit status and output streams consistently."""
    return f"exit_code: {exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}"


class RunCommandTool(PydanticTool):
    """Execute a shell command locally inside the workspace directory."""

    name = "run_command"
    description = "Execute a shell command locally inside the workspace directory."
    risk_level = RiskLevel.EXEC
    args_model = RunCommandArgs

    def __init__(self, workspace: Path, timeout: int = 60) -> None:
        self.workspace = workspace
        self.timeout = timeout

    def run(self, args: RunCommandArgs) -> str:
        """Run ``args.command`` in the workspace directory with a timeout."""
        if not args.command.strip():
            return "Error: command must not be empty."

        workspace_root = self.workspace.resolve()
        try:
            proc = subprocess.run(
                args.command,
                shell=True,
                cwd=workspace_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Error: Command timed out after {self.timeout}s."

        return _format_result(proc.returncode, proc.stdout, proc.stderr)
