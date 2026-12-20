"""Core tool abstractions, workspace sandboxing, truncation, and registry."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from agent.permissions import RiskLevel


class SandboxError(ValueError):
    """Raised when a path escapes the workspace sandbox or targets a sensitive file."""


_SENSITIVE_FILENAMES = frozenset({".env", "id_rsa", "id_ed25519"})
_SENSITIVE_SUFFIXES = (".pem", ".key")
_ALLOWED_ENV_NAMES = frozenset({".env.example"})


def is_sensitive_path(relative_path: Path) -> bool:
    """Return True if any path segment matches the sensitive-file denylist."""
    for part in relative_path.parts:
        name = part.lower().rstrip(" .")
        if name in _ALLOWED_ENV_NAMES:
            continue
        if name in _SENSITIVE_FILENAMES:
            return True
        if name.startswith(".env."):
            return True
        if name.endswith(_SENSITIVE_SUFFIXES):
            return True
    return False


def resolve_safe_path(
    workspace: Path,
    raw_path: str,
    *,
    allow_sensitive: bool = False,
) -> Path:
    """Resolve ``raw_path`` inside ``workspace`` or raise ``SandboxError``."""
    if "\x00" in raw_path:
        raise SandboxError("Invalid path: contains null byte.")

    workspace_root = workspace.resolve()
    candidate = Path(raw_path)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (workspace_root / candidate).resolve()
    )

    if not resolved.is_relative_to(workspace_root):
        raise SandboxError(f"Path escapes workspace sandbox: {raw_path}")

    rel_path = resolved.relative_to(workspace_root)
    if not allow_sensitive and is_sensitive_path(rel_path):
        raise SandboxError(f"Access denied to sensitive file: {raw_path}")

    return resolved


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate ``text`` to at most ``max_chars``, keeping 75% head and 25% tail."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""

    # Reserve room for the worst-case marker length so total output never exceeds max_chars.
    max_marker_len = len(f"\n[... truncated {len(text)} chars ...]\n")
    available = max_chars - max_marker_len
    if available <= 0:
        return text[:max_chars]

    head_len = int(available * 0.75)
    tail_len = available - head_len
    omitted = len(text) - head_len - tail_len
    marker = f"\n[... truncated {omitted} chars ...]\n"
    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{head}{marker}{tail}"


class BaseTool(ABC):
    """Abstract base class for agent tools exposed via OpenAI function schemas."""

    name: str
    description: str
    risk_level: RiskLevel

    @property
    @abstractmethod
    def parameters_schema(self) -> dict[str, Any]:
        """Return the JSON Schema describing this tool's parameters."""

    @abstractmethod
    def execute(self, arguments: dict[str, Any]) -> str:
        """Execute the tool with validated or raw dict arguments."""

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize this tool into the OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class PydanticTool(BaseTool, ABC):
    """Base tool whose parameters are defined and validated by a Pydantic model."""

    args_model: type[BaseModel]

    @property
    def parameters_schema(self) -> dict[str, Any]:
        """Return the JSON Schema generated from ``args_model``."""
        return self.args_model.model_json_schema()

    def execute(self, arguments: dict[str, Any]) -> str:
        """Validate ``arguments`` against ``args_model`` and dispatch to ``run``."""
        parsed = self.args_model.model_validate(arguments)
        return self.run(parsed)

    @abstractmethod
    def run(self, args: Any) -> str:
        """Execute the tool with validated Pydantic arguments."""


class ToolRegistry:
    """Registry that exposes OpenAI tool schemas and executes tool calls safely."""

    def __init__(self, max_output_chars: int = 12000) -> None:
        self._tools: dict[str, BaseTool] = {}
        self.max_output_chars = max_output_chars

    def register(self, tool: BaseTool) -> None:
        """Register a tool, raising ``ValueError`` if its name is already registered."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        """Return the tool registered under ``name``, or ``None`` if missing."""
        return self._tools.get(name)

    def list_tools(self) -> list[BaseTool]:
        """Return all registered tools in registration order."""
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling schemas for all registered tools."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> str:
        """Parse arguments, execute the named tool, catch errors, and truncate output."""
        tool = self._tools.get(name)
        if tool is None:
            result = f"Error: Unknown tool '{name}'."
            return truncate_output(result, self.max_output_chars)

        if isinstance(raw_arguments, str):
            try:
                decoded = json.loads(raw_arguments)
            except (json.JSONDecodeError, TypeError) as exc:
                result = f"Error: Invalid JSON arguments: {exc}"
                return truncate_output(result, self.max_output_chars)
            if not isinstance(decoded, dict):
                result = "Error: Invalid JSON arguments: expected a JSON object."
                return truncate_output(result, self.max_output_chars)
            arguments = decoded
        elif isinstance(raw_arguments, dict):
            arguments = raw_arguments
        else:
            result = "Error: Invalid arguments: expected a dict or JSON object string."
            return truncate_output(result, self.max_output_chars)

        try:
            result = tool.execute(arguments)
        except ValidationError as exc:
            result = f"Error: Invalid arguments for '{name}': {exc}"
        except SandboxError as exc:
            result = f"Error: {exc}"
        except Exception as exc:
            result = f"Error: {type(exc).__name__}: {exc}"

        return truncate_output(result, self.max_output_chars)
