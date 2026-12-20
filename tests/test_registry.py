"""Tests for ToolRegistry, BaseTool/PydanticTool, SearchTool, and RunCommandTool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from agent.permissions import RiskLevel
from agent.tools.base import BaseTool, PydanticTool, ToolRegistry
from agent.tools.search import SearchTool
from agent.tools.shell import RunCommandTool


class _EchoTool(BaseTool):
    name = "echo"
    description = "Echo a message."
    risk_level = RiskLevel.READ

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }

    def execute(self, arguments: dict[str, Any]) -> str:
        return str(arguments["text"])


class _AddArgs(BaseModel):
    a: int
    b: int


class _AddTool(PydanticTool):
    name = "add"
    description = "Add two integers."
    risk_level = RiskLevel.READ
    args_model = _AddArgs

    def run(self, args: _AddArgs) -> str:
        return str(args.a + args.b)


class _BoomTool(BaseTool):
    name = "boom"
    description = "Always raises."
    risk_level = RiskLevel.READ

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    def execute(self, arguments: dict[str, Any]) -> str:
        raise RuntimeError("kaboom")


def test_register_custom_tools_and_openai_schemas() -> None:
    """BaseTool and PydanticTool register and export OpenAI function schemas."""
    registry = ToolRegistry()
    registry.register(_EchoTool())
    registry.register(_AddTool())

    schemas = registry.openai_schemas()
    assert len(schemas) == 2

    by_name = {schema["function"]["name"]: schema for schema in schemas}
    for schema in by_name.values():
        assert schema["type"] == "function"
        assert "description" in schema["function"]
        assert schema["function"]["parameters"]["type"] == "object"

    assert registry.execute("echo", '{"text": "hi"}') == "hi"
    assert registry.execute("add", '{"a": 2, "b": 3}') == "5"


def test_duplicate_registration_raises_value_error() -> None:
    """Registering two tools with the same name raises ValueError."""
    registry = ToolRegistry()
    registry.register(_EchoTool())
    with pytest.raises(ValueError):
        registry.register(_EchoTool())


def test_registry_error_handling() -> None:
    """Malformed JSON, non-dict JSON, validation, unknown, and runtime errors."""
    registry = ToolRegistry()
    registry.register(_AddTool())
    registry.register(_BoomTool())

    assert registry.execute("add", "{bad json").startswith("Error:")
    assert registry.execute("add", "[1, 2]").startswith("Error:")
    assert registry.execute("add", '"just a string"').startswith("Error:")
    assert registry.execute("add", '{"a": "not-an-int"}').startswith("Error:")
    assert registry.execute("missing", "{}").startswith("Error:")
    assert registry.execute("boom", "{}").startswith("Error:")


def test_registry_truncates_long_output() -> None:
    """Registry truncates tool outputs exceeding max_output_chars."""
    registry = ToolRegistry(max_output_chars=200)
    registry.register(_EchoTool())

    result = registry.execute("echo", {"text": "x" * 2000})
    assert "[... truncated " in result
    assert len(result) < 2000


def test_search_tool_matches_and_skips_ignored(tmp_path: Path) -> None:
    """SearchTool finds matches recursively and skips ignored directories."""
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "hello.py").write_text(
        "def greet():\n    return 'Needle'\n", encoding="utf-8"
    )
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "ignored.txt").write_text("Needle\n", encoding="utf-8")

    tool = SearchTool(tmp_path)
    result = tool.execute({"pattern": "Needle"})
    no_match = tool.execute({"pattern": "NoSuchSymbolXYZ"})

    assert "hello.py:2:" in result
    assert "ignored.txt" not in result
    assert "no matches" in no_match.lower()


def test_run_command_local_executes_in_workspace(tmp_path: Path) -> None:
    """RunCommandTool runs local commands inside the workspace directory."""
    tool = RunCommandTool(tmp_path, timeout=15)
    result = tool.execute({"command": "echo hello-local"})

    assert "hello-local" in result
    assert "0" in result
