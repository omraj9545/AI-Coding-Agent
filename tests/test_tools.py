"""Tests for LangChain toolset construction, schemas, search, shell, and ToolNode middleware."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph

from agent.config import Settings
from agent.graph import AgentState, _build_tool_node
from agent.permissions import RiskLevel
from agent.prompts import build_system_prompt
from agent.tools import build_default_tools, get_tool_risk_levels
from agent.tools.base import MAX_TEXT_FILE_BYTES
from agent.tools.search import make_search_tool
from agent.tools.shell import make_run_command_tool


def test_default_tools_export_openai_schemas_and_risk_metadata() -> None:
    """All 14 built-in LangChain tools expose valid OpenAI function schemas and risk tiers."""
    tools = build_default_tools(Settings())
    names = {tool.name for tool in tools}
    assert names == {
        "read_file",
        "write_file",
        "edit_file",
        "delete_file",
        "move_file",
        "list_dir",
        "glob_files",
        "search",
        "git_status",
        "git_diff",
        "git_log",
        "run_command",
        "web_search",
        "web_fetch",
    }

    risks = get_tool_risk_levels(tools)
    for read_tool in (
        "read_file",
        "list_dir",
        "glob_files",
        "search",
        "git_status",
        "git_diff",
        "git_log",
        "web_search",
        "web_fetch",
    ):
        assert risks[read_tool] == RiskLevel.READ
    for write_tool in ("write_file", "edit_file", "delete_file", "move_file"):
        assert risks[write_tool] == RiskLevel.WRITE
    assert risks["run_command"] == RiskLevel.EXEC

    for tool in tools:
        schema = convert_to_openai_tool(tool)
        assert schema["type"] == "function"
        assert schema["function"]["name"] == tool.name
        assert schema["function"]["parameters"]["type"] == "object"


def test_get_tool_risk_levels_defaults_missing_metadata_to_exec() -> None:
    """Untagged tools fail safe to RiskLevel.EXEC."""
    untagged = StructuredTool.from_function(
        func=lambda text: text,
        name="untagged",
        description="Echo without risk metadata.",
    )
    assert get_tool_risk_levels([untagged])["untagged"] == RiskLevel.EXEC


def test_tool_node_handles_errors_and_truncates_long_output() -> None:
    """ToolNode formats runtime/unknown errors concisely and truncates long results."""

    def echo(text: str) -> str:
        return text

    def boom() -> str:
        raise RuntimeError("kaboom")

    tools = [
        StructuredTool.from_function(
            func=echo,
            name="echo",
            description="Echo text.",
            metadata={"risk_level": RiskLevel.READ},
        ),
        StructuredTool.from_function(
            func=boom,
            name="boom",
            description="Always fails.",
            metadata={"risk_level": RiskLevel.READ},
        ),
    ]
    node = _build_tool_node(tools, max_tool_output_chars=200)
    graph = (
        StateGraph(AgentState)
        .add_node("tools", node)
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
    )

    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "echo", "args": {"text": "x" * 2000}},
                    {"id": "c2", "name": "boom", "args": {}},
                    {"id": "c3", "name": "missing", "args": {}},
                ],
            )
        ],
        "denied_tool_call_ids": [],
    }
    result = graph.invoke(state)
    by_id = {
        msg.tool_call_id: msg.content
        for msg in result["messages"]
        if hasattr(msg, "tool_call_id")
    }

    assert "[... truncated " in by_id["c1"]
    assert len(by_id["c1"]) <= 200
    assert by_id["c2"].startswith("Error:")
    assert "kaboom" in by_id["c2"]
    assert "Error:" in by_id["c3"]


def test_search_tool_matches_and_skips_ignored(tmp_path: Path) -> None:
    """search finds matches recursively and skips ignored directories."""
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "hello.py").write_text("def greet():\n    return 'Needle'\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "ignored.txt").write_text("Needle\n", encoding="utf-8")

    tool = make_search_tool(tmp_path)
    result = tool.invoke({"pattern": "Needle"})
    no_match = tool.invoke({"pattern": "NoSuchSymbolXYZ"})

    assert "hello.py:2:" in result
    assert "ignored.txt" not in result
    assert "no matches" in no_match.lower()


def test_run_command_local_executes_in_workspace(tmp_path: Path) -> None:
    """run_command runs local commands inside the workspace directory."""
    tool = make_run_command_tool(tmp_path, timeout=15)
    result = tool.invoke({"command": "echo hello-local"})

    assert "hello-local" in result
    assert "0" in result


def test_search_upgrades_glob_cap_context_and_size_guard(tmp_path: Path) -> None:
    """search supports file_glob, max_results, merged context_lines, and skips >2 MiB files."""
    (tmp_path / "code.py").write_text(
        "\n".join(
            [
                "line 1",
                "target one",
                "target two",
                "line 4",
                "line 5",
                "line 6",
                "target three",
                "line 8",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("target ignored by glob\n", encoding="utf-8")
    (tmp_path / "huge.py").write_bytes(b"target " + (b"x" * MAX_TEXT_FILE_BYTES))

    tool = make_search_tool(tmp_path)

    filtered = tool.invoke({"pattern": "target", "file_glob": "*.py"})
    assert "code.py:2: target one" in filtered
    assert "notes.txt" not in filtered
    assert "huge.py" not in filtered

    capped = tool.invoke({"pattern": "target", "file_glob": "*.py", "max_results": 2})
    assert "code.py:2: target one" in capped
    assert "code.py:3: target two" in capped
    assert "target three" not in capped
    assert "showing first 2 matches" in capped

    ctx = tool.invoke({"pattern": "target", "file_glob": "*.py", "context_lines": 1})
    assert "code.py-1- line 1" in ctx
    assert "code.py:2: target one" in ctx
    assert "code.py:3: target two" in ctx
    assert "code.py-4- line 4" in ctx
    assert "\n--\n" in ctx
    assert "code.py-6- line 6" in ctx
    assert "code.py:7: target three" in ctx
    assert "code.py-8- line 8" in ctx


def test_build_system_prompt_includes_os_shell_and_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """System prompt reports OS/shell accurately and guides model to built-in tools."""
    monkeypatch.setattr("agent.prompts.platform.system", lambda: "Windows")
    win_prompt = build_system_prompt(tmp_path)
    assert "OS: Windows" in win_prompt
    assert "Shell: cmd.exe" in win_prompt
    assert "avoid POSIX-only" in win_prompt
    for tool_name in (
        "glob_files",
        "delete_file",
        "move_file",
        "git_status",
        "git_diff",
        "git_log",
    ):
        assert tool_name in win_prompt

    monkeypatch.setattr("agent.prompts.platform.system", lambda: "Linux")
    linux_prompt = build_system_prompt(tmp_path)
    assert "OS: Linux" in linux_prompt
    assert "Shell: /bin/sh" in linux_prompt
    assert "cmd.exe" not in linux_prompt
