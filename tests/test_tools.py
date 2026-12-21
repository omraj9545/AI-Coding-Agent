"""Tests for LangChain toolset construction, schemas, search, shell, and ToolNode middleware."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph

from agent.config import Settings
from agent.graph import AgentState, _build_tool_node
from agent.permissions import RiskLevel
from agent.tools import build_default_tools, get_tool_risk_levels
from agent.tools.search import make_search_tool
from agent.tools.shell import make_run_command_tool


def test_default_tools_export_openai_schemas_and_risk_metadata() -> None:
    """All 8 built-in LangChain tools expose valid OpenAI function schemas and risk tiers."""
    tools = build_default_tools(Settings())
    names = {tool.name for tool in tools}
    assert names == {
        "read_file",
        "write_file",
        "edit_file",
        "list_dir",
        "search",
        "run_command",
        "web_search",
        "web_fetch",
    }

    risks = get_tool_risk_levels(tools)
    assert risks["read_file"] == RiskLevel.READ
    assert risks["list_dir"] == RiskLevel.READ
    assert risks["search"] == RiskLevel.READ
    assert risks["web_search"] == RiskLevel.READ
    assert risks["web_fetch"] == RiskLevel.READ
    assert risks["write_file"] == RiskLevel.WRITE
    assert risks["edit_file"] == RiskLevel.WRITE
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
