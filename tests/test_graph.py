"""Offline tests for the LangGraph StateGraph, HITL interrupts, and memory."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field

from agent.graph import DENIED_MESSAGE, build_agent_graph, run_agent_turn
from agent.permissions import RiskLevel
from agent.tools import get_tool_risk_levels
from agent.tools.fs import make_read_file_tool, make_write_file_tool


class _ScriptedChatModel(BaseChatModel):
    """Fake BaseChatModel returning scripted AIMessages while recording calls."""

    responses: list[AIMessage]
    call_history: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.call_history.append(list(messages))
        msg = self.responses.pop(0)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self.call_history.append(list(messages))
        msg = self.responses.pop(0)
        if msg.content and not msg.tool_calls:
            mid = max(1, len(msg.content) // 2)
            for piece in (msg.content[:mid], msg.content[mid:]):
                if piece:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
            return
        chunk = AIMessageChunk(
            content=msg.content,
            tool_call_chunks=[
                {
                    "id": tc["id"],
                    "name": tc["name"],
                    "args": __import__("json").dumps(tc["args"]),
                    "index": idx,
                }
                for idx, tc in enumerate(msg.tool_calls or [])
            ],
        )
        yield ChatGenerationChunk(message=chunk)


def test_graph_immediate_completion_and_streaming() -> None:
    """Graph completes in one turn and streams text deltas live."""
    model = _ScriptedChatModel(responses=[AIMessage(content="All done.")])
    graph = build_agent_graph(model, [], "You are helpful.")
    deltas: list[str] = []

    result = run_agent_turn(
        graph,
        "Say hi",
        config={"configurable": {"thread_id": "t1"}},
        stream=True,
        on_text_delta=deltas.append,
    )

    assert result.stopped_reason == "completed"
    assert result.turns == 1
    assert result.final_text == "All done."
    assert "".join(deltas) == "All done."


def test_graph_executes_read_tool_without_interrupt(tmp_path: Path) -> None:
    """READ tools run automatically inside ToolNode without triggering HITL interrupt."""
    (tmp_path / "hello.txt").write_text("secret phrase\n", encoding="utf-8")
    tools = [make_read_file_tool(tmp_path)]
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "read_file", "args": {"path": "hello.txt"}}],
            ),
            AIMessage(content="The file says secret phrase."),
        ]
    )
    graph = build_agent_graph(model, tools, "sys")
    approval_calls: list[list[dict[str, Any]]] = []

    result = run_agent_turn(
        graph,
        "Read hello.txt",
        config={"configurable": {"thread_id": "t2"}},
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
        approval_handler=lambda items: (approval_calls.append(items), {})[1],
    )

    assert approval_calls == []
    assert result.stopped_reason == "completed"
    assert result.turns == 2
    assert result.final_text == "The file says secret phrase."
    tool_msgs = [m for m in model.call_history[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "secret phrase" in tool_msgs[0].content


def test_graph_hitl_denies_write_and_handles_mixed_parallel_batch(tmp_path: Path) -> None:
    """Approval gate interrupts once per batch, executing approved/READ and denying rejected."""
    (tmp_path / "note.txt").write_text("readable\n", encoding="utf-8")
    tools = [make_read_file_tool(tmp_path), make_write_file_tool(tmp_path)]
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "r1", "name": "read_file", "args": {"path": "note.txt"}},
                    {
                        "id": "w_ok",
                        "name": "write_file",
                        "args": {"path": "allowed.txt", "content": "yes"},
                    },
                    {
                        "id": "w_no",
                        "name": "write_file",
                        "args": {"path": "denied.txt", "content": "no"},
                    },
                ],
            ),
            AIMessage(content="Mixed batch complete."),
        ]
    )
    graph = build_agent_graph(model, tools, "sys")
    seen_pending: list[list[str]] = []

    def handler(approvals: list[dict[str, Any]]) -> dict[str, str]:
        seen_pending.append([item["id"] for item in approvals])
        return {"w_ok": "y", "w_no": "n"}

    result = run_agent_turn(
        graph,
        "Mixed batch",
        config={"configurable": {"thread_id": "t3"}},
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
        approval_handler=handler,
    )

    assert seen_pending == [["w_ok", "w_no"]]
    assert (tmp_path / "allowed.txt").read_text(encoding="utf-8") == "yes"
    assert not (tmp_path / "denied.txt").exists()
    assert result.final_text == "Mixed batch complete."

    tool_msgs = {
        m.tool_call_id: m.content for m in model.call_history[1] if isinstance(m, ToolMessage)
    }
    assert "readable" in tool_msgs["r1"]
    assert "Wrote 3 chars" in tool_msgs["w_ok"]
    assert tool_msgs["w_no"] == DENIED_MESSAGE


def test_graph_all_denied_skips_tool_execution(tmp_path: Path) -> None:
    """When all calls in a turn are denied, approval emits denial messages and returns to agent."""
    tools = [make_write_file_tool(tmp_path)]
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "w1",
                        "name": "write_file",
                        "args": {"path": "nope.txt", "content": "x"},
                    }
                ],
            ),
            AIMessage(content="Understood."),
        ]
    )
    graph = build_agent_graph(model, tools, "sys")
    events: list[tuple[str, dict[str, Any]]] = []

    result = run_agent_turn(
        graph,
        "Write nope.txt",
        config={"configurable": {"thread_id": "t4"}},
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
        approval_handler=lambda _: {"w1": "n"},
        on_event=lambda name, payload: events.append((name, payload)),
    )

    assert not (tmp_path / "nope.txt").exists()
    assert result.final_text == "Understood."
    denied_events = [p for n, p in events if n == "tool_result" and p.get("denied")]
    assert len(denied_events) == 1
    assert denied_events[0]["tool_call_id"] == "w1"


def test_graph_always_allow_exec_never_bypasses_dangerous_command(tmp_path: Path) -> None:
    """Session 'a' auto-allows safe EXEC calls but still interrupts and denies 'a' on high-risk."""
    executed: list[str] = []

    def fake_run(command: str) -> str:
        executed.append(command)
        return f"ran: {command}"

    safe_exec = StructuredTool.from_function(
        func=fake_run,
        name="run_command",
        description="Run shell command.",
        metadata={"risk_level": RiskLevel.EXEC},
    )
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "e1", "name": "run_command", "args": {"command": "pytest"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "e2", "name": "run_command", "args": {"command": "ls -la"}}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"id": "e3", "name": "run_command", "args": {"command": "rm -rf /"}}],
            ),
            AIMessage(content="Finished safely."),
        ]
    )
    graph = build_agent_graph(model, [safe_exec], "sys")
    prompted_ids: list[str] = []
    replies = iter([{"e1": "a"}, {"e3": "a"}])

    def handler(approvals: list[dict[str, Any]]) -> dict[str, str]:
        prompted_ids.extend(item["id"] for item in approvals)
        return next(replies)

    result = run_agent_turn(
        graph,
        "Run commands",
        config={"configurable": {"thread_id": "t5"}},
        risk_levels={"run_command": RiskLevel.EXEC},
        stream=False,
        approval_handler=handler,
    )

    assert prompted_ids == ["e1", "e3"]
    assert executed == ["pytest", "ls -la"]
    assert result.final_text == "Finished safely."


def test_graph_unknown_tool_and_sandbox_error_return_tool_messages(tmp_path: Path) -> None:
    """Unknown tool names and SandboxError paths become clean error ToolMessages."""
    tools = [make_read_file_tool(tmp_path)]
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "u1", "name": "nonexistent", "args": {}},
                    {"id": "s1", "name": "read_file", "args": {"path": "../secret.txt"}},
                ],
            ),
            AIMessage(content="Handled errors."),
        ]
    )
    graph = build_agent_graph(model, tools, "sys")

    result = run_agent_turn(
        graph,
        "Trigger errors",
        config={"configurable": {"thread_id": "t6"}},
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
    )

    assert result.final_text == "Handled errors."
    tool_msgs = {
        m.tool_call_id: m.content for m in model.call_history[1] if isinstance(m, ToolMessage)
    }
    assert "error" in tool_msgs["u1"].lower()
    assert "escapes workspace sandbox" in tool_msgs["s1"].lower()


def test_graph_respects_max_turns_without_dangling_tool_calls() -> None:
    """Graph stops cleanly at max_turns after executing the final turn's tool calls."""
    model = _ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "missing", "args": {}}])
            for i in range(4)
        ]
    )
    graph = build_agent_graph(model, [], "sys", max_turns=3)
    cfg = {"configurable": {"thread_id": "t7"}}

    result = run_agent_turn(graph, "Loop forever", config=cfg, max_turns=3, stream=False)

    assert result.stopped_reason == "max_turns"
    assert result.turns == 3
    snapshot = graph.get_state(cfg)
    assert isinstance(snapshot.values["messages"][-1], ToolMessage)


def test_graph_checkpointer_preserves_multi_turn_history() -> None:
    """Two calls sharing thread_id retain earlier user/assistant messages in state."""
    model = _ScriptedChatModel(
        responses=[AIMessage(content="Nice to meet you."), AIMessage(content="You are Ada.")]
    )
    graph = build_agent_graph(model, [], "sys")
    cfg = {"configurable": {"thread_id": "chat-1"}}

    first = run_agent_turn(graph, "My name is Ada", config=cfg, stream=False)
    second = run_agent_turn(graph, "What is my name?", config=cfg, stream=False)

    assert first.final_text == "Nice to meet you."
    assert second.final_text == "You are Ada."
    second_call_texts = [str(m.content) for m in model.call_history[1]]
    assert "My name is Ada" in second_call_texts
    assert "Nice to meet you." in second_call_texts
    assert "What is my name?" in second_call_texts
