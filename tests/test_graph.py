"""Offline tests for the LangGraph StateGraph, HITL interrupts, and memory."""

from __future__ import annotations

import io
import threading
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
from rich.console import Console

from agent.cli import _prompt_pause_action
from agent.graph import (
    DENIED_MESSAGE,
    STOPPED_MESSAGE,
    PauseAction,
    build_agent_graph,
    run_agent_turn,
)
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


def test_pause_mid_stream_and_resume_preserves_all_deltas() -> None:
    """KeyboardInterrupt mid-stream pauses output and resuming delivers every buffered token."""
    allow_rest = threading.Event()

    class _ChunkedModel(_ScriptedChatModel):
        def _stream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> Iterator[ChatGenerationChunk]:
            self.call_history.append(list(messages))
            yield ChatGenerationChunk(message=AIMessageChunk(content="Alpha "))
            allow_rest.wait(timeout=2.0)
            for piece in ("Beta ", "Gamma."):
                yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    model = _ChunkedModel(responses=[])
    graph = build_agent_graph(model, [], "sys")
    deltas: list[str] = []
    pause_calls = 0

    def on_delta(piece: str) -> None:
        deltas.append(piece)
        if len(deltas) == 1:
            raise KeyboardInterrupt

    def pause_handler() -> PauseAction:
        nonlocal pause_calls
        pause_calls += 1
        allow_rest.set()
        return "resume"

    result = run_agent_turn(
        graph,
        "Stream words",
        config={"configurable": {"thread_id": "pause-resume-1"}},
        stream=True,
        on_text_delta=on_delta,
        pause_handler=pause_handler,
    )

    assert pause_calls == 1
    assert result.stopped_reason == "completed"
    assert "".join(deltas) == "Alpha Beta Gamma."
    assert result.final_text == "Alpha Beta Gamma."


def test_pause_mid_stream_and_stop_keeps_history_valid() -> None:
    """Stopping mid-stream omits unseen tail text and leaves the thread usable for next turn."""
    allow_rest = threading.Event()

    class _ChunkedOrReplyModel(_ScriptedChatModel):
        def _stream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> Iterator[ChatGenerationChunk]:
            self.call_history.append(list(messages))
            if len(self.call_history) == 1:
                yield ChatGenerationChunk(message=AIMessageChunk(content="First "))
                allow_rest.wait(timeout=2.0)
                for piece in ("Second ", "Third."):
                    yield ChatGenerationChunk(message=AIMessageChunk(content=piece))
                return
            yield ChatGenerationChunk(message=AIMessageChunk(content="Next reply."))

    model = _ChunkedOrReplyModel(responses=[])
    graph = build_agent_graph(model, [], "sys")
    cfg = {"configurable": {"thread_id": "pause-stop-1"}}
    deltas: list[str] = []
    events: list[tuple[str, dict[str, Any]]] = []

    def on_delta(piece: str) -> None:
        deltas.append(piece)
        raise KeyboardInterrupt

    def pause_handler() -> PauseAction:
        allow_rest.set()
        return "stop"

    stopped = run_agent_turn(
        graph,
        "Tell a story",
        config=cfg,
        stream=True,
        on_text_delta=on_delta,
        pause_handler=pause_handler,
        on_event=lambda name, payload: events.append((name, payload)),
    )

    assert stopped.stopped_reason == "stopped"
    assert deltas == ["First "]
    assert stopped.final_text == "First "
    assert events[-1] == ("completed", {"turn": 0, "stopped_reason": "stopped"})

    snapshot = graph.get_state(cfg)
    assert isinstance(snapshot.values["messages"][-1], AIMessage)
    assert "First " in snapshot.values["messages"][-1].content
    assert "Third." not in snapshot.values["messages"][-1].content
    assert STOPPED_MESSAGE in snapshot.values["messages"][-1].content

    follow_up = run_agent_turn(
        graph,
        "New question",
        config=cfg,
        stream=True,
        on_text_delta=deltas.append,
        pause_handler=lambda: "resume",
    )
    assert follow_up.stopped_reason == "completed"
    assert follow_up.final_text == "Next reply."


def test_pause_blocks_next_tool_execution_until_resumed_or_stopped() -> None:
    """Stopping while paused after tool 1 prevents subsequent LLM turns from running."""
    tool_started = threading.Event()
    allow_tool_finish = threading.Event()
    tool_calls: list[str] = []

    def slow_read(label: str) -> str:
        tool_calls.append(label)
        tool_started.set()
        allow_tool_finish.wait(timeout=2.0)
        return f"read:{label}"

    slow_tool = StructuredTool.from_function(
        func=slow_read,
        name="slow_read",
        description="Read slowly.",
        metadata={"risk_level": RiskLevel.READ},
    )
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "r1", "name": "slow_read", "args": {"label": "one"}}],
            ),
            AIMessage(content="Should not run when stopped."),
        ]
    )
    graph = build_agent_graph(model, [slow_tool], "sys")
    cfg = {"configurable": {"thread_id": "pause-tool-stop"}}
    paused_once = False

    def on_event(name: str, payload: dict[str, Any]) -> None:
        nonlocal paused_once
        if name == "tool_call" and not paused_once:
            paused_once = True
            assert tool_started.wait(timeout=2.0)
            raise KeyboardInterrupt

    def pause_handler() -> PauseAction:
        allow_tool_finish.set()
        return "stop"

    result = run_agent_turn(
        graph,
        "Run slow tool",
        config=cfg,
        risk_levels={"slow_read": RiskLevel.READ},
        stream=False,
        on_event=on_event,
        pause_handler=pause_handler,
    )

    assert result.stopped_reason == "stopped"
    assert tool_calls == ["one"]
    # Second LLM response must never have been invoked after stopping.
    assert len(model.call_history) == 1
    assert len(model.responses) == 1


def test_stop_during_approval_interrupt_clears_dangling_tool_call(tmp_path: Path) -> None:
    """Stopping during an approval interrupt fills unanswered tool_calls and unlocks the thread."""
    tools = [make_write_file_tool(tmp_path)]
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "w1",
                        "name": "write_file",
                        "args": {"path": "blocked.txt", "content": "nope"},
                    }
                ],
            ),
            AIMessage(content="Recovered cleanly."),
        ]
    )
    graph = build_agent_graph(model, tools, "sys")
    cfg = {"configurable": {"thread_id": "pause-approval-stop"}}

    def interrupt_approval(_: list[dict[str, Any]]) -> dict[str, str]:
        raise KeyboardInterrupt

    stopped = run_agent_turn(
        graph,
        "Write blocked.txt",
        config=cfg,
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
        approval_handler=interrupt_approval,
        pause_handler=lambda: "stop",
    )

    assert stopped.stopped_reason == "stopped"
    assert not (tmp_path / "blocked.txt").exists()

    snapshot = graph.get_state(cfg)
    assert snapshot.interrupts == ()
    messages = snapshot.values["messages"]
    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "w1"
    assert tool_msgs[0].content == STOPPED_MESSAGE
    assert isinstance(messages[-1], AIMessage)

    follow_up = run_agent_turn(
        graph,
        "Say recovered",
        config=cfg,
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
        pause_handler=lambda: "resume",
    )
    assert follow_up.stopped_reason == "completed"
    assert follow_up.final_text == "Recovered cleanly."


def test_resume_during_approval_interrupt_reprompts_and_executes(tmp_path: Path) -> None:
    """Resuming after Ctrl+C in a custom approval handler re-prompts and completes the tool."""
    tools = [make_write_file_tool(tmp_path)]
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "w2",
                        "name": "write_file",
                        "args": {"path": "ok.txt", "content": "saved"},
                    }
                ],
            ),
            AIMessage(content="Saved."),
        ]
    )
    graph = build_agent_graph(model, tools, "sys")
    attempts = 0

    def approval_handler(_: list[dict[str, Any]]) -> dict[str, str]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise KeyboardInterrupt
        return {"w2": "y"}

    result = run_agent_turn(
        graph,
        "Write ok.txt",
        config={"configurable": {"thread_id": "pause-approval-resume"}},
        risk_levels=get_tool_risk_levels(tools),
        stream=False,
        approval_handler=approval_handler,
        pause_handler=lambda: "resume",
    )

    assert attempts == 2
    assert result.stopped_reason == "completed"
    assert result.final_text == "Saved."
    assert (tmp_path / "ok.txt").read_text(encoding="utf-8") == "saved"


def test_prompt_pause_action_variants() -> None:
    """CLI pause prompt retries invalid input, accepts r/s, and fails safe on EOF/non-TTY."""
    console = Console(file=io.StringIO(), force_terminal=False)
    stream_state = {"active": True}
    replies = iter(["x", "r"])

    assert (
        _prompt_pause_action(
            console,
            stream_state,
            input_fn=lambda _: next(replies),
        )
        == "resume"
    )
    assert stream_state["active"] is False

    assert _prompt_pause_action(console, stream_state, input_fn=lambda _: "stop") == "stop"

    def raise_eof(_: str) -> str:
        raise EOFError

    def raise_interrupt(_: str) -> str:
        raise KeyboardInterrupt

    assert _prompt_pause_action(console, stream_state, input_fn=raise_eof) == "stop"
    assert _prompt_pause_action(console, stream_state, input_fn=raise_interrupt) == "stop"
    assert _prompt_pause_action(console, stream_state, is_tty=lambda: False) == "stop"
