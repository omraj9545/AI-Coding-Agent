"""Offline tests for LangSmith observability hooks across graph, memory, and CLI."""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
import typer
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import Command
from pydantic import Field
from rich.console import Console

import agent.cli as cli
from agent.config import Settings
from agent.graph import (
    _ACTIVE_PAUSE_CONTROLLER,
    TurnResult,
    build_agent_graph,
    run_agent_turn,
)
from agent.memory import SessionMemory
from agent.permissions import RiskLevel

_TRACE_CONTEXT_VAR: ContextVar[str] = ContextVar("obs_trace_context_var", default="missing")


@pytest.fixture(autouse=True)
def _disable_live_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee tests never emit real LangSmith uploads regardless of shell env."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


class _ContextProbeModel(BaseChatModel):
    """Fake BaseChatModel recording ContextVar state seen inside graph nodes."""

    responses: list[AIMessage]
    observed: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "context-probe-fake"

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
        self.observed.append(
            {
                "thread_name": threading.current_thread().name,
                "trace_id": _TRACE_CONTEXT_VAR.get(),
                "controller": _ACTIVE_PAUSE_CONTROLLER.get(),
            }
        )
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


class _FakeInterrupt:
    def __init__(self, value: dict[str, Any]) -> None:
        self.value = value


class _RecordingGraph:
    """Minimal graph stub recording config passed to every stream() call."""

    def __init__(self, batches: list[list[tuple[str, Any]]]) -> None:
        self._batches = list(batches)
        self.calls: list[tuple[Any, dict[str, Any], Any]] = []

    def stream(
        self,
        input_value: Any,
        *,
        config: RunnableConfig,
        stream_mode: Any = None,
    ) -> Iterator[tuple[str, Any]]:
        self.calls.append((input_value, dict(config), stream_mode))
        yield from self._batches.pop(0)


class _NoKwargsInvokeModel:
    """Fake model whose invoke(messages) rejects unexpected kwargs."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list[BaseMessage]] = []

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        return AIMessage(content=self.reply)


class _RecordingInvokeModel:
    """Fake model capturing kwargs passed to invoke(messages, **kwargs)."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[list[BaseMessage], dict[str, Any]]] = []

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> AIMessage:
        self.calls.append((list(messages), dict(kwargs)))
        return AIMessage(content=self.reply)


class _QuietConsole(Console):
    """Non-interactive Console stub returning scripted inputs or raising errors."""

    def __init__(self, inputs: list[str | BaseException] | None = None) -> None:
        super().__init__(file=io.StringIO(), force_terminal=False)
        self._inputs = list(inputs or [])

    def input(self, prompt: Any = "", **kwargs: Any) -> str:
        item = self._inputs.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _local_settings(tmp_path: Path, *, stream: bool = False) -> Settings:
    return Settings(
        workspace_dir=tmp_path,
        llm_base_url="http://localhost:8000/v1",
        llm_model="test/obs-model",
        llm_api_key="",
        stream=stream,
    )


def test_run_agent_turn_propagates_contextvars_without_leaking_controller() -> None:
    """Worker thread inherits caller ContextVars while keeping pause controller isolated."""
    tool_observed: list[dict[str, Any]] = []
    caller_during_approval: list[dict[str, Any]] = []

    def probe_write(note: str) -> str:
        tool_observed.append(
            {
                "note": note,
                "trace_id": _TRACE_CONTEXT_VAR.get(),
                "controller": _ACTIVE_PAUSE_CONTROLLER.get(),
            }
        )
        return f"wrote:{note}"

    probe_tool = StructuredTool.from_function(
        func=probe_write,
        name="probe_write",
        description="Write a probe note.",
        metadata={"risk_level": RiskLevel.WRITE},
    )
    model = _ContextProbeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"id": "pw1", "name": "probe_write", "args": {"note": "ok"}}],
            ),
            AIMessage(content="Probe complete."),
        ]
    )
    graph = build_agent_graph(model, [probe_tool], "sys")

    def approval_handler(items: list[dict[str, Any]]) -> dict[str, str]:
        caller_during_approval.append(
            {
                "thread_name": threading.current_thread().name,
                "trace_id": _TRACE_CONTEXT_VAR.get(),
                "controller": _ACTIVE_PAUSE_CONTROLLER.get(),
            }
        )
        return {str(item["id"]): "y" for item in items}

    caller_thread_name = threading.current_thread().name
    assert _ACTIVE_PAUSE_CONTROLLER.get() is None
    token = _TRACE_CONTEXT_VAR.set("trace-abc")
    try:
        result = run_agent_turn(
            graph,
            "Run probe",
            config={"configurable": {"thread_id": "ctx-thread-1"}},
            risk_levels={"probe_write": RiskLevel.WRITE},
            stream=False,
            approval_handler=approval_handler,
            pause_handler=lambda: "resume",
        )
    finally:
        _TRACE_CONTEXT_VAR.reset(token)

    assert result.stopped_reason == "completed"
    assert result.final_text == "Probe complete."
    assert len(model.observed) == 2
    for entry in model.observed:
        assert entry["thread_name"] != caller_thread_name
        assert entry["trace_id"] == "trace-abc"
        assert entry["controller"] is not None

    assert len(tool_observed) == 1
    assert tool_observed[0]["trace_id"] == "trace-abc"
    assert tool_observed[0]["controller"] is not None

    assert len(caller_during_approval) == 1
    assert caller_during_approval[0]["thread_name"] == caller_thread_name
    assert caller_during_approval[0]["trace_id"] == "trace-abc"
    assert caller_during_approval[0]["controller"] is None
    assert _ACTIVE_PAUSE_CONTROLLER.get() is None


@pytest.mark.parametrize("use_pause_handler", [False, True])
def test_run_agent_turn_preserves_run_config_across_hitl_resume(
    use_pause_handler: bool,
) -> None:
    """run_name, tags, and metadata are preserved on initial stream() and Command(resume=...)."""
    pending_item = {
        "id": "w1",
        "name": "write_file",
        "risk_level": "write",
        "args": {"path": "a.txt", "content": "hi"},
        "danger_reason": None,
    }
    graph = _RecordingGraph(
        batches=[
            [
                (
                    "updates",
                    {
                        "agent": {
                            "messages": [
                                AIMessage(
                                    content="",
                                    tool_calls=[
                                        {
                                            "id": "w1",
                                            "name": "write_file",
                                            "args": {"path": "a.txt", "content": "hi"},
                                        }
                                    ],
                                )
                            ],
                            "turn_count": 1,
                        }
                    },
                ),
                ("updates", {"__interrupt__": [_FakeInterrupt({"approvals": [pending_item]})]}),
            ],
            [
                (
                    "updates",
                    {
                        "tools": {
                            "messages": [
                                ToolMessage(
                                    content="Wrote 2 chars",
                                    tool_call_id="w1",
                                    name="write_file",
                                )
                            ]
                        }
                    },
                ),
                (
                    "updates",
                    {"agent": {"messages": [AIMessage(content="Done.")], "turn_count": 2}},
                ),
            ],
        ]
    )
    config: RunnableConfig = {
        "configurable": {"thread_id": "obs-thread-1"},
        "run_name": "coding_agent_turn",
        "tags": ["cli", "test/obs-model"],
        "metadata": {
            "thread_id": "obs-thread-1",
            "model": "test/obs-model",
            "workspace": "/tmp/ws",
            "stream": False,
        },
    }

    result = run_agent_turn(
        graph,
        "Write a.txt",
        config=config,
        risk_levels={"write_file": RiskLevel.WRITE},
        max_turns=5,
        stream=False,
        approval_handler=lambda _: {"w1": "y"},
        pause_handler=(lambda: "resume") if use_pause_handler else None,
    )

    assert result.stopped_reason == "completed"
    assert result.final_text == "Done."
    assert len(graph.calls) == 2

    first_input, first_cfg, first_mode = graph.calls[0]
    second_input, second_cfg, second_mode = graph.calls[1]
    assert isinstance(first_input["messages"][0], HumanMessage)
    assert isinstance(second_input, Command)
    assert second_input.resume == {"decisions": {"w1": "y"}}
    assert first_mode == ["messages", "updates"]
    assert second_mode == ["messages", "updates"]

    for recorded_cfg in (first_cfg, second_cfg):
        assert recorded_cfg["configurable"] == {"thread_id": "obs-thread-1"}
        assert recorded_cfg["run_name"] == "coding_agent_turn"
        assert recorded_cfg["tags"] == ["cli", "test/obs-model"]
        assert recorded_cfg["metadata"] == config["metadata"]
        assert recorded_cfg["recursion_limit"] == 17
    assert "recursion_limit" not in config


def test_memory_update_after_turn_omits_config_kwarg_when_none(tmp_path: Path) -> None:
    """Omitting config or passing None calls model.invoke(messages) with no config kwarg."""
    memory = SessionMemory(tmp_path / "history.md", tmp_path / "goal.md")
    model = _NoKwargsInvokeModel(reply='{"goal": "Ship v1", "history": "Did step 1."}')

    omitted = memory.update_after_turn(
        model,  # type: ignore[arg-type]
        user_task="Step 1",
        assistant_reply="Done.",
        tool_events=[],
        stopped_reason="completed",
    )
    explicit_none = memory.update_after_turn(
        model,  # type: ignore[arg-type]
        user_task="Step 2",
        assistant_reply="Done again.",
        tool_events=[],
        stopped_reason="completed",
        config=None,
    )

    assert omitted == ("Did step 1.", "Ship v1")
    assert explicit_none == ("Did step 1.", "Ship v1")
    assert len(model.calls) == 2


def test_memory_update_after_turn_forwards_config_when_provided(tmp_path: Path) -> None:
    """When config is provided, update_after_turn forwards config=config to model.invoke."""
    memory = SessionMemory(tmp_path / "history.md", tmp_path / "goal.md")
    model = _RecordingInvokeModel(reply='{"goal": "Trace memory", "history": "Updated."}')
    memory_config: RunnableConfig = {
        "run_name": "memory_update",
        "tags": ["cli", "memory", "test/obs-model"],
        "metadata": {
            "thread_id": "thread-mem",
            "model": "test/obs-model",
            "workspace": str(tmp_path),
        },
    }

    updated = memory.update_after_turn(
        model,  # type: ignore[arg-type]
        user_task="Update memory",
        assistant_reply="Ok.",
        tool_events=["read_file({})"],
        stopped_reason="completed",
        config=memory_config,
    )

    assert updated == ("Updated.", "Trace memory")
    assert len(model.calls) == 1
    assert model.calls[0][1] == {"config": memory_config}


@pytest.mark.parametrize("stream", [False, True])
def test_cli_run_task_passes_observability_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    """_run_task forwards expected LangSmith run_name, tags, and metadata configs."""
    settings = _local_settings(tmp_path, stream=stream)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    captured_turn_configs: list[RunnableConfig] = []
    captured_memory_configs: list[RunnableConfig] = []

    def fake_run_agent_turn(*args: Any, **kwargs: Any) -> TurnResult:
        captured_turn_configs.append(kwargs["config"])
        return TurnResult(final_text="All set.", turns=1, stopped_reason="completed")

    def fake_update_after_turn(*args: Any, **kwargs: Any) -> tuple[str, str]:
        captured_memory_configs.append(kwargs["config"])
        return ("hist", "goal")

    monkeypatch.setattr(cli, "run_agent_turn", fake_run_agent_turn)
    monkeypatch.setattr(memory, "update_after_turn", fake_update_after_turn)

    reason = cli._run_task(
        object(),
        {},
        "thread-xyz",
        "Summarize changes",
        settings,
        _QuietConsole(),
        verbose=False,
        stream_state={"active": False},
        model=object(),
        memory=memory,
    )

    assert reason == "completed"
    assert captured_turn_configs == [
        {
            "configurable": {"thread_id": "thread-xyz"},
            "run_name": "coding_agent_turn",
            "tags": ["cli", settings.llm_model],
            "metadata": {
                "thread_id": "thread-xyz",
                "model": settings.llm_model,
                "workspace": str(settings.workspace_dir),
                "stream": stream,
            },
        }
    ]
    assert captured_memory_configs == [
        {
            "run_name": "memory_update",
            "tags": ["cli", "memory", settings.llm_model],
            "metadata": {
                "thread_id": "thread-xyz",
                "model": settings.llm_model,
                "workspace": str(settings.workspace_dir),
            },
        }
    ]


@pytest.mark.parametrize(
    ("outcome", "expected_exit_code"),
    [
        ("completed", None),
        (
            openai.APIConnectionError(
                request=httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
            ),
            1,
        ),
        (KeyboardInterrupt(), 130),
    ],
)
def test_cli_main_flushes_tracers_on_single_task_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str | BaseException,
    expected_exit_code: int | None,
) -> None:
    """main() calls wait_for_all_tracers on single-task completion, API error, and Ctrl+C."""
    flush_calls = 0

    def fake_wait_for_all_tracers() -> None:
        nonlocal flush_calls
        flush_calls += 1

    def fake_run_task(*args: Any, **kwargs: Any) -> str:
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    settings = _local_settings(tmp_path)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    monkeypatch.setattr(cli, "Console", lambda: _QuietConsole())
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "_build_session", lambda _: (object(), {}, object(), memory))
    monkeypatch.setattr(cli, "_run_task", fake_run_task)
    monkeypatch.setattr(cli, "wait_for_all_tracers", fake_wait_for_all_tracers)

    if expected_exit_code is None:
        cli.main(task="Do task", verbose=False)
    else:
        with pytest.raises(typer.Exit) as exc_info:
            cli.main(task="Do task", verbose=False)
        assert exc_info.value.exit_code == expected_exit_code

    assert flush_calls == 1


@pytest.mark.parametrize("exit_input", ["exit", "quit", EOFError(), KeyboardInterrupt()])
def test_cli_main_flushes_tracers_on_interactive_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_input: str | BaseException,
) -> None:
    """main() calls wait_for_all_tracers when leaving the interactive chat loop."""
    flush_calls = 0

    def fake_wait_for_all_tracers() -> None:
        nonlocal flush_calls
        flush_calls += 1

    settings = _local_settings(tmp_path)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    monkeypatch.setattr(cli, "Console", lambda: _QuietConsole(inputs=[exit_input]))
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "_build_session", lambda _: (object(), {}, object(), memory))
    monkeypatch.setattr(cli, "wait_for_all_tracers", fake_wait_for_all_tracers)

    cli.main(task=None, verbose=False)

    assert flush_calls == 1


def test_cli_main_ignores_tracer_flush_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure in wait_for_all_tracers does not break CLI exit."""
    flush_calls = 0

    def failing_wait_for_all_tracers() -> None:
        nonlocal flush_calls
        flush_calls += 1
        raise RuntimeError("flush failed")

    settings = _local_settings(tmp_path)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    monkeypatch.setattr(cli, "Console", lambda: _QuietConsole())
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "_build_session", lambda _: (object(), {}, object(), memory))
    monkeypatch.setattr(cli, "_run_task", lambda *args, **kwargs: "completed")
    monkeypatch.setattr(cli, "wait_for_all_tracers", failing_wait_for_all_tracers)

    cli.main(task="Finish cleanly", verbose=False)

    assert flush_calls == 1
