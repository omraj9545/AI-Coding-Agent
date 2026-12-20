"""Tests for AgentLoop and LLMClient streaming/non-streaming behavior."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agent.llm import LLMClient, LLMResponse, ToolCall
from agent.loop import AgentLoop
from agent.permissions import PermissionManager
from agent.tools.base import ToolRegistry
from agent.tools.fs import ReadFileTool, WriteFileTool


class _FakeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        # Snapshot messages at call time so later mutations do not alter history.
        self.calls.append([dict(msg) for msg in messages])
        return self._responses.pop(0)


def test_loop_immediate_completion_without_tool_calls() -> None:
    """AgentLoop stops in one turn when the LLM returns no tool calls."""
    llm = _FakeLLM(
        [LLMResponse(content="All done.", tool_calls=[], finish_reason="stop")]
    )
    registry = ToolRegistry()
    permissions = PermissionManager(input_fn=lambda _: "n", output_fn=lambda _: None)

    loop = AgentLoop(llm, registry, permissions, system_prompt="You are helpful.")
    result = loop.run("Say hi")

    assert result.stopped_reason == "completed"
    assert result.turns == 1
    assert result.final_text == "All done."


def test_loop_executes_tool_call_and_feeds_output_back(tmp_path: Path) -> None:
    """AgentLoop executes registered tools and sends their results to the next turn."""
    (tmp_path / "hello.txt").write_text("secret phrase\n", encoding="utf-8")
    registry = ToolRegistry()
    registry.register(ReadFileTool(tmp_path))
    permissions = PermissionManager(input_fn=lambda _: "y", output_fn=lambda _: None)

    llm = _FakeLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="read_file",
                        arguments='{"path": "hello.txt"}',
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="The file says secret phrase.",
                tool_calls=[],
                finish_reason="stop",
            ),
        ]
    )

    loop = AgentLoop(llm, registry, permissions, system_prompt="sys")
    result = loop.run("Read hello.txt")

    assert result.stopped_reason == "completed"
    assert result.turns == 2
    assert result.final_text == "The file says secret phrase."

    tool_messages = [m for m in llm.calls[1] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_1"
    assert "secret phrase" in tool_messages[0]["content"]


def test_loop_feeds_permission_denial_as_tool_result(tmp_path: Path) -> None:
    """Denied tool calls send 'Permission denied by user.' back as a tool message."""
    registry = ToolRegistry()
    registry.register(WriteFileTool(tmp_path))
    permissions = PermissionManager(input_fn=lambda _: "n", output_fn=lambda _: None)

    llm = _FakeLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        name="write_file",
                        arguments='{"path": "x.txt", "content": "nope"}',
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Understood.", tool_calls=[], finish_reason="stop"),
        ]
    )

    loop = AgentLoop(llm, registry, permissions, system_prompt="sys")
    result = loop.run("Write x.txt")

    assert result.stopped_reason == "completed"
    assert not (tmp_path / "x.txt").exists()

    tool_messages = [m for m in llm.calls[1] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == "Permission denied by user."


def test_loop_feeds_unknown_tool_error_back() -> None:
    """Unknown tool calls return an error tool message instead of crashing."""
    registry = ToolRegistry()
    permissions = PermissionManager(input_fn=lambda _: "y", output_fn=lambda _: None)

    llm = _FakeLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="call_u", name="nonexistent_tool", arguments="{}")
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Sorry.", tool_calls=[], finish_reason="stop"),
        ]
    )

    loop = AgentLoop(llm, registry, permissions, system_prompt="sys")
    result = loop.run("Call unknown tool")

    assert result.stopped_reason == "completed"
    tool_messages = [m for m in llm.calls[1] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "error" in tool_messages[0]["content"].lower()


def test_loop_respects_max_turns() -> None:
    """AgentLoop stops with stopped_reason='max_turns' when hitting the cap."""
    registry = ToolRegistry()
    permissions = PermissionManager(input_fn=lambda _: "y", output_fn=lambda _: None)
    repeating = [
        LLMResponse(
            content="",
            tool_calls=[ToolCall(id=f"c{i}", name="missing", arguments="{}")],
            finish_reason="tool_calls",
        )
        for i in range(3)
    ]
    llm = _FakeLLM(repeating)

    loop = AgentLoop(llm, registry, permissions, system_prompt="sys", max_turns=3)
    result = loop.run("Loop forever")

    assert result.stopped_reason == "max_turns"
    assert result.turns == 3


def test_llm_client_non_streaming_response() -> None:
    """LLMClient returns content cleanly in non-streaming mode without extra_body."""
    captured_kwargs: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_kwargs.append(kwargs)
            msg = SimpleNamespace(content="hi", tool_calls=None)
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice])

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    client = LLMClient(
        base_url="https://openrouter.ai/api/v1",
        model="openrouter/free",
        api_key="sk-test-key",
        stream=False,
        client=fake_openai,
    )
    resp = client.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "hi"
    assert captured_kwargs[0]["stream"] is False
    assert "extra_body" not in captured_kwargs[0]


def test_llm_client_streaming_reassembles_text_and_tool_calls() -> None:
    """LLMClient emits text deltas and reassembles fragmented tool_calls by index."""
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="Hel", tool_calls=None),
                    finish_reason=None,
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="lo!", tool_calls=None),
                    finish_reason=None,
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_1",
                                function=SimpleNamespace(name="read_", arguments='{"pa'),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=1,
                                id="call_2",
                                function=SimpleNamespace(
                                    name="list_dir", arguments="{}"
                                ),
                            ),
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(
                                    name="file", arguments='th": "a.py"}'
                                ),
                            ),
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ]
        ),
    ]

    class _FakeStreamCompletions:
        def create(self, **kwargs: Any) -> Any:
            assert kwargs.get("stream") is True
            return iter(chunks)

    fake_openai = SimpleNamespace(
        chat=SimpleNamespace(completions=_FakeStreamCompletions())
    )
    client = LLMClient(
        base_url="https://openrouter.ai/api/v1",
        model="openrouter/free",
        api_key="sk-test-key",
        stream=True,
        client=fake_openai,
    )

    deltas: list[str] = []
    response = client.chat(
        [{"role": "user", "content": "test"}],
        on_text_delta=deltas.append,
    )

    assert "".join(deltas) == "Hello!"
    assert response.content == "Hello!"
    assert response.finish_reason == "tool_calls"
    assert response.tool_calls == [
        ToolCall(id="call_1", name="read_file", arguments='{"path": "a.py"}'),
        ToolCall(id="call_2", name="list_dir", arguments="{}"),
    ]
