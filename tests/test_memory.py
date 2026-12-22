"""Offline tests for MAX_TOOL_OUTPUT_CHARS=100k and persistent session memory files."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field, ValidationError
from rich.console import Console

from agent.cli import _run_task
from agent.config import _ENV_MAP, Settings, load_settings
from agent.graph import build_agent_graph
from agent.memory import MAX_MEMORY_PROMPT_CHARS, SessionMemory, parse_memory_update
from agent.prompts import build_system_prompt


class _MemoryFakeModel(BaseChatModel):
    responses: list[AIMessage]
    call_history: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "memory-fake"

    def bind_tools(
        self,
        tools: Any,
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
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


def test_settings_defaults_and_memory_path_validation(tmp_path: Path) -> None:
    """Defaults use 100k output chars and .agent/{history,goal}.md with safety checks."""
    settings = Settings(workspace_dir=tmp_path)
    assert settings.max_tool_output_chars == 100000
    assert settings.history_file == (tmp_path / ".agent" / "history.md").resolve()
    assert settings.goal_file == (tmp_path / ".agent" / "goal.md").resolve()

    custom_abs_goal = (tmp_path.parent / "custom-goal.md").resolve()
    custom = Settings(
        workspace_dir=tmp_path,
        history_file=Path("notes/session.md"),
        goal_file=custom_abs_goal,
    )
    assert custom.history_file == (tmp_path / "notes" / "session.md").resolve()
    assert custom.goal_file == custom_abs_goal

    with pytest.raises(ValidationError):
        Settings(workspace_dir=tmp_path, history_file=Path(".env"))

    with pytest.raises(ValidationError):
        Settings(
            workspace_dir=tmp_path,
            history_file=Path(".agent/same.md"),
            goal_file=Path(".agent/same.md"),
        )


def test_load_settings_parses_memory_env_vars(tmp_path: Path) -> None:
    """load_settings reads HISTORY_FILE, GOAL_FILE, and MAX_TOOL_OUTPUT_CHARS from .env."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                f"WORKSPACE_DIR={tmp_path}",
                "MAX_TOOL_OUTPUT_CHARS=100000",
                "HISTORY_FILE=mem/hist.md",
                "GOAL_FILE=mem/goal.md",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    saved = {key: os.environ.pop(key, None) for key in _ENV_MAP}
    try:
        loaded = load_settings(env_file)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    assert loaded.max_tool_output_chars == 100000
    assert loaded.history_file == (tmp_path / "mem" / "hist.md").resolve()
    assert loaded.goal_file == (tmp_path / "mem" / "goal.md").resolve()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"goal": "Ship v1", "history": "Added tests."}', ("Added tests.", "Ship v1")),
        (
            '```json\n{"goal": "Refactor", "history": "Mapped modules."}\n```',
            ("Mapped modules.", "Refactor"),
        ),
        (
            'Here is the JSON:\n{"goal": "Fix bug", "history": "Found cause."}\nDone.',
            ("Found cause.", "Fix bug"),
        ),
        ("not json at all", None),
        ('{"goal": "Only goal"}', None),
        ('{"goal": 123, "history": "ok"}', None),
    ],
)
def test_parse_memory_update_variants(raw: str, expected: tuple[str, str] | None) -> None:
    """parse_memory_update accepts valid JSON variants and rejects malformed payloads."""
    assert parse_memory_update(raw) == expected


def test_session_memory_load_save_update_and_prompt_formatting(tmp_path: Path) -> None:
    """SessionMemory persists rolling updates, preserves files on bad JSON, and caps prompt."""
    memory = SessionMemory(tmp_path / ".agent" / "history.md", tmp_path / ".agent" / "goal.md")
    assert memory.load() == ("", "")
    assert memory.format_for_prompt() == ""

    model = _MemoryFakeModel(
        responses=[
            AIMessage(content='{"goal": "Add auth", "history": "Inspected cli.py."}'),
            AIMessage(content='{"goal": "Add auth (in progress)", "history": "Added login."}'),
            AIMessage(content="oops not json"),
        ]
    )

    first = memory.update_after_turn(
        model,
        user_task="Plan auth",
        assistant_reply="I inspected cli.py.",
        tool_events=['read_file({"path": "agent/cli.py"})'],
        stopped_reason="completed",
    )
    assert first == ("Inspected cli.py.", "Add auth")
    assert memory.history_path.read_text(encoding="utf-8") == "Inspected cli.py.\n"
    assert memory.goal_path.read_text(encoding="utf-8") == "Add auth\n"

    second = memory.update_after_turn(
        model,
        user_task="Implement login",
        assistant_reply="Added login.",
        tool_events=['edit_file({"path": "agent/cli.py"})'],
        stopped_reason="completed",
    )
    assert second == ("Added login.", "Add auth (in progress)")
    second_prompt = str(model.call_history[1][1].content)
    assert "Add auth" in second_prompt
    assert "Inspected cli.py." in second_prompt

    third = memory.update_after_turn(
        model,
        user_task="Break output",
        assistant_reply="Done.",
        tool_events=[],
        stopped_reason="completed",
    )
    assert third is None
    # Existing valid files remain untouched when update fails to parse.
    assert memory.history_path.read_text(encoding="utf-8") == "Added login.\n"
    assert memory.goal_path.read_text(encoding="utf-8") == "Add auth (in progress)\n"

    prompt = build_system_prompt(tmp_path, memory_context=memory.format_for_prompt())
    assert "### Current Goal" in prompt
    assert "Add auth (in progress)" in prompt
    assert "### Session History Summary" in prompt
    assert "Added login." in prompt

    huge = "x" * (MAX_MEMORY_PROMPT_CHARS + 500)
    memory.save(huge, "goal")
    formatted = memory.format_for_prompt()
    assert "truncated" in formatted


def test_cli_run_task_updates_memory_after_completed_turn(tmp_path: Path) -> None:
    """_run_task updates history/goal files automatically after completing a task."""
    settings = Settings(workspace_dir=tmp_path, stream=False)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    model = _MemoryFakeModel(
        responses=[
            AIMessage(content="Finished the task."),
            AIMessage(
                content='{"goal": "Finish demo", "history": "Completed the requested task."}'
            ),
        ]
    )
    tools: list[BaseTool] = []
    graph = build_agent_graph(model, tools, "sys")
    console = Console(file=io.StringIO(), force_terminal=False)

    reason = _run_task(
        graph,
        {},
        "t-mem",
        "Run demo",
        settings,
        console,
        verbose=False,
        stream_state={"active": False},
        model=model,
        memory=memory,
    )

    assert reason == "completed"
    assert memory.goal_path.read_text(encoding="utf-8") == "Finish demo\n"
    assert memory.history_path.read_text(encoding="utf-8") == "Completed the requested task.\n"


def test_cli_run_task_handles_memory_update_error_gracefully(tmp_path: Path) -> None:
    """A failure during memory update prints a warning instead of aborting the task."""

    class _FailingSecondCallModel(_MemoryFakeModel):
        def _generate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: CallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.call_history.append(list(messages))
            if len(self.call_history) == 2:
                raise RuntimeError("rate limit")
            return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])

    settings = Settings(workspace_dir=tmp_path, stream=False)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    model = _FailingSecondCallModel(responses=[AIMessage(content="Primary answer.")])
    graph = build_agent_graph(model, [], "sys")
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False)

    reason = _run_task(
        graph,
        {},
        "t-mem-err",
        "Do work",
        settings,
        console,
        verbose=False,
        stream_state={"active": False},
        model=model,
        memory=memory,
    )

    assert reason == "completed"
    output = buf.getvalue()
    assert "Primary answer." in output
    assert "failed to update history/goal files" in output.lower()
