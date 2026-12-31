"""Persistent session history summary and goal tracking backed by workspace markdown files."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agent.tools.base import truncate_output

MAX_MEMORY_PROMPT_CHARS = 8000
MAX_UPDATE_TASK_CHARS = 4000
MAX_UPDATE_REPLY_CHARS = 6000
MAX_UPDATE_TOOL_EVENTS = 30

_CODE_FENCE_RE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL | re.IGNORECASE)

_UPDATE_SYSTEM_PROMPT = (
    "You maintain two concise, persistent workspace memory files for a coding assistant:\n"
    "1. goal: the user's current overarching goal, active sub-goals, and progress status.\n"
    "2. history: a rolling summary of the session so far — completed work, key decisions, "
    "files inspected/changed, important findings, and open items.\n\n"
    "Rules:\n"
    "- Merge the latest turn into the existing goal and history instead of dropping prior "
    "context that is still relevant.\n"
    "- Keep both fields concise, accurate, and grounded strictly in the provided turn data "
    "(aim for under 250 words each).\n"
    "- Format each field as clean plain text or short Markdown bullet points.\n"
    '- Respond ONLY with a valid JSON object having string keys "goal" and "history":\n'
    '{"goal": "...", "history": "..."}'
)


def _extract_response_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content) if content is not None else ""


def parse_memory_update(raw_text: str) -> tuple[str, str] | None:
    """Parse ``{"goal": ..., "history": ...}`` from a model response, or return ``None``."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        snippet = cleaned[start : end + 1]
        if snippet != cleaned:
            candidates.append(snippet)

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        history = data.get("history")
        goal = data.get("goal")
        if isinstance(history, str) and isinstance(goal, str):
            return history.strip(), goal.strip()
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = text.rstrip() + "\n" if text.strip() else ""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class SessionMemory:
    """Reads and automatically updates persistent rolling history and goal files."""

    def __init__(self, history_path: Path, goal_path: Path) -> None:
        self.history_path = history_path
        self.goal_path = goal_path

    def _read_optional(self, path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""

    def load(self) -> tuple[str, str]:
        """Return ``(history_text, goal_text)``, using empty strings when files are missing."""
        return self._read_optional(self.history_path), self._read_optional(self.goal_path)

    def save(self, history: str, goal: str) -> None:
        """Atomically overwrite both the history summary file and the goal file."""
        _atomic_write_text(self.history_path, history)
        _atomic_write_text(self.goal_path, goal)

    def format_for_prompt(self) -> str:
        """Format saved history and goal as a system-prompt context section."""
        history, goal = self.load()
        if not history and not goal:
            return ""

        goal_section = (
            truncate_output(goal, MAX_MEMORY_PROMPT_CHARS) if goal else "(No goal recorded yet.)"
        )
        history_section = (
            truncate_output(history, MAX_MEMORY_PROMPT_CHARS)
            if history
            else "(No history summary recorded yet.)"
        )
        return (
            "Persistent session memory (loaded from workspace files and automatically "
            "updated after each turn):\n\n"
            f"### Current Goal\n{goal_section}\n\n"
            f"### Session History Summary\n{history_section}"
        )

    def build_update_messages(
        self,
        *,
        current_history: str,
        current_goal: str,
        user_task: str,
        assistant_reply: str,
        tool_events: Sequence[str],
        stopped_reason: str,
    ) -> list[BaseMessage]:
        """Build the prompt messages used to produce updated rolling memory fields."""
        task_text = truncate_output(user_task.strip(), MAX_UPDATE_TASK_CHARS)
        reply_text = (
            truncate_output(assistant_reply.strip(), MAX_UPDATE_REPLY_CHARS)
            if assistant_reply.strip()
            else "(No final assistant text returned.)"
        )
        recent_tools = list(tool_events)[-MAX_UPDATE_TOOL_EVENTS:]
        tools_text = "\n".join(f"- {entry}" for entry in recent_tools) if recent_tools else "(none)"
        goal_text = (
            truncate_output(current_goal, MAX_MEMORY_PROMPT_CHARS) if current_goal else "(none)"
        )
        history_text = (
            truncate_output(current_history, MAX_MEMORY_PROMPT_CHARS)
            if current_history
            else "(none)"
        )

        payload = (
            f"Existing goal:\n{goal_text}\n\n"
            f"Existing history summary:\n{history_text}\n\n"
            f"Latest turn outcome: {stopped_reason}\n\n"
            f"Latest user request:\n{task_text}\n\n"
            f"Tools used this turn:\n{tools_text}\n\n"
            f"Latest assistant reply:\n{reply_text}"
        )
        return [
            SystemMessage(content=_UPDATE_SYSTEM_PROMPT),
            HumanMessage(content=payload),
        ]

    def update_after_turn(
        self,
        model: BaseChatModel,
        *,
        user_task: str,
        assistant_reply: str,
        tool_events: Sequence[str],
        stopped_reason: str,
        config: RunnableConfig | None = None,
    ) -> tuple[str, str] | None:
        """Ask ``model`` to merge the completed turn into the rolling history and goal files."""
        current_history, current_goal = self.load()
        messages = self.build_update_messages(
            current_history=current_history,
            current_goal=current_goal,
            user_task=user_task,
            assistant_reply=assistant_reply,
            tool_events=tool_events,
            stopped_reason=stopped_reason,
        )
        if config is not None:
            response = model.invoke(messages, config=config)
        else:
            response = model.invoke(messages)
        parsed = parse_memory_update(_extract_response_text(response.content))
        if parsed is None:
            return None
        new_history, new_goal = parsed
        self.save(new_history, new_goal)
        return new_history, new_goal
