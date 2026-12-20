"""UI-agnostic agent execution loop."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from agent.llm import LLMResponse
from agent.permissions import PermissionManager, RiskLevel


class ToolLike(Protocol):
    """Minimal tool interface required by AgentLoop."""

    name: str
    risk_level: RiskLevel


class ToolRegistryLike(Protocol):
    """Minimal tool registry interface required by AgentLoop."""

    def get(self, name: str) -> ToolLike | None: ...

    def openai_schemas(self) -> list[dict[str, Any]]: ...

    def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> str: ...


class LLMClientLike(Protocol):
    """Minimal LLM client interface required by AgentLoop."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse: ...


EventCallback = Callable[[str, dict[str, Any]], None]


@dataclass
class LoopResult:
    """Result returned when AgentLoop finishes handling a task."""

    final_text: str
    turns: int
    stopped_reason: Literal["completed", "max_turns"]


class AgentLoop:
    """Runs multi-turn tool-calling conversations without any CLI or concrete tool imports."""

    def __init__(
        self,
        llm: LLMClientLike,
        registry: ToolRegistryLike,
        permissions: PermissionManager,
        system_prompt: str,
        max_turns: int = 25,
        on_event: EventCallback | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.permissions = permissions
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.on_event = on_event
        self.messages: list[dict[str, Any]] = []
        self.reset()

    def reset(self) -> None:
        """Reset conversation history back to the initial system message."""
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event, payload)

    def run(
        self,
        task: str,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LoopResult:
        """Run the agent loop for a user task until completion or max_turns."""
        self.messages.append({"role": "user", "content": task})
        last_text = ""
        turns = 0

        for turn in range(1, self.max_turns + 1):
            turns = turn
            self._emit("turn_start", {"turn": turn, "max_turns": self.max_turns})

            response = self.llm.chat(
                self.messages,
                tools=self.registry.openai_schemas(),
                on_text_delta=on_text_delta,
            )
            last_text = response.content

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
            }
            if response.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in response.tool_calls
                ]
            self.messages.append(assistant_msg)
            self._emit(
                "assistant_message",
                {
                    "turn": turn,
                    "content": response.content,
                    "tool_calls": len(response.tool_calls),
                },
            )

            if not response.tool_calls:
                self._emit("completed", {"turn": turn, "stopped_reason": "completed"})
                return LoopResult(
                    final_text=response.content,
                    turns=turns,
                    stopped_reason="completed",
                )

            for tc in response.tool_calls:
                tool = self.registry.get(tc.name)
                if tool is None:
                    result = self.registry.execute(tc.name, tc.arguments)
                    self._emit(
                        "tool_result",
                        {
                            "turn": turn,
                            "tool": tc.name,
                            "tool_call_id": tc.id,
                            "result": result,
                            "denied": False,
                        },
                    )
                else:
                    parsed_args = _try_parse_json_dict(tc.arguments)
                    if parsed_args is None:
                        result = self.registry.execute(tc.name, tc.arguments)
                        self._emit(
                            "tool_result",
                            {
                                "turn": turn,
                                "tool": tc.name,
                                "tool_call_id": tc.id,
                                "result": result,
                                "denied": False,
                            },
                        )
                    else:
                        self._emit(
                            "tool_call",
                            {
                                "turn": turn,
                                "tool": tc.name,
                                "tool_call_id": tc.id,
                                "args": parsed_args,
                                "risk_level": tool.risk_level.value,
                            },
                        )
                        if not self.permissions.check(tool.name, tool.risk_level, parsed_args):
                            result = "Permission denied by user."
                            self._emit(
                                "tool_result",
                                {
                                    "turn": turn,
                                    "tool": tc.name,
                                    "tool_call_id": tc.id,
                                    "result": result,
                                    "denied": True,
                                },
                            )
                        else:
                            result = self.registry.execute(tc.name, tc.arguments)
                            self._emit(
                                "tool_result",
                                {
                                    "turn": turn,
                                    "tool": tc.name,
                                    "tool_call_id": tc.id,
                                    "result": result,
                                    "denied": False,
                                },
                            )

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )

        self._emit("completed", {"turn": turns, "stopped_reason": "max_turns"})
        return LoopResult(final_text=last_text, turns=turns, stopped_reason="max_turns")


def _try_parse_json_dict(raw_arguments: str) -> dict[str, Any] | None:
    """Parse tool arguments as a JSON dict, returning None so the registry reports errors."""
    if not raw_arguments or not raw_arguments.strip():
        return {}
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed
