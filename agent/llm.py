"""Thin OpenAI-compatible LLM client with optional streaming and tool-call reassembly."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


@dataclass
class ToolCall:
    """Normalized tool call returned by the language model."""

    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    """Normalized assistant completion returned by LLMClient.chat."""

    content: str
    tool_calls: list[ToolCall]
    finish_reason: str | None = None


class LLMClient:
    """Minimal wrapper around an OpenAI-compatible Chat Completions client."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        stream: bool = True,
        client: Any = None,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.stream = stream
        self._client = client if client is not None else OpenAI(base_url=base_url, api_key=api_key)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """Send chat messages and return the complete text and reassembled tool calls."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": self.stream,
        }
        if tools:
            kwargs["tools"] = tools

        response = self._client.chat.completions.create(**kwargs)
        if self.stream:
            return self._consume_stream(response, on_text_delta=on_text_delta)
        return self._consume_non_stream(response, on_text_delta=on_text_delta)

    def _consume_non_stream(
        self,
        response: Any,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message
        content = message.content or ""
        if on_text_delta is not None and content:
            on_text_delta(content)

        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(message.tool_calls or []):
            fn = tc.function
            tool_calls.append(
                ToolCall(
                    id=tc.id or f"call_{idx}",
                    name=fn.name or "",
                    arguments=fn.arguments or "",
                )
            )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),
        )

    def _consume_stream(
        self,
        stream: Any,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        content_parts: list[str] = []
        finish_reason: str | None = None
        tc_buffers: dict[int, dict[str, str]] = {}

        for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None) is not None:
                finish_reason = choice.finish_reason

            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            text = getattr(delta, "content", None)
            if text:
                content_parts.append(text)
                if on_text_delta is not None:
                    on_text_delta(text)

            delta_tool_calls = getattr(delta, "tool_calls", None)
            if not delta_tool_calls:
                continue

            for tc_delta in delta_tool_calls:
                idx = getattr(tc_delta, "index", None)
                if idx is None:
                    idx = 0
                buf = tc_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                tc_id = getattr(tc_delta, "id", None)
                if tc_id:
                    buf["id"] = tc_id
                fn = getattr(tc_delta, "function", None)
                if fn is not None:
                    fn_name = getattr(fn, "name", None)
                    if fn_name:
                        buf["name"] += fn_name
                    fn_args = getattr(fn, "arguments", None)
                    if fn_args:
                        buf["arguments"] += fn_args

        tool_calls = [
            ToolCall(
                id=buf["id"] or f"call_{idx}",
                name=buf["name"],
                arguments=buf["arguments"],
            )
            for idx, buf in sorted(tc_buffers.items())
        ]

        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
        )
