"""LangGraph StateGraph orchestration, ToolNode middleware, and HITL approval flow."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from agent.config import Settings
from agent.permissions import RiskLevel, is_dangerous_command
from agent.tools import get_tool_risk_levels
from agent.tools.base import SandboxError, truncate_output

EventCallback = Callable[[str, dict[str, Any]], None]
ApprovalHandler = Callable[[list[dict[str, Any]]], dict[str, str]]

DENIED_MESSAGE = "Permission denied by user."


class AgentState(MessagesState):
    """Graph state persisted across turns by the LangGraph checkpointer."""

    always_allowed: list[str]
    denied_tool_call_ids: list[str]
    turn_count: int


@dataclass
class TurnResult:
    """Result returned when ``run_agent_turn`` finishes handling one user task."""

    final_text: str
    turns: int
    stopped_reason: Literal["completed", "max_turns"]


def create_chat_model(settings: Settings) -> ChatOpenAI:
    """Construct a ``ChatOpenAI`` client configured for Chat Completions endpoints."""
    api_key = settings.llm_api_key.strip() or "not-needed"
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=api_key,
        streaming=settings.stream,
        use_responses_api=False,
    )


def _extract_text(content: Any) -> str:
    """Extract plain text from string or block-list LangChain message content."""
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


def _format_tool_error(exc: Exception) -> str:
    """Format tool validation, sandbox, and runtime errors concisely for the model."""
    if isinstance(exc, ValidationError):
        return f"Error: Invalid arguments: {exc}"
    if isinstance(exc, SandboxError):
        return f"Error: {exc}"
    message = str(exc)
    if message.startswith("Error:"):
        return message
    return f"Error: {type(exc).__name__}: {message}"


def _build_tool_node(
    tools: Sequence[BaseTool],
    max_tool_output_chars: int,
) -> ToolNode:
    """Create a ``ToolNode`` enforcing denial short-circuiting and output truncation."""

    def wrap_tool_call(
        request: ToolCallRequest,
        execute: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        state = request.state if isinstance(request.state, dict) else {}
        denied_ids = set(state.get("denied_tool_call_ids", []))
        tool_call = request.tool_call
        call_id = str(tool_call.get("id") or "")
        call_name = str(tool_call.get("name") or "")

        if call_id in denied_ids:
            return ToolMessage(content=DENIED_MESSAGE, tool_call_id=call_id, name=call_name)

        result = execute(request)
        if isinstance(result, ToolMessage) and isinstance(result.content, str):
            truncated = truncate_output(result.content, max_tool_output_chars)
            if truncated != result.content:
                return result.model_copy(update={"content": truncated})
        return result

    return ToolNode(
        list(tools),
        handle_tool_errors=_format_tool_error,
        wrap_tool_call=wrap_tool_call,
    )


def build_agent_graph(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: str,
    *,
    max_turns: int = 25,
    max_tool_output_chars: int = 12000,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Compile the LangGraph ``StateGraph`` with approval gate and ``ToolNode``."""
    tool_list = list(tools)
    risk_levels = get_tool_risk_levels(tool_list)
    llm_with_tools = model.bind_tools(tool_list) if tool_list else model
    tool_node = _build_tool_node(tool_list, max_tool_output_chars=max_tool_output_chars)

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        response = llm_with_tools.invoke(messages)
        return {
            "messages": [response],
            "denied_tool_call_ids": [],
            "turn_count": state.get("turn_count", 0) + 1,
        }

    def approval_node(state: AgentState) -> Command[Literal["agent", "tools", "__end__"]]:
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return Command(goto=END, update={"denied_tool_call_ids": []})

        always_allowed = set(state.get("always_allowed", []))
        pending: list[dict[str, Any]] = []
        for tc in last_msg.tool_calls:
            call_id = str(tc.get("id") or "")
            name = str(tc.get("name") or "")
            args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            risk = risk_levels.get(name)
            if risk is None or risk == RiskLevel.READ:
                continue

            danger_reason: str | None = None
            if risk == RiskLevel.EXEC:
                danger_reason = is_dangerous_command(str(args.get("command", "")))

            if danger_reason is None and risk.value in always_allowed:
                continue

            pending.append(
                {
                    "id": call_id,
                    "name": name,
                    "risk_level": risk.value,
                    "args": args,
                    "danger_reason": danger_reason,
                }
            )

        if not pending:
            return Command(goto="tools", update={"denied_tool_call_ids": []})

        resume_payload = interrupt({"approvals": pending})
        raw_decisions = (
            resume_payload.get("decisions", {}) if isinstance(resume_payload, dict) else {}
        )

        denied_ids: list[str] = []
        updated_always = set(always_allowed)
        for item in pending:
            call_id = str(item["id"])
            risk_value = str(item["risk_level"])
            danger_reason = item["danger_reason"]
            decision = str(raw_decisions.get(call_id, "n")).strip().lower()

            if danger_reason is not None:
                # High-risk commands never accept session auto-allow.
                if decision not in {"y", "yes"}:
                    denied_ids.append(call_id)
            elif decision in {"y", "yes"}:
                continue
            elif decision in {"a", "always"}:
                updated_always.add(risk_value)
            else:
                denied_ids.append(call_id)

        if len(denied_ids) == len(last_msg.tool_calls):
            denied_msgs = [
                ToolMessage(
                    content=DENIED_MESSAGE,
                    tool_call_id=str(tc.get("id") or ""),
                    name=str(tc.get("name") or ""),
                )
                for tc in last_msg.tool_calls
            ]
            next_node: Literal["agent", "__end__"] = (
                END if state.get("turn_count", 0) >= max_turns else "agent"
            )
            return Command(
                goto=next_node,
                update={
                    "messages": denied_msgs,
                    "always_allowed": sorted(updated_always),
                    "denied_tool_call_ids": [],
                },
            )

        return Command(
            goto="tools",
            update={
                "always_allowed": sorted(updated_always),
                "denied_tool_call_ids": denied_ids,
            },
        )

    def after_tools(state: AgentState) -> Literal["agent", "__end__"]:
        if state.get("turn_count", 0) >= max_turns:
            return END
        return "agent"

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("approval", approval_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "approval", END: END},
    )
    workflow.add_conditional_edges(
        "tools",
        after_tools,
        {"agent": "agent", END: END},
    )

    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return workflow.compile(checkpointer=saver)


def run_agent_turn(
    graph: Any,
    task: str,
    *,
    config: RunnableConfig,
    risk_levels: dict[str, RiskLevel] | None = None,
    max_turns: int = 25,
    stream: bool = True,
    approval_handler: ApprovalHandler | None = None,
    on_text_delta: Callable[[str], None] | None = None,
    on_event: EventCallback | None = None,
) -> TurnResult:
    """Execute one user task through the compiled LangGraph app, handling HITL interrupts."""

    def emit(event: str, payload: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(event, payload)

    run_config: RunnableConfig = {**config, "recursion_limit": max_turns * 3 + 2}
    current_input: Any = {
        "messages": [HumanMessage(content=task)],
        "turn_count": 0,
        "denied_tool_call_ids": [],
    }
    known_risks = risk_levels or {}
    turns = 0
    last_text = ""
    last_agent_had_tool_calls = False
    stopped_reason: Literal["completed", "max_turns"] = "completed"

    emit("turn_start", {"turn": 1, "max_turns": max_turns})

    try:
        while True:
            pending_approvals: list[dict[str, Any]] | None = None

            for mode, chunk in graph.stream(
                current_input,
                config=run_config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "messages":
                    if not stream or on_text_delta is None:
                        continue
                    msg, metadata = chunk
                    if (
                        isinstance(metadata, dict)
                        and metadata.get("langgraph_node") == "agent"
                        and isinstance(msg, AIMessageChunk)
                    ):
                        delta = _extract_text(msg.content)
                        if delta:
                            on_text_delta(delta)
                    continue

                if mode != "updates" or not isinstance(chunk, dict):
                    continue

                if "__interrupt__" in chunk:
                    interrupts = chunk["__interrupt__"]
                    if interrupts:
                        payload = getattr(interrupts[0], "value", interrupts[0])
                        if isinstance(payload, dict) and isinstance(payload.get("approvals"), list):
                            pending_approvals = payload["approvals"]
                        else:
                            pending_approvals = []
                    continue

                if "agent" in chunk and isinstance(chunk["agent"], dict):
                    agent_messages = chunk["agent"].get("messages") or []
                    if agent_messages:
                        ai_msg = agent_messages[-1]
                        if isinstance(ai_msg, AIMessage):
                            turns = int(chunk["agent"].get("turn_count", turns + 1))
                            last_text = _extract_text(ai_msg.content)
                            tool_calls = ai_msg.tool_calls or []
                            last_agent_had_tool_calls = bool(tool_calls)
                            emit(
                                "assistant_message",
                                {
                                    "turn": turns,
                                    "content": last_text,
                                    "tool_calls": len(tool_calls),
                                },
                            )
                            for tc in tool_calls:
                                tc_name = str(tc.get("name") or "")
                                tc_id = str(tc.get("id") or "")
                                tc_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                                risk = known_risks.get(tc_name)
                                emit(
                                    "tool_call",
                                    {
                                        "turn": turns,
                                        "tool": tc_name,
                                        "tool_call_id": tc_id,
                                        "args": tc_args,
                                        "risk_level": risk.value if risk is not None else "unknown",
                                    },
                                )

                if "approval" in chunk and isinstance(chunk["approval"], dict):
                    approval_msgs = chunk["approval"].get("messages") or []
                    for msg in approval_msgs:
                        if isinstance(msg, ToolMessage):
                            emit(
                                "tool_result",
                                {
                                    "turn": turns,
                                    "tool": msg.name or "",
                                    "tool_call_id": msg.tool_call_id,
                                    "result": _extract_text(msg.content),
                                    "denied": True,
                                },
                            )
                    if approval_msgs and turns < max_turns:
                        emit("turn_start", {"turn": turns + 1, "max_turns": max_turns})

                if "tools" in chunk and isinstance(chunk["tools"], dict):
                    tool_msgs = chunk["tools"].get("messages") or []
                    for msg in tool_msgs:
                        if isinstance(msg, ToolMessage):
                            content_text = _extract_text(msg.content)
                            emit(
                                "tool_result",
                                {
                                    "turn": turns,
                                    "tool": msg.name or "",
                                    "tool_call_id": msg.tool_call_id,
                                    "result": content_text,
                                    "denied": content_text == DENIED_MESSAGE,
                                },
                            )
                    if tool_msgs and turns < max_turns:
                        emit("turn_start", {"turn": turns + 1, "max_turns": max_turns})

            if pending_approvals is None:
                break

            if approval_handler is not None:
                decisions = approval_handler(pending_approvals)
            else:
                decisions = {str(item["id"]): "n" for item in pending_approvals}
            current_input = Command(resume={"decisions": decisions})
    except GraphRecursionError:
        stopped_reason = "max_turns"

    if last_agent_had_tool_calls and turns >= max_turns:
        stopped_reason = "max_turns"

    emit("completed", {"turn": turns, "stopped_reason": stopped_reason})
    return TurnResult(final_text=last_text, turns=turns, stopped_reason=stopped_reason)
