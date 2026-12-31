"""LangGraph StateGraph orchestration, ToolNode middleware, and HITL approval flow."""

from __future__ import annotations

import contextvars
import queue
import threading
from collections.abc import Callable, Sequence
from contextvars import ContextVar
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
PauseAction = Literal["resume", "stop"]
PauseHandler = Callable[[], PauseAction]

DENIED_MESSAGE = "Permission denied by user."
STOPPED_MESSAGE = "Stopped by user."


class _TurnCancelled(Exception):
    """Internal signal raised to abort an in-flight turn without committing state."""


class _PauseController:
    """Thread-safe pause/resume/cancel gate shared with the active LangGraph run."""

    def __init__(self) -> None:
        self._unpaused = threading.Event()
        self._unpaused.set()
        self._cancelled = threading.Event()

    def pause(self) -> None:
        self._unpaused.clear()

    def resume(self) -> None:
        self._unpaused.set()

    def cancel(self) -> None:
        self._cancelled.set()
        self._unpaused.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def wait_if_paused(self) -> None:
        """Block while paused and raise ``_TurnCancelled`` once cancelled."""
        if self._cancelled.is_set():
            raise _TurnCancelled
        if not self._unpaused.is_set():
            self._unpaused.wait()
        if self._cancelled.is_set():
            raise _TurnCancelled


_ACTIVE_PAUSE_CONTROLLER: ContextVar[_PauseController | None] = ContextVar(
    "active_pause_controller",
    default=None,
)


def _check_pause_gate() -> None:
    controller = _ACTIVE_PAUSE_CONTROLLER.get()
    if controller is not None:
        controller.wait_if_paused()


def _check_cancelled() -> None:
    controller = _ACTIVE_PAUSE_CONTROLLER.get()
    if controller is not None and controller.is_cancelled():
        raise _TurnCancelled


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
    stopped_reason: Literal["completed", "max_turns", "stopped"]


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

        _check_pause_gate()
        result = execute(request)
        _check_cancelled()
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
    max_tool_output_chars: int = 100000,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Compile the LangGraph ``StateGraph`` with approval gate and ``ToolNode``."""
    tool_list = list(tools)
    risk_levels = get_tool_risk_levels(tool_list)
    llm_with_tools = model.bind_tools(tool_list) if tool_list else model
    tool_node = _build_tool_node(tool_list, max_tool_output_chars=max_tool_output_chars)

    def agent_node(state: AgentState) -> dict[str, Any]:
        _check_pause_gate()
        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        response = llm_with_tools.invoke(messages)
        _check_pause_gate()
        return {
            "messages": [response],
            "denied_tool_call_ids": [],
            "turn_count": state.get("turn_count", 0) + 1,
        }

    def approval_node(state: AgentState) -> Command[Literal["agent", "tools", "__end__"]]:
        _check_pause_gate()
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
        _check_pause_gate()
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


def _find_unanswered_tool_calls(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Return tool calls from the latest ``AIMessage`` missing matching ``ToolMessage``s."""
    last_ai_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], AIMessage):
            last_ai_idx = idx
            break
    if last_ai_idx == -1:
        return []
    last_ai = messages[last_ai_idx]
    tool_calls = last_ai.tool_calls or []
    if not tool_calls:
        return []
    answered_ids = {
        str(msg.tool_call_id)
        for msg in messages[last_ai_idx + 1 :]
        if isinstance(msg, ToolMessage)
    }
    return [tc for tc in tool_calls if str(tc.get("id") or "") not in answered_ids]


def _cleanup_stopped_state(
    graph: Any,
    config: RunnableConfig,
    partial_text: str,
) -> None:
    """Leave the thread checkpoint valid with no pending interrupts or dangling tool calls."""
    snapshot = graph.get_state(config)
    if snapshot is None or not snapshot.values:
        return
    messages = list(snapshot.values.get("messages") or [])
    if not messages:
        return

    unanswered = _find_unanswered_tool_calls(messages)
    if unanswered:
        cancel_msgs = [
            ToolMessage(
                content=STOPPED_MESSAGE,
                tool_call_id=str(tc.get("id") or ""),
                name=str(tc.get("name") or ""),
            )
            for tc in unanswered
        ]
        graph.update_state(
            config,
            {"messages": cancel_msgs, "denied_tool_call_ids": []},
            as_node="tools",
        )
        snapshot = graph.get_state(config)
        messages = (
            list(snapshot.values.get("messages") or [])
            if snapshot and snapshot.values
            else []
        )

    if messages and isinstance(messages[-1], (HumanMessage, ToolMessage)):
        note = f"{partial_text}\n\n[{STOPPED_MESSAGE}]" if partial_text else f"[{STOPPED_MESSAGE}]"
        graph.update_state(
            config,
            {"messages": [AIMessage(content=note)], "denied_tool_call_ids": []},
            as_node="agent",
        )


def _execute_graph_turn(
    graph: Any,
    task: str,
    *,
    config: RunnableConfig,
    risk_levels: dict[str, RiskLevel] | None,
    max_turns: int,
    stream: bool,
    request_approval: ApprovalHandler,
    emit_delta: Callable[[str], None] | None,
    emit_event: EventCallback,
    controller: _PauseController | None = None,
) -> TurnResult:
    """Drive ``graph.stream`` for one user task until completion, max turns, or cancellation."""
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

    emit_event("turn_start", {"turn": 1, "max_turns": max_turns})

    try:
        while True:
            if controller is not None and controller.is_cancelled():
                raise _TurnCancelled
            pending_approvals: list[dict[str, Any]] | None = None

            stream_iter = graph.stream(
                current_input,
                config=run_config,
                stream_mode=["messages", "updates"],
            )
            try:
                for mode, chunk in stream_iter:
                    if controller is not None and controller.is_cancelled():
                        raise _TurnCancelled
                    if mode == "messages":
                        if not stream or emit_delta is None:
                            continue
                        msg, metadata = chunk
                        if (
                            isinstance(metadata, dict)
                            and metadata.get("langgraph_node") == "agent"
                            and isinstance(msg, AIMessageChunk)
                        ):
                            delta = _extract_text(msg.content)
                            if delta:
                                emit_delta(delta)
                        continue

                    if mode != "updates" or not isinstance(chunk, dict):
                        continue

                    if "__interrupt__" in chunk:
                        interrupts = chunk["__interrupt__"]
                        if interrupts:
                            payload = getattr(interrupts[0], "value", interrupts[0])
                            if isinstance(payload, dict) and isinstance(
                                payload.get("approvals"), list
                            ):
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
                                emit_event(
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
                                    tc_args = (
                                        tc.get("args") if isinstance(tc.get("args"), dict) else {}
                                    )
                                    risk = known_risks.get(tc_name)
                                    emit_event(
                                        "tool_call",
                                        {
                                            "turn": turns,
                                            "tool": tc_name,
                                            "tool_call_id": tc_id,
                                            "args": tc_args,
                                            "risk_level": (
                                                risk.value if risk is not None else "unknown"
                                            ),
                                        },
                                    )

                    if "approval" in chunk and isinstance(chunk["approval"], dict):
                        approval_msgs = chunk["approval"].get("messages") or []
                        for msg in approval_msgs:
                            if isinstance(msg, ToolMessage):
                                emit_event(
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
                            emit_event("turn_start", {"turn": turns + 1, "max_turns": max_turns})

                    if "tools" in chunk and isinstance(chunk["tools"], dict):
                        tool_msgs = chunk["tools"].get("messages") or []
                        for msg in tool_msgs:
                            if isinstance(msg, ToolMessage):
                                content_text = _extract_text(msg.content)
                                emit_event(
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
                            emit_event("turn_start", {"turn": turns + 1, "max_turns": max_turns})
            finally:
                close = getattr(stream_iter, "close", None)
                if callable(close):
                    close()

            if pending_approvals is None:
                break

            decisions = request_approval(pending_approvals)
            if controller is not None and controller.is_cancelled():
                raise _TurnCancelled
            current_input = Command(resume={"decisions": decisions})
    except GraphRecursionError:
        stopped_reason = "max_turns"

    if last_agent_had_tool_calls and turns >= max_turns:
        stopped_reason = "max_turns"

    return TurnResult(final_text=last_text, turns=turns, stopped_reason=stopped_reason)


def run_agent_turn(
    graph: Any,
    task: str,
    *,
    config: RunnableConfig,
    risk_levels: dict[str, RiskLevel] | None = None,
    max_turns: int = 25,
    stream: bool = True,
    approval_handler: ApprovalHandler | None = None,
    pause_handler: PauseHandler | None = None,
    on_text_delta: Callable[[str], None] | None = None,
    on_event: EventCallback | None = None,
) -> TurnResult:
    """Execute one user task through the compiled LangGraph app, handling HITL interrupts.

    When ``pause_handler`` is supplied, the graph executes on a background worker thread so
    ``KeyboardInterrupt`` pauses output and blocks further graph nodes/tool execution until
    the handler returns ``"resume"`` or ``"stop"``.
    """

    def emit(event: str, payload: dict[str, Any]) -> None:
        if on_event is not None:
            on_event(event, payload)

    def default_approval(approvals: list[dict[str, Any]]) -> dict[str, str]:
        return {str(item["id"]): "n" for item in approvals}

    resolved_approval = approval_handler if approval_handler is not None else default_approval

    if pause_handler is None:
        result = _execute_graph_turn(
            graph,
            task,
            config=config,
            risk_levels=risk_levels,
            max_turns=max_turns,
            stream=stream,
            request_approval=resolved_approval,
            emit_delta=on_text_delta if stream else None,
            emit_event=emit,
        )
        emit("completed", {"turn": result.turns, "stopped_reason": result.stopped_reason})
        return result

    controller = _PauseController()
    event_queue: queue.Queue[tuple[Any, ...]] = queue.Queue()
    approval_ready = threading.Event()
    approval_reply: dict[str, dict[str, str]] = {}

    def worker_request_approval(pending: list[dict[str, Any]]) -> dict[str, str]:
        approval_ready.clear()
        approval_reply.pop("decisions", None)
        event_queue.put(("approval", pending))
        while not approval_ready.wait(timeout=0.05):
            if controller.is_cancelled():
                raise _TurnCancelled
        if controller.is_cancelled():
            raise _TurnCancelled
        return approval_reply.pop("decisions", {})

    def worker_main() -> None:
        token = _ACTIVE_PAUSE_CONTROLLER.set(controller)
        try:
            result = _execute_graph_turn(
                graph,
                task,
                config=config,
                risk_levels=risk_levels,
                max_turns=max_turns,
                stream=stream,
                request_approval=worker_request_approval,
                emit_delta=(
                    (lambda delta: event_queue.put(("delta", delta)))
                    if (stream and on_text_delta is not None)
                    else None
                ),
                emit_event=lambda name, payload: event_queue.put(("event", name, payload)),
                controller=controller,
            )
            event_queue.put(("done", result))
        except _TurnCancelled:
            event_queue.put(("cancelled", None))
        except BaseException as exc:
            event_queue.put(("error", exc))
        finally:
            _ACTIVE_PAUSE_CONTROLLER.reset(token)

    ctx = contextvars.copy_context()
    worker = threading.Thread(
        target=ctx.run,
        args=(worker_main,),
        name="agent-turn-worker",
        daemon=True,
    )
    worker.start()

    turns = 0
    last_text = ""
    current_turn_streamed: list[str] = []
    pending_approval_request: list[dict[str, Any]] | None = None

    def handle_pause() -> bool:
        """Pause the worker and ask the user whether to resume (True) or stop (False)."""
        controller.pause()
        try:
            action = pause_handler()
        except (EOFError, KeyboardInterrupt):
            action = "stop"
        if action == "resume":
            controller.resume()
            return True
        controller.cancel()
        approval_ready.set()
        return False

    def finish_stopped() -> TurnResult:
        worker.join(timeout=0.5)
        partial_text = "".join(current_turn_streamed)
        _cleanup_stopped_state(graph, config, partial_text)
        final_text = partial_text if partial_text else last_text
        emit("completed", {"turn": turns, "stopped_reason": "stopped"})
        return TurnResult(final_text=final_text, turns=turns, stopped_reason="stopped")

    while True:
        if pending_approval_request is not None:
            try:
                decisions = resolved_approval(pending_approval_request)
            except KeyboardInterrupt:
                if not handle_pause():
                    return finish_stopped()
                continue
            approval_reply["decisions"] = decisions
            pending_approval_request = None
            approval_ready.set()
            continue

        try:
            item = event_queue.get(timeout=0.1)
        except queue.Empty:
            if not worker.is_alive():
                break
            continue
        except KeyboardInterrupt:
            if not handle_pause():
                return finish_stopped()
            continue

        kind = item[0]
        if kind == "delta":
            delta = str(item[1])
            current_turn_streamed.append(delta)
            if on_text_delta is not None:
                try:
                    on_text_delta(delta)
                except KeyboardInterrupt:
                    if not handle_pause():
                        return finish_stopped()
            continue

        if kind == "event":
            name = str(item[1])
            payload = item[2]
            if name == "assistant_message" and isinstance(payload, dict):
                turns = int(payload.get("turn", turns))
                last_text = str(payload.get("content", last_text))
                current_turn_streamed.clear()
            elif name == "turn_start":
                current_turn_streamed.clear()
            try:
                emit(name, payload)
            except KeyboardInterrupt:
                if not handle_pause():
                    return finish_stopped()
            continue

        if kind == "approval":
            pending_approval_request = item[1]
            continue

        if kind == "done":
            worker.join(timeout=1.0)
            result = item[1]
            emit("completed", {"turn": result.turns, "stopped_reason": result.stopped_reason})
            return result

        if kind == "cancelled":
            return finish_stopped()

        if kind == "error":
            worker.join(timeout=1.0)
            raise item[1]

    worker.join(timeout=1.0)
    if controller.is_cancelled():
        return finish_stopped()
    emit("completed", {"turn": turns, "stopped_reason": "completed"})
    return TurnResult(final_text=last_text, turns=turns, stopped_reason="completed")
