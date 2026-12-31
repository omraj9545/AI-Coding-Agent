"""Typer CLI entrypoint backed by LangChain tools and a LangGraph agent."""

from __future__ import annotations

import json
import sys
import uuid
from collections.abc import Callable
from typing import Annotated, Any
from urllib.parse import urlparse

import openai
import typer
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers
from rich.console import Console

from agent.config import Settings, load_settings
from agent.graph import PauseAction, build_agent_graph, create_chat_model, run_agent_turn
from agent.memory import SessionMemory
from agent.permissions import RiskLevel, prompt_for_approvals
from agent.prompts import build_system_prompt
from agent.tools import build_default_tools, get_tool_risk_levels

app = typer.Typer(
    add_completion=False,
    help="AI Coding Agent powered by LangChain and LangGraph.",
)


_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PLACEHOLDER_API_KEYS = frozenset({"", "ollama", "your-api-key-here"})


def _validate_api_settings(settings: Settings) -> str | None:
    """Return an actionable error message if a remote API endpoint lacks a real key."""
    host = (urlparse(settings.llm_base_url).hostname or "").lower()
    if host in _LOCAL_HOSTS:
        return None
    if settings.llm_api_key.strip().lower() in _PLACEHOLDER_API_KEYS:
        return (
            f"Missing API key for remote endpoint '{settings.llm_base_url}'. "
            "Please configure LLM_BASE_URL, LLM_MODEL, and LLM_API_KEY in your .env file."
        )
    return None


def _format_api_error(exc: Exception, settings: Settings) -> str:
    """Format OpenAI SDK exceptions into concise, actionable messages."""
    if isinstance(exc, openai.AuthenticationError):
        return (
            f"Authentication failed for {settings.llm_base_url} (model={settings.llm_model}). "
            "Check LLM_API_KEY in your .env file."
        )
    if isinstance(exc, openai.RateLimitError):
        return (
            f"Rate limit or quota exceeded for {settings.llm_base_url} "
            f"(model={settings.llm_model}). Wait briefly or check your provider billing/limits."
        )
    if isinstance(exc, openai.APIConnectionError):
        return (
            f"Could not connect to {settings.llm_base_url}. "
            "Check LLM_BASE_URL and your network connection."
        )
    if isinstance(exc, openai.APIStatusError):
        return (
            f"API error {exc.status_code} from {settings.llm_base_url} "
            f"(model={settings.llm_model}): {exc.message}"
        )
    return str(exc)


def _format_event_preview(text: str, limit: int = 800) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[... preview truncated ({len(text)} chars total) ...]"


def _flush_tracers() -> None:
    """Flush queued LangSmith/LangChain tracer callbacks before CLI exit."""
    try:
        wait_for_all_tracers()
    except Exception:
        pass


def _build_session(
    settings: Settings,
) -> tuple[Any, dict[str, RiskLevel], Any, SessionMemory]:
    model = create_chat_model(settings)
    tools = build_default_tools(settings)
    risk_levels = get_tool_risk_levels(tools)
    memory = SessionMemory(settings.history_file, settings.goal_file)
    system_prompt = build_system_prompt(
        settings.workspace_dir,
        memory_context=memory.format_for_prompt(),
    )
    graph = build_agent_graph(
        model,
        tools,
        system_prompt,
        max_turns=settings.max_turns,
        max_tool_output_chars=settings.max_tool_output_chars,
    )
    return graph, risk_levels, model, memory


def _prompt_pause_action(
    console: Console,
    stream_state: dict[str, bool],
    *,
    input_fn: Callable[[str], str] | None = None,
    is_tty: Callable[[], bool] | None = None,
) -> PauseAction:
    """Prompt the user to resume or stop a paused response."""
    if stream_state["active"]:
        console.file.write("\n")
        console.file.flush()
        stream_state["active"] = False

    has_custom_input = input_fn is not None
    read_input: Callable[[str], str] = input_fn if input_fn is not None else input
    check_tty: Callable[[], bool] = is_tty if is_tty is not None else sys.stdin.isatty

    if not has_custom_input and not check_tty():
        return "stop"

    prompt = "Paused. Choose [r=resume / s=stop] (Ctrl+C to stop): "
    while True:
        try:
            reply = read_input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "stop"
        if reply in {"r", "resume"}:
            console.print("[dim]Resuming...[/dim]")
            return "resume"
        if reply in {"s", "stop"}:
            return "stop"
        prompt = "Please enter 'r' to resume or 's' to stop: "


def _run_task(
    graph: Any,
    risk_levels: dict[str, RiskLevel],
    thread_id: str,
    task: str,
    settings: Settings,
    console: Console,
    verbose: bool,
    stream_state: dict[str, bool],
    *,
    model: Any | None = None,
    memory: SessionMemory | None = None,
) -> str:
    streamed_any = False
    tool_events: list[str] = []

    def flush_stream_line() -> None:
        if stream_state["active"]:
            console.file.write("\n")
            console.file.flush()
            stream_state["active"] = False

    def on_text_delta(delta: str) -> None:
        nonlocal streamed_any
        streamed_any = True
        stream_state["active"] = True
        console.file.write(delta)
        console.file.flush()

    def on_event(event: str, payload: dict[str, Any]) -> None:
        if event == "assistant_message":
            flush_stream_line()
            return
        if event == "tool_call":
            args_text = json.dumps(payload.get("args", {}), ensure_ascii=False)
            tool_events.append(f"{payload['tool']}({_format_event_preview(args_text, limit=200)})")
        elif event == "tool_result" and payload.get("denied"):
            tool_events.append(f"denied {payload['tool']}")
        if not verbose:
            return
        if event == "turn_start":
            console.print(f"[dim]--- Turn {payload['turn']}/{payload['max_turns']} ---[/dim]")
        elif event == "tool_call":
            args_text = json.dumps(payload.get("args", {}), ensure_ascii=False)
            console.print("[bold yellow]tool>[/bold yellow] ", end="")
            console.print(
                f"{payload['tool']} ({payload['risk_level']}) {args_text}",
                markup=False,
            )
        elif event == "tool_result":
            label = "denied" if payload.get("denied") else "result"
            console.print(f"[dim]{label} ({payload['tool']}):[/dim]")
            console.print(_format_event_preview(str(payload.get("result", ""))), markup=False)

    def approval_handler(approvals: list[dict[str, Any]]) -> dict[str, str]:
        flush_stream_line()
        return prompt_for_approvals(
            approvals,
            output_fn=lambda msg: console.print(msg, markup=False),
        )

    run_config: RunnableConfig = {
        "configurable": {"thread_id": thread_id},
        "run_name": "coding_agent_turn",
        "tags": ["cli", settings.llm_model],
        "metadata": {
            "thread_id": thread_id,
            "model": settings.llm_model,
            "workspace": str(settings.workspace_dir),
            "stream": settings.stream,
        },
    }
    result = run_agent_turn(
        graph,
        task,
        config=run_config,
        risk_levels=risk_levels,
        max_turns=settings.max_turns,
        stream=settings.stream,
        approval_handler=approval_handler,
        pause_handler=lambda: _prompt_pause_action(console, stream_state),
        on_text_delta=on_text_delta if settings.stream else None,
        on_event=on_event,
    )
    flush_stream_line()
    if not streamed_any and result.final_text and result.stopped_reason != "stopped":
        console.print(result.final_text, markup=False)

    if result.stopped_reason == "max_turns":
        console.print(
            f"[bold red]Stopped:[/bold red] reached max turns limit ({result.turns})."
        )
    elif result.stopped_reason == "stopped":
        console.print("[yellow]Response stopped.[/yellow]")

    if result.stopped_reason != "stopped" and model is not None and memory is not None:
        memory_config: RunnableConfig = {
            "run_name": "memory_update",
            "tags": ["cli", "memory", settings.llm_model],
            "metadata": {
                "thread_id": thread_id,
                "model": settings.llm_model,
                "workspace": str(settings.workspace_dir),
            },
        }
        try:
            updated = memory.update_after_turn(
                model,
                user_task=task,
                assistant_reply=result.final_text,
                tool_events=tool_events,
                stopped_reason=result.stopped_reason,
                config=memory_config,
            )
        except KeyboardInterrupt:
            console.print("[yellow]Memory update skipped.[/yellow]")
        except Exception as exc:
            console.print("[dim]Warning: failed to update history/goal files: [/dim]", end="")
            console.print(_format_api_error(exc, settings), markup=False)
        else:
            if updated is None:
                console.print(
                    "[dim]Note: could not parse history/goal update from model response.[/dim]"
                )
    return result.stopped_reason


@app.command()
def main(
    task: Annotated[
        str | None,
        typer.Argument(help="Task to execute once. Omit to start interactive chat."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show turn headers, tool calls, and tool outputs."),
    ] = False,
) -> None:
    """Run AI Coding Agent on a single task or start an interactive chat session."""
    console = Console()
    settings = load_settings()
    validation_error = _validate_api_settings(settings)
    if validation_error is not None:
        console.print("[bold red]Configuration error:[/bold red] ", end="")
        console.print(validation_error, markup=False)
        raise typer.Exit(code=1)

    graph, risk_levels, model, memory = _build_session(settings)
    thread_id = uuid.uuid4().hex
    stream_state = {"active": False}

    try:
        if task is not None:
            try:
                stopped_reason = _run_task(
                    graph,
                    risk_levels,
                    thread_id,
                    task,
                    settings,
                    console,
                    verbose=verbose,
                    stream_state=stream_state,
                    model=model,
                    memory=memory,
                )
            except (
                openai.AuthenticationError,
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.APIStatusError,
            ) as exc:
                if stream_state["active"]:
                    console.file.write("\n")
                    console.file.flush()
                    stream_state["active"] = False
                console.print("[bold red]API error:[/bold red] ", end="")
                console.print(_format_api_error(exc, settings), markup=False)
                raise typer.Exit(code=1) from None
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted.[/yellow]")
                raise typer.Exit(code=130) from None
            if stopped_reason == "stopped":
                raise typer.Exit(code=130)
            return

        console.print(
            f"[bold green]AI Coding Agent[/bold green] | model={settings.llm_model} "
            f"| workspace={settings.workspace_dir}"
        )
        console.print(
            f"[dim]Memory: history={settings.history_file} | goal={settings.goal_file}[/dim]"
        )
        console.print(
            "[dim]Press Ctrl+C while responding to pause. Type 'exit' or 'quit' to leave.[/dim]"
        )

        while True:
            try:
                user_input = console.input("[bold cyan]you>[/bold cyan] ")
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Bye.[/dim]")
                break

            stripped = user_input.strip()
            if not stripped:
                continue
            if stripped.lower() in {"exit", "quit"}:
                break

            try:
                _run_task(
                    graph,
                    risk_levels,
                    thread_id,
                    stripped,
                    settings,
                    console,
                    verbose=verbose,
                    stream_state=stream_state,
                    model=model,
                    memory=memory,
                )
            except (
                openai.AuthenticationError,
                openai.RateLimitError,
                openai.APIConnectionError,
                openai.APIStatusError,
            ) as exc:
                if stream_state["active"]:
                    console.file.write("\n")
                    console.file.flush()
                    stream_state["active"] = False
                console.print("[bold red]API error:[/bold red] ", end="")
                console.print(_format_api_error(exc, settings), markup=False)
            except KeyboardInterrupt:
                console.print("\n[yellow]Task interrupted.[/yellow]")
    finally:
        _flush_tracers()
