"""Typer CLI entrypoint for one-shot and interactive coding-agent sessions."""

from __future__ import annotations

import json
from typing import Annotated, Any
from urllib.parse import urlparse

import openai
import typer
from rich.console import Console

from agent.config import Settings, load_settings
from agent.llm import LLMClient
from agent.loop import AgentLoop
from agent.permissions import PermissionManager
from agent.prompts import build_system_prompt
from agent.tools import build_default_registry

app = typer.Typer(
    add_completion=False,
    help="AI Coding Agent with workspace-sandboxed tool execution.",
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


def _build_loop(
    settings: Settings,
    console: Console,
    verbose: bool,
    stream_state: dict[str, bool],
) -> AgentLoop:
    llm = LLMClient(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        stream=settings.stream,
    )
    registry = build_default_registry(settings)
    permissions = PermissionManager(output_fn=lambda msg: console.print(msg, markup=False))
    system_prompt = build_system_prompt(settings.workspace_dir)

    def flush_stream_line() -> None:
        if stream_state["active"]:
            console.file.write("\n")
            console.file.flush()
            stream_state["active"] = False

    def on_event(event: str, payload: dict[str, Any]) -> None:
        if event == "assistant_message":
            flush_stream_line()
            return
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

    return AgentLoop(
        llm=llm,
        registry=registry,
        permissions=permissions,
        system_prompt=system_prompt,
        max_turns=settings.max_turns,
        on_event=on_event,
    )


def _run_task(
    loop: AgentLoop,
    task: str,
    console: Console,
    stream: bool,
    stream_state: dict[str, bool],
) -> None:
    streamed_any = False

    def on_text_delta(delta: str) -> None:
        nonlocal streamed_any
        streamed_any = True
        stream_state["active"] = True
        console.file.write(delta)
        console.file.flush()

    result = loop.run(task, on_text_delta=on_text_delta if stream else None)
    if stream_state["active"]:
        console.file.write("\n")
        console.file.flush()
        stream_state["active"] = False
    elif not streamed_any and result.final_text:
        console.print(result.final_text, markup=False)

    if result.stopped_reason == "max_turns":
        console.print(
            f"[bold red]Stopped:[/bold red] reached max turns limit ({result.turns})."
        )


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

    stream_state = {"active": False}
    loop = _build_loop(settings, console, verbose=verbose, stream_state=stream_state)

    if task is not None:
        try:
            _run_task(loop, task, console, stream=settings.stream, stream_state=stream_state)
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
        return

    console.print(
        f"[bold green]AI Coding Agent[/bold green] | model={settings.llm_model} "
        f"| workspace={settings.workspace_dir}"
    )
    console.print("[dim]Type 'exit' or 'quit' to leave.[/dim]")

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
            _run_task(loop, stripped, console, stream=settings.stream, stream_state=stream_state)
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
