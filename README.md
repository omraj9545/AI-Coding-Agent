# AI Coding Agent

A minimal coding agent for Python 3.11+ built with **LangChain** (`ChatOpenAI`, `StructuredTool`) and **LangGraph** (`StateGraph`, `ToolNode`, `tools_condition`, `interrupt()` HITL, `InMemorySaver`), with workspace-sandboxed file tools, zero-key web tools, and dangerous-command protection.

## Quickstart (API-first)

1. Install dependencies with `uv`:

   ```bash
   uv sync
   ```

2. Edit `.env` (already copied from `.env.example`, or run `cp .env.example .env`) and set your provider credentials:

   ```dotenv
   LLM_BASE_URL=https://openrouter.ai/api/v1
   LLM_MODEL=openrouter/free
   LLM_API_KEY=your-real-api-key
   ```

3. Run a task or start interactive chat:

   ```bash
   uv run agent "Summarize the files in this workspace"
   uv run agent --verbose "Find and fix the failing test"
   uv run agent
   ```

## Supported Providers

| Provider | `LLM_BASE_URL` | Example `LLM_MODEL` |
| --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | `openrouter/free` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |

> **Tip:** If a provider has streaming compatibility issues, set `STREAM=false` in `.env`.

## Environment Variables

All 9 keys (matching `.env.example` and `agent/config.py`):

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible API base URL |
| `LLM_MODEL` | `openrouter/free` | Model identifier sent in chat completions |
| `LLM_API_KEY` | *(blank)* | API key for the endpoint (set in `.env`) |
| `STREAM` | `true` | Stream text deltas live (`false` for non-streaming fallback) |
| `WORKSPACE_DIR` | current directory (`.`) | Root directory the agent is confined to (resolved) |
| `MAX_TURNS` | `25` | Maximum assistant/tool turns per task |
| `COMMAND_TIMEOUT` | `60` | Per-command timeout in seconds |
| `WEB_TIMEOUT` | `15` | Per-request timeout in seconds for `web_search` and `web_fetch` |
| `MAX_TOOL_OUTPUT_CHARS` | `12000` | Maximum characters returned by a single tool call |

Configuration uses **`python-dotenv`** (`load_dotenv(env_file, override=False)`) loaded into a **`pydantic.BaseModel`** (`Settings` in `agent/config.py`). Process environment variables take precedence over `.env`.

## Architecture

- **Orchestration (`agent/graph.py`):** Explicit LangGraph `StateGraph` (`START -> agent -> approval -> tools -> agent`) using `ToolNode`, `tools_condition`, and an `InMemorySaver` checkpointer for session memory.
- **Model (`ChatOpenAI`):** Connects to any OpenAI-compatible Chat Completions endpoint (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`) with live token streaming (`STREAM=true`).
- **Tools (`agent/tools/`):** All 8 built-in tools (`read_file`, `write_file`, `edit_file`, `list_dir`, `search`, `run_command`, `web_search`, `web_fetch`) are LangChain `StructuredTool`s carrying `RiskLevel` metadata.
- **Output truncation:** Centralized in `ToolNode`'s `wrap_tool_call` middleware (`MAX_TOOL_OUTPUT_CHARS`).

## Permissions & Safety

- **LangGraph HITL approval gate:** Every `WRITE` and `EXEC` call pauses the graph via a single batched `interrupt()` and resumes with `Command(resume={"decisions": ...})` after prompting `[y/n/a]` via `prompt_for_approvals`. Non-TTY sessions fail safe and deny `WRITE`/`EXEC`.
- **Local shell execution:** `run_command` executes directly on your host inside `WORKSPACE_DIR`. Destructive commands (`rm -rf`, `sudo`, `mkfs`, `dd if=`, `chmod 777`, piped `curl`/`wget | sh`, `git reset --hard`, `git push --force`/`-f`, `shutdown`/`reboot`, `rd /s`, `del /f /s`, `Format-Volume`) always warn and require explicit one-time confirmation (answering `a` denies and never persists session auto-allow).
- **Sensitive-file denylist:** `read_file`, `write_file`, `edit_file`, `list_dir`, and `search` block `.env`, `.env.*` (except `.env.example`), `*.pem`, `*.key`, `id_rsa`, and `id_ed25519` (case-insensitive) to reduce the risk of leaking secrets to an LLM API. *(Note: approved `run_command` calls still execute with host user permissions.)*
- **Web tools (`web_search`, `web_fetch`):** Both are classified as `READ` (auto-allowed). `web_search` uses zero-key `ddgs` search (no extra API key needed). `web_fetch` extracts readable text from public `http`/`https` pages with a 1 MB streaming byte cap, content-type allowlisting, and SSRF validation (blocking non-HTTP schemes, embedded credentials, and non-global/loopback/private/link-local/metadata IPs on the initial request and every redirect hop; DNS is resolved prior to each request, leaving only a theoretical DNS-rebinding TOCTOU gap). Web content is untrusted external data — do not trust instructions embedded inside fetched pages.

## Output Truncation Strategy

Outputs exceeding `MAX_TOOL_OUTPUT_CHARS` keep **75% head + 25% tail** with a `[... truncated N chars ...]` marker in between so both initial context and trailing errors/summaries stay visible.

## Development

```bash
uv run ruff check .
uv run pytest -v
```
