# AI Coding Agent

A minimal, framework-free coding agent for Python 3.11+ that talks directly to any OpenAI-compatible LLM API, with workspace-sandboxed file tools and dangerous-command protection.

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

All 8 keys (matching `.env.example` and `agent/config.py`):

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible API base URL |
| `LLM_MODEL` | `openrouter/free` | Model identifier sent in chat completions |
| `LLM_API_KEY` | *(blank)* | API key for the endpoint (set in `.env`) |
| `STREAM` | `true` | Stream text deltas live (`false` for non-streaming fallback) |
| `WORKSPACE_DIR` | current directory (`.`) | Root directory the agent is confined to (resolved) |
| `MAX_TURNS` | `25` | Maximum assistant/tool turns per task |
| `COMMAND_TIMEOUT` | `60` | Per-command timeout in seconds |
| `MAX_TOOL_OUTPUT_CHARS` | `12000` | Maximum characters returned by a single tool call |

Configuration uses **`python-dotenv`** (`load_dotenv(env_file, override=False)`) loaded into a **`pydantic.BaseModel`** (`Settings` in `agent/config.py`). Process environment variables take precedence over `.env`.

## Permissions & Safety

- **Local shell execution:** `run_command` executes directly on your host inside `WORKSPACE_DIR`. Every `WRITE` and `EXEC` call prompts `[y/n/a]`, non-TTY sessions fail safe and deny `WRITE`/`EXEC`, and destructive commands (`rm -rf`, `sudo`, `mkfs`, `dd if=`, `chmod 777`, piped `curl`/`wget | sh`, `git reset --hard`, `git push --force`/`-f`, `shutdown`/`reboot`, `rd /s`, `del /f /s`, `Format-Volume`) always warn and require explicit confirmation (never bypassed by session "always").
- **Sensitive-file denylist:** `read_file`, `write_file`, `edit_file`, `list_dir`, and `search` block `.env`, `.env.*` (except `.env.example`), `*.pem`, `*.key`, `id_rsa`, and `id_ed25519` (case-insensitive) to reduce the risk of leaking secrets to an LLM API. *(Note: approved `run_command` calls still execute with host user permissions.)*

## Output Truncation Strategy

Outputs exceeding `MAX_TOOL_OUTPUT_CHARS` keep **75% head + 25% tail** with a `[... truncated N chars ...]` marker in between so both initial context and trailing errors/summaries stay visible.

## Development

```bash
uv run ruff check .
uv run pytest -v
```
