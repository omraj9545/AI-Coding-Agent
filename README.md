# AI Coding Agent

Think of this project as a **smart helper that sits in your terminal and helps you read, write, search, and fix code** inside one folder on your computer.

It uses an AI model (like a brain in the cloud) plus **14 built-in tools** (its hands). Before it does anything risky — like changing, moving, or deleting a file, or running a command — **it stops and asks for your permission first.**

---

## How It Works 

```text
You type a task
   │
   ▼
1. The AI "brain" thinks about what to do
   │
   ▼
2. It picks a tool
   │
   ▼
3. Safety Gate:
   - Safe tools (reading & searching)
   - Risky tools (changing/deleting files or running commands)
   │
   ▼
4. The tool returns its answer (trimmed if it's way too long)
   │
   ▼
5. Repeat until the job is done, then explain the result to you
```

Under the hood, it's built in Python (3.11+) using **LangChain** (to connect to AI models and define tools) and **LangGraph** (to run that loop above and remember your chat during a session).

---

## Getting Started 

1. **Install the project's packages** using [`uv`](https://docs.astral.sh/uv/):

   ```bash
   uv sync
   ```

2. **Add your AI key** in a file called `.env` (copy it from `.env.example` if you don't have one yet):

   ```dotenv
   LLM_BASE_URL=https://openrouter.ai/api/v1
   LLM_MODEL=openrouter/free
   LLM_API_KEY=your-real-api-key
   ```

3. **Run the agent:**

   ```bash
   # Give it one job and exit
   uv run agent "Summarize the files in this workspace"

   # Same thing, but show every tool it uses
   uv run agent --verbose "Find and fix the failing test"

   # Start a back-and-forth chat (type 'exit' or 'quit' to leave)
   uv run agent
   ```

> **Tip:** Press `Ctrl+C` while the agent is responding to **pause** it, then choose `r` to **resume** or `s` (or `Ctrl+C` again) to **stop** cleanly without losing your chat history.

### AI Providers You Can Use

| Provider | `LLM_BASE_URL` | Example `LLM_MODEL` |
| --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | `openrouter/free` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |

> **Tip:** If words print weirdly or cut off, set `STREAM=false` in `.env` so it waits and prints each answer all at once.

---

## The 14 Tools It Can Use

Every tool has a **risk level** that decides whether it runs right away or asks you first.

### Look-Only Tools (`READ` — runs automatically)

These only look at stuff and never change your files.

| Tool | What it does  |
| --- | --- |
| `read_file` | Reads a text file (skips files bigger than 2 MB so it doesn't get bogged down). |
| `list_dir` | Lists the files and folders inside one folder. |
| `glob_files` | Searches through subfolders to find files matching a name pattern (like `*.py`). |
| `search` | Looks for words or patterns inside files. Can filter by file type, limit matches, and show nearby lines. |
| `git_status` | Shows which files in your project have changed (uses Git). |
| `git_diff` | Shows line-by-line edits you made in Git (automatically skips secret files). |
| `git_log` | Shows a short list of recent Git save points (commits). |
| `web_search` | Searches the public internet (no extra search key needed — powered by `ddgs`). |
| `web_fetch` | Reads the text on a public webpage (up to 1 MB). |

### Change Tools (`WRITE` — Needs Approval)

These change files in your folder, so the agent pauses and asks `[y/n/a]` before running them.

| Tool | What it does  |
| --- | --- |
| `write_file` | Makes a brand-new file or replaces a whole file. |
| `edit_file` | Changes just a small piece of an existing file. |
| `delete_file` | Deletes **one file** (refuses to delete whole folders). |
| `move_file` | Moves or renames a file or folder (won't overwrite an existing file unless allowed). |

### Command Tool (`EXEC` — Needs Approval)

| Tool | What it does  |
| --- | --- |
| `run_command` | Runs a real terminal command on your computer inside your chosen folder (it knows whether you're on Windows `cmd.exe` or `/bin/sh`). |

---

## How It Keeps You Safe

- **It asks before making changes:** Whenever it wants to use a `WRITE` or `EXEC` tool, it asks:
  - `y` = yes, do it this once
  - `n` = no, skip it
  - `a` = always allow this kind of tool for the rest of this chat
  - If nobody is at the keyboard (non-interactive mode), it automatically says **no**.
- **Extra alarm for scary commands:** Dangerous commands (like `rm -rf`, `sudo`, `mkfs`, `dd if=`, `chmod 777`, piped `curl`/`wget | sh`, `git reset --hard`, `git push --force`, `shutdown`/`reboot`, `rd /s`, `del /f /s`, or `Format-Volume`) always print a big warning and **never** let you pick "always allow."
- **Stays inside one folder (a "sandbox"):** All file, search, and Git tools stay locked inside `WORKSPACE_DIR` so the agent can't wander around your computer. *(Approved `run_command` calls still run directly on your computer, so read them carefully before pressing `y`!)*
- **Protects secret files:** Tools like `read_file`, `write_file`, `edit_file`, `delete_file`, `move_file`, `list_dir`, `glob_files`, `search`, `git_diff`, and `git_log` block or skip secret-looking files (`.env`, `.env.*` except `.env.example`, `*.pem`, `*.key`, `id_rsa`, and `id_ed25519`) so passwords and keys aren't accidentally sent to an AI service.
- **Careful on the web:** `web_fetch` only visits public `http`/`https` websites (it blocks private home-network or computer-only addresses, logins inside URLs, and weird file types). The agent also treats webpage text like untrusted notes — it won't blindly obey instructions hidden on a website.
- **No giant walls of text:** If a tool spits out more than `MAX_TOOL_OUTPUT_CHARS` (default: `100,000` characters), the agent keeps the **first 75%** and the **last 25%** with `[... truncated N chars ...]` in the middle. That way you still see the start of the output *and* any error message at the end.

---

## Settings (`.env` Variables)

These 11 settings go in your `.env` file (matching `.env.example` and `agent/config.py`). Real environment variables on your computer override `.env`.

| Setting | Default | What it controls |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | Web address of your AI provider. |
| `LLM_MODEL` | `openrouter/free` | Which AI model to talk to. |
| `LLM_API_KEY` | *(blank)* | Your secret key for that AI provider (keep this private!). |
| `STREAM` | `true` | Print words as they arrive (`false` prints the whole reply at once). |
| `WORKSPACE_DIR` | `.` (current folder) | The one folder the agent is allowed to work inside. |
| `MAX_TURNS` | `25` | Max back-and-forth steps per task so it doesn't loop forever. |
| `COMMAND_TIMEOUT` | `60` | Max seconds a command or Git check can run before stopping. |
| `WEB_TIMEOUT` | `15` | Max seconds to wait for `web_search` or `web_fetch`. |
| `MAX_TOOL_OUTPUT_CHARS` | `100000` | Max characters a single tool can return at once. |
| `HISTORY_FILE` | `.agent/history.md` | Rolling session summary file updated automatically after each turn (loaded at startup). |
| `GOAL_FILE` | `.agent/goal.md` | Rolling goal file updated automatically after each turn (loaded at startup). |

---

## Observability (LangSmith)

Tracing is optional and disabled by default. To send run traces to [LangSmith](https://smith.langchain.com/), uncomment these variables in `.env` (loaded automatically by `python-dotenv` on startup):

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_your_key_here
LANGSMITH_PROJECT=ai-coding-agent
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

### What gets traced

- **Graph turns (`coding_agent_turn`)** and **human-in-the-loop approval resumes**, grouped by `thread_id` with `cli` and model tags plus `thread_id`, `model`, `workspace`, and `stream` metadata.
- **Session memory updates (`memory_update`)**, tagged with `cli`, `memory`, and the active model, plus `thread_id`, `model`, and `workspace` metadata.
- **Automatic flush on exit**: the CLI calls `wait_for_all_tracers()` in a `finally` block so queued traces flush before exiting (normal completion, API errors, `KeyboardInterrupt`, and interactive exit).

> **Privacy & security:** When enabled, traces send prompts, `read_file` contents, `git_diff` output, `run_command` output, and `web_fetch` content to the configured LangSmith endpoint. Disable tracing with `LANGSMITH_TRACING=false`, hide trace inputs with `LANGCHAIN_HIDE_INPUTS=true`, or point `LANGSMITH_ENDPOINT` to an EU or self-hosted LangSmith instance when needed.

---

## Project Layout 

- `agent/cli.py` — Runs the terminal command (`uv run agent`).
- `agent/config.py` — Reads your `.env` settings.
- `agent/graph.py` — Runs the main AI loop, approval pauses, `Ctrl+C` pause/resume/stop handling, and chat memory.
- `agent/memory.py` — Reads and automatically updates the rolling history summary and goal files after every turn.
- `agent/permissions.py` — Decides risk levels, spots scary commands, and asks `[y/n/a]`.
- `agent/prompts.py` — Gives the AI its instructions (including which OS/shell you're on).
- `agent/tools/` — Contains all 14 tools (files, search, Git, shell, and web) plus the sandbox & text-trimming helpers.
- `tests/` — Automated checks that make sure everything keeps working.

---
