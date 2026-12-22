"""Configuration loading backed by python-dotenv and Pydantic."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from agent.tools.base import is_sensitive_path


class Settings(BaseModel):
    """Runtime settings for the coding agent."""

    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "openrouter/free"
    llm_api_key: str = ""
    stream: bool = True
    workspace_dir: Path = Field(default_factory=lambda: Path.cwd().resolve())
    max_turns: int = Field(default=25, ge=1)
    command_timeout: int = Field(default=60, ge=1)
    web_timeout: int = Field(default=15, ge=1)
    max_tool_output_chars: int = Field(default=100000, ge=100)
    history_file: Path = Field(default=Path(".agent/history.md"))
    goal_file: Path = Field(default=Path(".agent/goal.md"))

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _resolve_workspace_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @model_validator(mode="after")
    def _resolve_memory_files(self) -> Settings:
        for attr in ("history_file", "goal_file"):
            raw = getattr(self, attr).expanduser()
            resolved = raw.resolve() if raw.is_absolute() else (self.workspace_dir / raw).resolve()
            check_target = (
                resolved.relative_to(self.workspace_dir)
                if resolved.is_relative_to(self.workspace_dir)
                else Path(resolved.name)
            )
            if is_sensitive_path(check_target):
                raise ValueError(f"{attr} cannot target a sensitive file: {raw}")
            setattr(self, attr, resolved)
        if self.history_file == self.goal_file:
            raise ValueError("history_file and goal_file must be different paths.")
        return self


_ENV_MAP: dict[str, str] = {
    "LLM_BASE_URL": "llm_base_url",
    "LLM_MODEL": "llm_model",
    "LLM_API_KEY": "llm_api_key",
    "STREAM": "stream",
    "WORKSPACE_DIR": "workspace_dir",
    "MAX_TURNS": "max_turns",
    "COMMAND_TIMEOUT": "command_timeout",
    "WEB_TIMEOUT": "web_timeout",
    "MAX_TOOL_OUTPUT_CHARS": "max_tool_output_chars",
    "HISTORY_FILE": "history_file",
    "GOAL_FILE": "goal_file",
}


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load settings from an optional `.env` file and process environment variables."""
    load_dotenv(env_file, override=False)

    values: dict[str, str] = {}
    for env_key, field_name in _ENV_MAP.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue
        stripped = raw.strip()
        if stripped == "":
            continue
        values[field_name] = stripped

    return Settings.model_validate(values)
