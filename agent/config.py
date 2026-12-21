"""Configuration loading backed by python-dotenv and Pydantic."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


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
    max_tool_output_chars: int = Field(default=12000, ge=100)

    @field_validator("workspace_dir", mode="after")
    @classmethod
    def _resolve_workspace_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()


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
