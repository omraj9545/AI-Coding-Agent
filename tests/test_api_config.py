"""Tests for remote OpenAI-compatible API configuration and preflight validation."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.cli import _validate_api_settings
from agent.config import _ENV_MAP, Settings, load_settings
from agent.llm import LLMClient


def test_load_settings_remote_api_env_file(tmp_path: Path) -> None:
    """Loading a remote API `.env` parses configured values cleanly."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "LLM_BASE_URL=https://openrouter.ai/api/v1",
                "LLM_MODEL=openrouter/free",
                "LLM_API_KEY=sk-test-remote-123",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    saved = {key: os.environ.pop(key, None) for key in _ENV_MAP}
    try:
        settings = load_settings(env_file)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.llm_model == "openrouter/free"
    assert settings.llm_api_key == "sk-test-remote-123"


def test_settings_defaults_are_api_first() -> None:
    """Default Settings target OpenRouter with an empty API key."""
    settings = Settings()
    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.llm_model == "openrouter/free"
    assert settings.llm_api_key == ""


def test_llm_client_non_streaming_omits_extra_body() -> None:
    """LLMClient sends standard OpenAI parameters without extra_body."""
    captured_kwargs: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_kwargs.append(kwargs)
            msg = SimpleNamespace(content="ok", tool_calls=None)
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice])

    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    client = LLMClient(
        base_url="https://openrouter.ai/api/v1",
        model="openrouter/free",
        api_key="sk-test-remote-123",
        stream=False,
        client=fake_openai,
    )

    response = client.chat([{"role": "user", "content": "ping"}])
    assert response.content == "ok"
    assert "extra_body" not in captured_kwargs[0]


@pytest.mark.parametrize("api_key", ["", "ollama", "your-api-key-here"])
def test_validate_api_settings_rejects_placeholder_or_empty_remote_key(
    api_key: str,
) -> None:
    """Non-localhost base URLs reject empty or placeholder API keys."""
    settings = Settings(
        llm_base_url="https://openrouter.ai/api/v1",
        llm_model="openrouter/free",
        llm_api_key=api_key,
    )

    error = _validate_api_settings(settings)
    assert error is not None
    assert "LLM_BASE_URL" in error
    assert "LLM_MODEL" in error
    assert "LLM_API_KEY" in error


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:8000/v1",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
    ],
)
def test_validate_api_settings_allows_localhost_without_key(base_url: str) -> None:
    """Localhost endpoints (e.g. local mock servers) do not require a remote API key."""
    settings = Settings(
        llm_base_url=base_url,
        llm_model="openrouter/free",
        llm_api_key="",
    )
    assert _validate_api_settings(settings) is None


def test_validate_api_settings_allows_remote_url_with_real_key() -> None:
    """Remote OpenAI-compatible URLs pass preflight validation with a real API key."""
    settings = Settings(
        llm_base_url="https://openrouter.ai/api/v1",
        llm_model="openrouter/free",
        llm_api_key="sk-or-v1-real-looking-key",
    )
    assert _validate_api_settings(settings) is None
