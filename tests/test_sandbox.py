"""Tests for workspace path sandboxing and output truncation."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.tools.base import (
    SandboxError,
    is_sensitive_path,
    resolve_safe_path,
    truncate_output,
)
from agent.tools.search import SearchArgs, SearchTool


def test_resolve_safe_path_allows_relative_and_nested(tmp_path: Path) -> None:
    """Relative and nested paths inside the workspace resolve cleanly."""
    root = tmp_path.resolve()
    assert resolve_safe_path(root, "file.txt") == root / "file.txt"
    assert resolve_safe_path(root, "a/b/c.py") == root / "a" / "b" / "c.py"
    assert resolve_safe_path(root, ".") == root


def test_resolve_safe_path_allows_absolute_inside_workspace(tmp_path: Path) -> None:
    """Absolute paths that resolve within the workspace are allowed."""
    root = tmp_path.resolve()
    target = root / "nested" / "ok.txt"
    assert resolve_safe_path(root, str(target)) == target


def test_resolve_safe_path_rejects_parent_traversal(tmp_path: Path) -> None:
    """Relative traversal escaping the workspace raises SandboxError."""
    with pytest.raises(SandboxError):
        resolve_safe_path(tmp_path, "../outside.txt")

    with pytest.raises(SandboxError):
        resolve_safe_path(tmp_path, "sub/../../outside.txt")


def test_resolve_safe_path_rejects_absolute_outside_workspace(tmp_path: Path) -> None:
    """Absolute paths outside the workspace raise SandboxError."""
    outside = tmp_path.parent / "outside_secret.txt"
    with pytest.raises(SandboxError):
        resolve_safe_path(tmp_path, str(outside))


def test_resolve_safe_path_rejects_null_byte(tmp_path: Path) -> None:
    """Paths containing null bytes are rejected."""
    with pytest.raises(SandboxError):
        resolve_safe_path(tmp_path, "safe.txt\x00.py")


def test_resolve_safe_path_rejects_symlink_escape(tmp_path: Path) -> None:
    """Symlinks pointing outside the workspace are rejected."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret = outside_dir / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")

    link = workspace / "escape_link"
    try:
        link.symlink_to(outside_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("OS refused symlink creation without elevated privileges")

    with pytest.raises(SandboxError):
        resolve_safe_path(workspace, "escape_link/secret.txt")


def test_truncate_output_under_and_at_limit() -> None:
    """Output within max_chars is returned unchanged."""
    text = "hello world"
    assert truncate_output(text, 100) == text
    assert truncate_output(text, len(text)) == text


def test_truncate_output_over_limit_inserts_marker_and_bounds_size() -> None:
    """Long output is truncated with a marker and stays bounded."""
    text = ("A" * 2000) + ("M" * 2000) + ("Z" * 2000)
    max_chars = 400
    result = truncate_output(text, max_chars)

    assert "[... truncated " in result
    assert "chars ...]" in result
    assert result.startswith("A")
    assert result.endswith("Z")
    assert len(result) < len(text)
    assert len(result) <= max_chars + 64


def test_truncate_output_handles_small_max_chars() -> None:
    """Very small max_chars values still truncate gracefully."""
    text = "0123456789" * 50
    result = truncate_output(text, 20)

    assert len(result) < len(text)
    assert len(result) <= 84


@pytest.mark.parametrize(
    "raw_path",
    [
        ".env",
        ".ENV",
        ".env.local",
        ".env.production",
        "nested/.env",
        "certs/server.pem",
        "private.KEY",
        "ssh/id_rsa",
        "ssh/id_ed25519",
    ],
)
def test_resolve_safe_path_blocks_sensitive_files(tmp_path: Path, raw_path: str) -> None:
    """Sensitive credential and key files are blocked by default."""
    with pytest.raises(SandboxError, match="sensitive"):
        resolve_safe_path(tmp_path, raw_path)


def test_resolve_safe_path_allows_env_example_and_opt_in(tmp_path: Path) -> None:
    """`.env.example` stays allowed, and `allow_sensitive=True` opts in explicitly."""
    root = tmp_path.resolve()
    assert resolve_safe_path(root, ".env.example") == root / ".env.example"
    assert resolve_safe_path(root, "sub/.env.example") == root / "sub" / ".env.example"
    assert resolve_safe_path(root, ".env", allow_sensitive=True) == root / ".env"
    assert not is_sensitive_path(Path(".env.example"))
    assert is_sensitive_path(Path(".env.local"))


def test_search_skips_sensitive_files(tmp_path: Path) -> None:
    """Directory search skips secrets while keeping `.env.example` searchable."""
    (tmp_path / ".env").write_text("SECRET_TOKEN=supersecret\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET_TOKEN=local\n", encoding="utf-8")
    (tmp_path / "server.key").write_text("SECRET_TOKEN=key\n", encoding="utf-8")
    (tmp_path / "cert.pem").write_text("SECRET_TOKEN=pem\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SECRET_TOKEN=placeholder\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("SECRET_TOKEN = 'env'\n", encoding="utf-8")

    result = SearchTool(tmp_path).run(SearchArgs(pattern="SECRET_TOKEN"))

    assert ".env.example:1:" in result
    assert "app.py:1:" in result
    assert "supersecret" not in result
    assert "local" not in result
    assert "server.key" not in result
    assert "cert.pem" not in result
