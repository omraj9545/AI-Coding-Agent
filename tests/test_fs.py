"""Offline unit tests for filesystem tools, glob matching, and file-size guards."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agent.tools.base import MAX_TEXT_FILE_BYTES, SandboxError, matches_glob
from agent.tools.fs import (
    make_delete_file_tool,
    make_glob_files_tool,
    make_move_file_tool,
    make_read_file_tool,
)


def test_matches_glob_handles_recursive_and_dotfiles() -> None:
    """matches_glob handles recursive **/, basename globs, and dotfiles cleanly."""
    assert matches_glob("app.py", "**/*.py")
    assert matches_glob("src/pkg/app.py", "**/*.py")
    assert matches_glob("src/app.py", "src/*.py")
    assert not matches_glob("src/pkg/app.py", "src/*.py")
    assert matches_glob(".env.example", "./.env.*")
    assert matches_glob("sub/.env.example", "*.example")
    assert not matches_glob("app.py", "")


def test_read_file_size_guard_rejects_oversized_file(tmp_path: Path) -> None:
    """read_file returns an error before loading files larger than MAX_TEXT_FILE_BYTES."""
    huge = tmp_path / "huge.txt"
    huge.write_bytes(b"a" * (MAX_TEXT_FILE_BYTES + 1))

    result = make_read_file_tool(tmp_path).invoke({"path": "huge.txt"})

    assert result.startswith("Error:")
    assert "2 MiB" in result


def test_glob_files_filters_skips_caps_and_guards_symlinks(tmp_path: Path) -> None:
    """glob_files matches recursively, skips sensitive/ignored files, caps, and guards escapes."""
    (tmp_path / "root.py").write_text("print(1)\n", encoding="utf-8")
    nested = tmp_path / "src" / "pkg"
    nested.mkdir(parents=True)
    (nested / "mod.py").write_text("print(2)\n", encoding="utf-8")
    (nested / "notes.md").write_text("# notes\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SECRET=placeholder\n", encoding="utf-8")
    for ignored in (".git", ".venv", "__pycache__", "node_modules"):
        d = tmp_path / ignored
        d.mkdir()
        (d / "skip.py").write_text("x = 1\n", encoding="utf-8")

    outside = tmp_path.parent / f"{tmp_path.name}_outside"
    outside.mkdir(exist_ok=True)
    try:
        (outside / "leak.py").write_text("secret\n", encoding="utf-8")
        link = tmp_path / "escape_link"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pass

        tool = make_glob_files_tool(tmp_path)
        py_files = tool.invoke({"pattern": "**/*.py"})
        assert py_files == "root.py\nsrc/pkg/mod.py"

        env_files = tool.invoke({"pattern": ".env*"})
        assert env_files == ".env.example"

        capped = tool.invoke({"pattern": "**/*", "max_results": 2})
        assert "showing first 2 of" in capped

        sub_only = tool.invoke({"pattern": "*.md", "path": "src"})
        assert sub_only == "src/pkg/notes.md"

        with pytest.raises(SandboxError):
            tool.invoke({"pattern": "*", "path": ".."})
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_delete_file_behavior_and_safety(tmp_path: Path) -> None:
    """delete_file removes single workspace files and blocks dirs, missing, and secrets."""
    target = tmp_path / "remove_me.txt"
    target.write_text("bye\n", encoding="utf-8")
    folder = tmp_path / "subdir"
    folder.mkdir()

    tool = make_delete_file_tool(tmp_path)
    assert tool.invoke({"path": "remove_me.txt"}) == "Deleted remove_me.txt."
    assert not target.exists()

    assert "not found" in tool.invoke({"path": "remove_me.txt"}).lower()
    assert "directory" in tool.invoke({"path": "subdir"}).lower()
    assert folder.exists()

    with pytest.raises(SandboxError, match="sensitive"):
        tool.invoke({"path": ".env"})
    with pytest.raises(SandboxError, match="escapes"):
        tool.invoke({"path": "../outside.txt"})


def test_move_file_behavior_overwrite_and_safety(tmp_path: Path) -> None:
    """move_file renames/moves safely, protects existing files by default, and enforces sandbox."""
    src = tmp_path / "a.txt"
    src.write_text("alpha", encoding="utf-8")
    existing = tmp_path / "existing.txt"
    existing.write_text("keep", encoding="utf-8")
    subdir = tmp_path / "dir_target"
    subdir.mkdir()

    tool = make_move_file_tool(tmp_path)
    assert "same path" in tool.invoke({"source": "a.txt", "destination": "a.txt"}).lower()
    assert "already exists" in tool.invoke(
        {"source": "a.txt", "destination": "existing.txt"}
    ).lower()
    assert existing.read_text(encoding="utf-8") == "keep"

    assert "existing directory" in tool.invoke(
        {"source": "a.txt", "destination": "dir_target"}
    ).lower()

    assert tool.invoke({"source": "a.txt", "destination": "nested/b.txt"}).startswith("Moved ")
    assert not src.exists()
    assert (tmp_path / "nested" / "b.txt").read_text(encoding="utf-8") == "alpha"

    assert tool.invoke(
        {"source": "nested/b.txt", "destination": "existing.txt", "overwrite": True}
    ).startswith("Moved ")
    assert existing.read_text(encoding="utf-8") == "alpha"

    with pytest.raises(SandboxError, match="sensitive"):
        tool.invoke({"source": "existing.txt", "destination": ".env"})
    with pytest.raises(SandboxError, match="escapes"):
        tool.invoke({"source": "existing.txt", "destination": "../escape.txt"})
