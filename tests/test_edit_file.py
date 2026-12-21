"""Tests for filesystem LangChain tools (read_file, write_file, edit_file, list_dir)."""

from __future__ import annotations

from pathlib import Path

from agent.tools.fs import (
    make_edit_file_tool,
    make_list_dir_tool,
    make_read_file_tool,
    make_write_file_tool,
)


def test_write_file_creates_parents_and_writes_content(tmp_path: Path) -> None:
    """write_file creates missing parent directories and writes UTF-8 text."""
    tool = make_write_file_tool(tmp_path)
    result = tool.invoke({"path": "a/b/note.txt", "content": "hello\nworld\n"})

    assert not result.startswith("Error:")
    assert (tmp_path / "a" / "b" / "note.txt").read_text(encoding="utf-8") == (
        "hello\nworld\n"
    )


def test_read_file_full_and_line_range(tmp_path: Path) -> None:
    """read_file returns 1-based numbered lines for full and sliced reads."""
    target = tmp_path / "sample.txt"
    target.write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
    tool = make_read_file_tool(tmp_path)

    full = tool.invoke({"path": "sample.txt"})
    assert "1: alpha" in full
    assert "2: beta" in full
    assert "3: gamma" in full
    assert "4: delta" in full

    sliced = tool.invoke({"path": "sample.txt", "start_line": 2, "end_line": 3})
    assert "2: beta" in sliced
    assert "3: gamma" in sliced
    assert "alpha" not in sliced
    assert "delta" not in sliced


def test_read_file_missing_file_returns_error(tmp_path: Path) -> None:
    """read_file reports a clear error for nonexistent files."""
    tool = make_read_file_tool(tmp_path)
    result = tool.invoke({"path": "does_not_exist.txt"})
    assert "error" in result.lower()


def test_edit_file_unique_single_replacement(tmp_path: Path) -> None:
    """edit_file replaces a unique occurrence while keeping surrounding content."""
    target = tmp_path / "code.py"
    target.write_text("x = 1\ny = 2\n", encoding="utf-8")
    tool = make_edit_file_tool(tmp_path)

    result = tool.invoke({"path": "code.py", "old_string": "y = 2", "new_string": "y = 42"})

    assert not result.startswith("Error:")
    assert target.read_text(encoding="utf-8") == "x = 1\ny = 42\n"


def test_edit_file_replace_all(tmp_path: Path) -> None:
    """edit_file replaces every match when replace_all=True."""
    target = tmp_path / "dup.txt"
    target.write_text("foo bar foo baz foo\n", encoding="utf-8")
    tool = make_edit_file_tool(tmp_path)

    result = tool.invoke(
        {
            "path": "dup.txt",
            "old_string": "foo",
            "new_string": "qux",
            "replace_all": True,
        }
    )

    assert not result.startswith("Error:")
    assert target.read_text(encoding="utf-8") == "qux bar qux baz qux\n"


def test_edit_file_error_cases(tmp_path: Path) -> None:
    """edit_file returns errors for missing file, empty, absent, or ambiguous text."""
    tool = make_edit_file_tool(tmp_path)

    missing = tool.invoke({"path": "missing.txt", "old_string": "a", "new_string": "b"})
    assert "error" in missing.lower()

    target = tmp_path / "multi.txt"
    target.write_text("dup one\ndup two\n", encoding="utf-8")

    empty_old = tool.invoke({"path": "multi.txt", "old_string": "", "new_string": "x"})
    assert "error" in empty_old.lower()

    not_found = tool.invoke({"path": "multi.txt", "old_string": "absent", "new_string": "x"})
    assert "error" in not_found.lower()

    ambiguous = tool.invoke({"path": "multi.txt", "old_string": "dup", "new_string": "single"})
    assert "error" in ambiguous.lower()
    assert target.read_text(encoding="utf-8") == "dup one\ndup two\n"


def test_list_dir_formats_dirs_and_skips_ignored(tmp_path: Path) -> None:
    """list_dir lists sorted entries with '/' for dirs and skips ignored folders."""
    (tmp_path / "src").mkdir()
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / ".venv").mkdir()

    tool = make_list_dir_tool(tmp_path)
    result = tool.invoke({"path": "."})
    lines = [line.strip() for line in result.splitlines() if line.strip()]

    assert "README.md" in lines
    assert "src/" in lines
    assert ".git/" not in lines
    assert ".git" not in lines
    assert "__pycache__/" not in lines
    assert "__pycache__" not in lines
    assert ".venv/" not in lines
    assert ".venv" not in lines
