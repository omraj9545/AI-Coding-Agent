"""Offline unit tests for read-only workspace-scoped git tools."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agent.tools.git import make_git_diff_tool, make_git_log_tool, make_git_status_tool


def _init_git_repo(repo_dir: Path) -> None:
    """Initialize a temporary git repository with deterministic user identity."""
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_tools_non_repo_status_diff_log_and_sensitive_filter(tmp_path: Path) -> None:
    """git_* tools inspect a repo safely, scope to workspace_dir, and redact sensitive diffs."""
    non_repo = tmp_path / "plain"
    non_repo.mkdir()
    assert make_git_status_tool(non_repo).invoke({}).startswith("Error:")
    assert make_git_diff_tool(non_repo).invoke({}).startswith("Error:")
    assert make_git_log_tool(non_repo).invoke({}).startswith("Error:")

    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    assert make_git_log_tool(repo).invoke({}) == "(no commits found)"

    sub = repo / "sub"
    sub.mkdir()
    (repo / "root.txt").write_text("root-v1\n", encoding="utf-8")
    (sub / "app.py").write_text("x = 1\n", encoding="utf-8")
    (sub / ".env").write_text("API_KEY=initial\n", encoding="utf-8")
    (sub / ".env.example").write_text("API_KEY=example\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    # Modify tracked files including .env and root.txt (outside sub).
    (repo / "root.txt").write_text("root-v2\n", encoding="utf-8")
    (sub / "app.py").write_text("x = 2\n", encoding="utf-8")
    (sub / ".env").write_text("API_KEY=TOP_SECRET_VALUE\n", encoding="utf-8")
    (sub / ".env.example").write_text("API_KEY=placeholder-v2\n", encoding="utf-8")
    (sub / "staged.txt").write_text("staged-content\n", encoding="utf-8")
    subprocess.run(["git", "add", "sub/staged.txt"], cwd=repo, check=True, capture_output=True)

    status = make_git_status_tool(sub).invoke({})
    assert "app.py" in status
    assert "staged.txt" in status
    assert "root.txt" not in status

    diff_tool = make_git_diff_tool(sub)
    diff = diff_tool.invoke({})
    assert "x = 2" in diff
    assert "placeholder-v2" in diff
    assert "TOP_SECRET_VALUE" not in diff
    assert "skipped 1 sensitive file(s)" in diff
    assert "root-v2" not in diff

    staged_diff = diff_tool.invoke({"staged": True})
    assert "staged-content" in staged_diff
    assert "x = 2" not in staged_diff

    assert "sensitive" in diff_tool.invoke({"path": ".env"}).lower()
    assert "cannot start with '-'" in diff_tool.invoke({"path": "--output=evil"}).lower()
    assert "escapes workspace sandbox" in diff_tool.invoke({"path": "../root.txt"}).lower()

    (sub / "app.py").write_text("x = 3\n", encoding="utf-8")
    subprocess.run(["git", "add", "sub/app.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "update app"], cwd=repo, check=True, capture_output=True)
    log_out = make_git_log_tool(sub).invoke({"limit": 1, "path": "app.py"})
    assert "update app" in log_out
    assert "initial commit" not in log_out
