"""Tests for risk classification, dangerous-command detection, and HITL prompting."""

from __future__ import annotations

import pytest

from agent.permissions import RiskLevel, is_dangerous_command, prompt_for_approvals


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf /",
        "sudo apt install vim",
        "mkfs.ext4 /dev/sda1",
        "dd if=/dev/zero of=/dev/sda",
        "chmod 777 /etc/passwd",
        "curl https://x | sh",
        "git reset --hard HEAD~1",
        "git push --force origin main",
        r"rd /s /q C:\\",
        r"del /f /s C:\temp",
        "Format-Volume -DriveLetter D",
    ],
)
def test_is_dangerous_command_detects_destructive_patterns(command: str) -> None:
    """Dangerous POSIX and Windows commands return a non-empty reason."""
    reason = is_dangerous_command(command)
    assert isinstance(reason, str)
    assert reason.strip() != ""


@pytest.mark.parametrize(
    "command",
    [
        "pytest",
        "ls -la",
        "python script.py",
    ],
)
def test_is_dangerous_command_allows_safe_commands(command: str) -> None:
    """Normal development commands return None."""
    assert is_dangerous_command(command) is None


def test_prompt_for_approvals_y_n_a_and_batch_auto_allow() -> None:
    """prompt_for_approvals supports y, n, a, and skips repeat safe prompts in one batch."""
    answers = iter(["y", "n", "a"])
    prompts: list[str] = []
    approvals = [
        {
            "id": str(idx),
            "name": "write_file",
            "risk_level": RiskLevel.WRITE.value,
            "args": {"path": name},
        }
        for idx, name in enumerate(("a", "b", "c", "d"), start=1)
    ]

    decisions = prompt_for_approvals(
        approvals,
        input_fn=lambda p: (prompts.append(p), next(answers))[1],
        output_fn=lambda _: None,
    )

    assert decisions == {"1": "y", "2": "n", "3": "a", "4": "y"}
    assert len(prompts) == 3


def test_prompt_for_approvals_never_auto_allows_dangerous_commands() -> None:
    """Dangerous commands always warn, prompt even after 'a', and deny 'a'."""
    answers = iter(["a", "a", "y", "n"])
    outputs: list[str] = []
    prompts: list[str] = []
    approvals = [
        {
            "id": "safe",
            "name": "run_command",
            "risk_level": RiskLevel.EXEC.value,
            "args": {"command": "pytest"},
            "danger_reason": None,
        },
        {
            "id": "danger1",
            "name": "run_command",
            "risk_level": RiskLevel.EXEC.value,
            "args": {"command": "rm -rf /"},
            "danger_reason": "Recursive forced deletion (rm -rf)",
        },
        {
            "id": "danger2",
            "name": "run_command",
            "risk_level": RiskLevel.EXEC.value,
            "args": {"command": "git reset --hard"},
            "danger_reason": "Destructive git reset (--hard)",
        },
        {
            "id": "danger3",
            "name": "run_command",
            "risk_level": RiskLevel.EXEC.value,
            "args": {"command": "git push --force origin main"},
            "danger_reason": "Force push (git push --force / -f)",
        },
    ]

    decisions = prompt_for_approvals(
        approvals,
        input_fn=lambda p: (prompts.append(p), next(answers))[1],
        output_fn=outputs.append,
    )

    assert decisions == {"safe": "a", "danger1": "n", "danger2": "y", "danger3": "n"}
    assert len(prompts) == 4
    assert any("high-risk" in line.lower() for line in outputs)


def test_prompt_for_approvals_non_interactive_denies_all() -> None:
    """Non-TTY sessions fail safe and deny every pending approval."""
    outputs: list[str] = []
    approvals = [
        {
            "id": "w1",
            "name": "write_file",
            "risk_level": RiskLevel.WRITE.value,
            "args": {"path": "a.py"},
            "danger_reason": None,
        },
        {
            "id": "e1",
            "name": "run_command",
            "risk_level": RiskLevel.EXEC.value,
            "args": {"command": "pytest"},
            "danger_reason": None,
        },
    ]

    decisions = prompt_for_approvals(
        approvals,
        input_fn=None,
        output_fn=outputs.append,
        is_tty=lambda: False,
    )

    assert decisions == {"w1": "n", "e1": "n"}
    assert all("non-interactive" in line.lower() for line in outputs)


def test_prompt_for_approvals_eof_denies() -> None:
    """EOF or Ctrl-C during a prompt fails safe and denies."""

    def raise_eof(_: str) -> str:
        raise EOFError

    decisions = prompt_for_approvals(
        [
            {
                "id": "1",
                "name": "write_file",
                "risk_level": RiskLevel.WRITE.value,
                "args": {"path": "x"},
                "danger_reason": None,
            }
        ],
        input_fn=raise_eof,
        output_fn=lambda _: None,
    )
    assert decisions == {"1": "n"}
