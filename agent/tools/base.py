"""Shared workspace sandboxing and output truncation helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path

MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB guard before reading files into memory
DEFAULT_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules"})


class SandboxError(ValueError):
    """Raised when a path escapes the workspace sandbox or targets a sensitive file."""


_SENSITIVE_FILENAMES = frozenset({".env", "id_rsa", "id_ed25519"})
_SENSITIVE_SUFFIXES = (".pem", ".key")
_ALLOWED_ENV_NAMES = frozenset({".env.example"})


def is_sensitive_path(relative_path: Path) -> bool:
    """Return True if any path segment matches the sensitive-file denylist."""
    for part in relative_path.parts:
        name = part.lower().rstrip(" .")
        if name in _ALLOWED_ENV_NAMES:
            continue
        if name in _SENSITIVE_FILENAMES:
            return True
        if name.startswith(".env."):
            return True
        if name.endswith(_SENSITIVE_SUFFIXES):
            return True
    return False


def resolve_safe_path(
    workspace: Path,
    raw_path: str,
    *,
    allow_sensitive: bool = False,
) -> Path:
    """Resolve ``raw_path`` inside ``workspace`` or raise ``SandboxError``."""
    if "\x00" in raw_path:
        raise SandboxError("Invalid path: contains null byte.")

    workspace_root = workspace.resolve()
    candidate = Path(raw_path)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (workspace_root / candidate).resolve()
    )

    if not resolved.is_relative_to(workspace_root):
        raise SandboxError(f"Path escapes workspace sandbox: {raw_path}")

    rel_path = resolved.relative_to(workspace_root)
    if not allow_sensitive and is_sensitive_path(rel_path):
        raise SandboxError(f"Access denied to sensitive file: {raw_path}")

    return resolved


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate ``text`` to at most ``max_chars``, keeping 75% head and 25% tail."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""

    # Reserve room for the worst-case marker length so total output never exceeds max_chars.
    max_marker_len = len(f"\n[... truncated {len(text)} chars ...]\n")
    available = max_chars - max_marker_len
    if available <= 0:
        return text[:max_chars]

    head_len = int(available * 0.75)
    tail_len = available - head_len
    omitted = len(text) - head_len - tail_len
    marker = f"\n[... truncated {omitted} chars ...]\n"
    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{head}{marker}{tail}"


def _strip_dot_slash(raw: str) -> str:
    value = raw.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a POSIX-style glob pattern (supporting ``**``) into a compiled regex."""
    parts: list[str] = ["\\A"]
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in {"!", "^"}:
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                parts.append("\\[")
                i += 1
            else:
                stuff = pattern[i + 1 : j].replace("\\", "\\\\")
                if stuff.startswith("!"):
                    stuff = "^" + stuff[1:]
                elif stuff.startswith("^"):
                    stuff = "\\" + stuff
                parts.append(f"[{stuff}]")
                i = j + 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("\\Z")
    flags = re.IGNORECASE if os.name == "nt" else 0
    return re.compile("".join(parts), flags)


def matches_glob(rel_posix: str, pattern: str) -> bool:
    """Match a relative POSIX path against a glob pattern on Python 3.11+."""
    norm_path = _strip_dot_slash(rel_posix)
    norm_pattern = _strip_dot_slash(pattern)
    if not norm_pattern:
        return False
    target = norm_path if "/" in norm_pattern else norm_path.rsplit("/", 1)[-1]
    return _glob_to_regex(norm_pattern).match(target) is not None
