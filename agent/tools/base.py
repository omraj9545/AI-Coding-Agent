"""Shared workspace sandboxing and output truncation helpers."""

from __future__ import annotations

from pathlib import Path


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
