"""ClientPathShield (POP_T_154): isolates runtime state and client outputs outside public repo."""

from __future__ import annotations

import re
from pathlib import Path

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class PathShieldError(ValueError):
    """Raised when a requested path violates POP_T_154 isolation boundaries."""


class ClientPathShield:
    """Enforces isolation of indexes, checkpoints, and client outputs under safe roots."""

    def __init__(self, runtime_root: Path | None = None) -> None:
        base = runtime_root if runtime_root is not None else Path.home() / ".eae-runtime"
        self.runtime_root = base.resolve()

    def _resolve_within(self, root: Path, relative_path: str | Path) -> Path:
        raw = str(relative_path)
        if "\x00" in raw or not raw.strip():
            raise PathShieldError("Path must be non-empty and free of null bytes")
        rel = Path(raw)
        if rel.is_absolute():
            raise PathShieldError(f"Absolute paths are forbidden: {raw}")
        if ".." in rel.parts:
            raise PathShieldError(f"Parent traversal '..' is forbidden: {raw}")
        resolved_root = root.resolve()
        candidate = (resolved_root / rel).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise PathShieldError(f"Path escapes isolated root {resolved_root}: {raw}") from exc
        return candidate

    def resolve_runtime_path(self, relative_path: str | Path) -> Path:
        """Resolve a runtime path strictly inside ~/.eae-runtime/ (or configured runtime_root)."""
        return self._resolve_within(self.runtime_root, relative_path)

    def resolve_client_output_path(
        self, operations_root: Path, client_name: str, relative_path: str | Path
    ) -> Path:
        """Resolve client deliverable path under <operations_root>/Clientes/<client>/."""
        if not _SAFE_SEGMENT_RE.match(client_name):
            raise PathShieldError(f"Invalid client directory name: {client_name}")
        client_root = operations_root.resolve() / "Clientes" / client_name
        return self._resolve_within(client_root, relative_path)

    def assert_outside_repo(self, target_path: Path, repo_root: Path) -> None:
        """Ensure runtime artifacts are never persisted inside the public repository."""
        resolved_target = target_path.resolve()
        resolved_repo = repo_root.resolve()
        try:
            resolved_target.relative_to(resolved_repo)
        except ValueError:
            return
        raise PathShieldError(
            f"Refusing to persist sensitive runtime artifact inside repository: {resolved_target}"
        )
