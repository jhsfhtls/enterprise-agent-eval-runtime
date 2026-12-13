"""Pointer-over-Copy memory compactor (POP_T_191) for sublinear long-horizon contexts."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from eae_runtime.shield.path_shield import ClientPathShield

_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ArtifactPointer(BaseModel):
    """Compact immutable pointer referencing an offloaded artifact under ~/.eae-runtime/."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    handle: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    byte_size: int = Field(ge=0)
    source_tool: str = Field(min_length=1)
    preview: str


class PointerMemoryCompactor:
    """Offloads verbose tool outputs to disk artifacts and keeps working memory compact."""

    def __init__(
        self,
        path_shield: ClientPathShield | None = None,
        inline_char_threshold: int = 240,
        max_recent_entries: int = 4,
    ) -> None:
        if inline_char_threshold <= 0 or max_recent_entries <= 0:
            raise ValueError("inline_char_threshold and max_recent_entries must be positive")
        self._shield = path_shield if path_shield is not None else ClientPathShield()
        self.inline_char_threshold = inline_char_threshold
        self.max_recent_entries = max_recent_entries

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Deterministic token estimator (~4 chars/token)."""
        if not text:
            return 0
        return max(1, len(text) // 4)

    def store_or_inline(
        self,
        session_id: str,
        source_tool: str,
        payload: str,
    ) -> tuple[str, ArtifactPointer | None]:
        """Inline small payloads; offload large ones to isolated artifact files."""
        if len(payload) <= self.inline_char_threshold:
            return payload, None

        safe_session = _SAFE_SESSION_RE.sub("_", session_id).strip("_") or "session"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        handle = f"{source_tool}_{digest[:12]}"
        target = self._shield.resolve_runtime_path(f"artifacts/{safe_session}/{handle}.txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8", newline="\n")

        preview = payload[:100].replace("\n", " ")
        pointer = ArtifactPointer(
            handle=handle,
            sha256=digest,
            byte_size=len(payload.encode("utf-8")),
            source_tool=source_tool,
            preview=preview,
        )
        summary = f"[ARTIFACT handle={handle} sha256={digest[:16]} bytes={pointer.byte_size}]"
        return summary, pointer

    def compact_working_memory(
        self,
        entries: Sequence[str],
        pointers: Sequence[ArtifactPointer],
    ) -> str:
        """Keep recent entries plus deduplicated artifact pointers for sublinear growth."""
        recent = list(entries[-self.max_recent_entries :])
        seen: dict[str, ArtifactPointer] = {}
        for ptr in pointers:
            seen[ptr.handle] = ptr

        sections: list[str] = []
        if seen:
            ptr_lines = [
                f"- {p.handle} (tool={p.source_tool}, sha256={p.sha256[:16]}, bytes={p.byte_size})"
                for p in seen.values()
            ]
            sections.append("ARTIFACT_POINTERS:\n" + "\n".join(ptr_lines))
        if recent:
            sections.append("RECENT_TURNS:\n" + "\n".join(recent))
        return "\n\n".join(sections)
