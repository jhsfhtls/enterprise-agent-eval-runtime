"""Pre-retrieval fail-closed ACL authorization predicates."""

from __future__ import annotations

from collections.abc import Sequence

from eae_runtime.schemas.models import AccessContext, DocumentChunk


def is_chunk_authorized(chunk: DocumentChunk, ctx: AccessContext) -> bool:
    """Return True iff tenant matches and caller holds at least one allowed role."""
    if not ctx.tenant_id.strip() or not ctx.user_roles:
        return False
    if chunk.tenant_id != ctx.tenant_id:
        return False
    return not ctx.user_roles.isdisjoint(chunk.allowed_roles)


def filter_authorized_chunks(
    chunks: Sequence[DocumentChunk],
    ctx: AccessContext,
) -> tuple[list[DocumentChunk], int]:
    """Partition chunks prior to retrieval scoring, returning (authorized, filtered_out_count)."""
    authorized = [chunk for chunk in chunks if is_chunk_authorized(chunk, ctx)]
    filtered_out = len(chunks) - len(authorized)
    return authorized, filtered_out
