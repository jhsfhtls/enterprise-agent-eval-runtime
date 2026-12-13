"""PermissionAwareRetriever: pre-retrieval ACL hybrid BM25+Vector RRF and citation verifier."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from eae_runtime.rag.bm25 import BM25Index
from eae_runtime.rag.vector import Embedder, VectorIndex
from eae_runtime.schemas.models import AccessContext, DocumentChunk
from eae_runtime.shield.injection_guard import PromptInjectionGuard
from eae_runtime.shield.path_shield import ClientPathShield


class RetrievedHit(BaseModel):
    """Single authorized retrieval hit with RRF score and untrusted XML envelope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk: DocumentChunk
    rrf_score: float = Field(ge=0.0)
    bm25_rank: int | None = Field(default=None, ge=1)
    vector_rank: int | None = Field(default=None, ge=1)
    wrapped_xml: str
    injection_suspicious: bool


class RetrievalResult(BaseModel):
    """Auditable retrieval output including intermediate pre-filtered candidate IDs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str
    tenant_id: str
    hits: tuple[RetrievedHit, ...]
    bm25_candidate_ids: tuple[str, ...]
    vector_candidate_ids: tuple[str, ...]
    acl_filtered_count: int = Field(ge=0)
    untrusted_context_xml: str


class CitationVerificationResult(BaseModel):
    """Result of verifying cited chunk SHA-256 digests against authorized retrieval hits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_valid: bool
    cited_hashes: tuple[str, ...]
    authorized_hashes: tuple[str, ...]
    invalid_hashes: tuple[str, ...]


def verify_citations(
    cited_hashes: Sequence[str],
    result: RetrievalResult,
) -> CitationVerificationResult:
    """Ensure every cited chunk_sha256 exists inside the authorized RetrievalResult hits."""
    authorized = {hit.chunk.chunk_sha256 for hit in result.hits}
    invalid = tuple(h for h in cited_hashes if h not in authorized)
    return CitationVerificationResult(
        is_valid=len(invalid) == 0,
        cited_hashes=tuple(cited_hashes),
        authorized_hashes=tuple(sorted(authorized)),
        invalid_hashes=invalid,
    )


class PermissionAwareRetriever:
    """Hybrid BM25 + Vector RRF retriever enforcing pre-retrieval ACL and untrusted envelopes."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        path_shield: ClientPathShield | None = None,
        injection_guard: PromptInjectionGuard | None = None,
    ) -> None:
        self._chunks: list[DocumentChunk] = []
        self._bm25 = BM25Index()
        self._vector = VectorIndex(embedder=embedder)
        self._path_shield = path_shield if path_shield is not None else ClientPathShield()
        self._guard = injection_guard if injection_guard is not None else PromptInjectionGuard()

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Index document chunks into both BM25 and Vector engines."""
        self._chunks = list(chunks)
        self._bm25.add_chunks(self._chunks)
        self._vector.add_chunks(self._chunks)

    def retrieve(
        self,
        query: str,
        ctx: AccessContext,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> RetrievalResult:
        """Retrieve authorized hits via RRF over pre-filtered BM25 and Vector candidates."""
        if not ctx.tenant_id.strip() or not ctx.user_roles or top_k <= 0:
            return RetrievalResult(
                query=query,
                tenant_id=ctx.tenant_id,
                hits=(),
                bm25_candidate_ids=(),
                vector_candidate_ids=(),
                acl_filtered_count=len(self._chunks),
                untrusted_context_xml="",
            )

        pool_k = max(top_k * 2, 10)
        bm25_hits, bm25_filtered = self._bm25.search(query, ctx, top_k=pool_k)
        vector_hits, vector_filtered = self._vector.search(query, ctx, top_k=pool_k)
        acl_filtered_count = max(bm25_filtered, vector_filtered)

        bm25_ranks: dict[str, int] = {
            chunk.chunk_id: idx for idx, (chunk, _) in enumerate(bm25_hits, start=1)
        }
        vector_ranks: dict[str, int] = {
            chunk.chunk_id: idx for idx, (chunk, _) in enumerate(vector_hits, start=1)
        }
        by_id: dict[str, DocumentChunk] = {chunk.chunk_id: chunk for chunk, _ in bm25_hits}
        by_id.update({chunk.chunk_id: chunk for chunk, _ in vector_hits})

        fused: list[tuple[str, float]] = []
        for chunk_id in by_id:
            score = 0.0
            if chunk_id in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[chunk_id])
            if chunk_id in vector_ranks:
                score += 1.0 / (rrf_k + vector_ranks[chunk_id])
            fused.append((chunk_id, score))

        fused.sort(key=lambda item: (-item[1], item[0]))
        selected = fused[:top_k]

        hits: list[RetrievedHit] = []
        for chunk_id, score in selected:
            chunk = by_id[chunk_id]
            scan = self._guard.scan(chunk.content)
            wrapped = self._guard.wrap_untrusted(
                chunk.content,
                tag="untrusted_context",
                attrs={
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "chunk_sha256": chunk.chunk_sha256,
                },
            )
            hits.append(
                RetrievedHit(
                    chunk=chunk,
                    rrf_score=score,
                    bm25_rank=bm25_ranks.get(chunk_id),
                    vector_rank=vector_ranks.get(chunk_id),
                    wrapped_xml=wrapped,
                    injection_suspicious=scan.is_suspicious,
                )
            )

        return RetrievalResult(
            query=query,
            tenant_id=ctx.tenant_id,
            hits=tuple(hits),
            bm25_candidate_ids=tuple(bm25_ranks.keys()),
            vector_candidate_ids=tuple(vector_ranks.keys()),
            acl_filtered_count=acl_filtered_count,
            untrusted_context_xml="\n".join(hit.wrapped_xml for hit in hits),
        )

    def save_index(
        self,
        relative_path: str = "indexes/hybrid_index.json",
        repo_root: Path | None = None,
    ) -> Path:
        """Persist indexed chunks as UTF-8 LF JSON via ClientPathShield."""
        target = self._path_shield.resolve_runtime_path(relative_path)
        if repo_root is not None:
            self._path_shield.assert_outside_repo(target, repo_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump(mode="json") for chunk in self._chunks]
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        return target

    @classmethod
    def load_index(
        cls,
        relative_path: str = "indexes/hybrid_index.json",
        embedder: Embedder | None = None,
        path_shield: ClientPathShield | None = None,
        injection_guard: PromptInjectionGuard | None = None,
    ) -> PermissionAwareRetriever:
        """Load chunks from isolated runtime storage and rebuild hybrid indexes."""
        shield = path_shield if path_shield is not None else ClientPathShield()
        target = shield.resolve_runtime_path(relative_path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        chunks = [DocumentChunk.model_validate(item) for item in raw]
        retriever = cls(embedder=embedder, path_shield=shield, injection_guard=injection_guard)
        retriever.index_chunks(chunks)
        return retriever
