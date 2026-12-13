"""Deterministic offline vector embedder and ACL pre-filtered dense index."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Protocol

from eae_runtime.rag.acl import filter_authorized_chunks
from eae_runtime.rag.tokenizer import tokenize
from eae_runtime.schemas.models import AccessContext, DocumentChunk


class Embedder(Protocol):
    """Protocol for pluggable text embedders."""

    def embed(self, text: str) -> tuple[float, ...]:
        """Return an L2-normalized embedding vector for text."""


class DeterministicHashingEmbedder:
    """BLAKE2b signed feature-hashing embedder over unigrams and bigrams (zero network)."""

    def __init__(self, dim: int = 256, seed: int = 42) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.seed = seed
        self._seed_bytes = str(seed).encode("utf-8")

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(
            feature.encode("utf-8"),
            digest_size=8,
            person=self._seed_bytes[:16],
        ).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return bucket, sign

    def embed(self, text: str) -> tuple[float, ...]:
        """Compute deterministic L2-normalized embedding for text."""
        tokens = tokenize(text)
        if not tokens:
            return (0.0,) * self.dim

        vec = [0.0] * self.dim
        features = list(tokens)
        features.extend(f"{tokens[i]}__{tokens[i + 1]}" for i in range(len(tokens) - 1))

        for feat in features:
            bucket, sign = self._hash_feature(feat)
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return (0.0,) * self.dim
        return tuple(v / norm for v in vec)


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class VectorIndex:
    """Dense vector index enforcing pre-retrieval ACL filtering before similarity scoring."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = (
            embedder if embedder is not None else DeterministicHashingEmbedder()
        )
        self._chunks: list[DocumentChunk] = []
        self._vectors: dict[str, tuple[float, ...]] = {}

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Embed and store document chunks."""
        self._chunks = list(chunks)
        self._vectors = {
            chunk.chunk_id: self.embedder.embed(f"{chunk.title} {chunk.content}")
            for chunk in self._chunks
        }

    def search(
        self,
        query: str,
        ctx: AccessContext,
        top_k: int = 10,
    ) -> tuple[list[tuple[DocumentChunk, float]], int]:
        """Score strictly pre-filtered authorized chunks by cosine similarity."""
        authorized, filtered_out = filter_authorized_chunks(self._chunks, ctx)
        if not authorized or top_k <= 0:
            return [], filtered_out

        query_vec = self.embedder.embed(query)
        scored: list[tuple[DocumentChunk, float]] = []
        for chunk in authorized:
            sim = _dot(query_vec, self._vectors[chunk.chunk_id])
            scored.append((chunk, sim))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k], filtered_out
