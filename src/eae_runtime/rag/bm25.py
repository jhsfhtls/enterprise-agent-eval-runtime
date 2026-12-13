"""Pure-Python BM25Okapi lexical retriever with mandatory pre-retrieval ACL filtering."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from eae_runtime.rag.acl import filter_authorized_chunks
from eae_runtime.rag.tokenizer import tokenize
from eae_runtime.schemas.models import AccessContext, DocumentChunk


class BM25Index:
    """Lexical BM25 index that filters unauthorized chunks before computing IDF or scores."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[DocumentChunk] = []
        self._doc_tokens: dict[str, list[str]] = {}

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Index document chunks (replacing any previous index contents)."""
        self._chunks = list(chunks)
        self._doc_tokens = {
            chunk.chunk_id: tokenize(f"{chunk.title} {chunk.content}") for chunk in self._chunks
        }

    def search(
        self,
        query: str,
        ctx: AccessContext,
        top_k: int = 10,
    ) -> tuple[list[tuple[DocumentChunk, float]], int]:
        """Search authorized chunks using BM25 after pre-filtering by AccessContext."""
        authorized, filtered_out = filter_authorized_chunks(self._chunks, ctx)
        if not authorized or top_k <= 0:
            return [], filtered_out

        query_terms = tokenize(query)
        if not query_terms:
            return [], filtered_out

        # Compute corpus stats strictly over the authorized subset (zero leakage in IDF).
        n_docs = len(authorized)
        term_freqs: list[Counter[str]] = []
        doc_lens: list[int] = []
        df_counts: Counter[str] = Counter()

        for chunk in authorized:
            tokens = self._doc_tokens.get(chunk.chunk_id, [])
            tf = Counter(tokens)
            term_freqs.append(tf)
            doc_lens.append(len(tokens))
            for unique_term in tf:
                df_counts[unique_term] += 1

        avg_dl = sum(doc_lens) / n_docs if n_docs > 0 else 0.0
        scored: list[tuple[DocumentChunk, float]] = []

        for chunk, tf, dl in zip(authorized, term_freqs, doc_lens, strict=True):
            score = 0.0
            norm = 1.0 - self.b + self.b * (dl / avg_dl) if avg_dl > 0.0 else 1.0
            for q_term in query_terms:
                freq = tf.get(q_term, 0)
                if freq == 0:
                    continue
                df = df_counts.get(q_term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * norm
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((chunk, score))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k], filtered_out
