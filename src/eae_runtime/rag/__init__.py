"""Pre-Retrieval ACL Hybrid RAG (BM25 + Vector RRF) with untrusted context envelopes."""

from eae_runtime.rag.acl import filter_authorized_chunks, is_chunk_authorized
from eae_runtime.rag.bm25 import BM25Index
from eae_runtime.rag.retriever import (
    CitationVerificationResult,
    PermissionAwareRetriever,
    RetrievalResult,
    RetrievedHit,
    verify_citations,
)
from eae_runtime.rag.tokenizer import tokenize
from eae_runtime.rag.vector import DeterministicHashingEmbedder, Embedder, VectorIndex

__all__ = [
    "BM25Index",
    "CitationVerificationResult",
    "DeterministicHashingEmbedder",
    "Embedder",
    "PermissionAwareRetriever",
    "RetrievalResult",
    "RetrievedHit",
    "VectorIndex",
    "filter_authorized_chunks",
    "is_chunk_authorized",
    "tokenize",
    "verify_citations",
]
