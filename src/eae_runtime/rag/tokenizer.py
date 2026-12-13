"""Deterministic alphanumeric tokenizer for BM25 and hashing embeddings."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by",
        "for", "from", "in", "is", "of", "on", "or", "the", "to",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into deterministic lowercase terms excluding minimal stopwords."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]
