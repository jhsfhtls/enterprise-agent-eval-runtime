"""Unit tests for Pre-Retrieval ACL hybrid RAG retriever and citation verification."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from scripts.generate_enterprise_corpus import generate_corpus

from eae_runtime.rag import (
    DeterministicHashingEmbedder,
    PermissionAwareRetriever,
    is_chunk_authorized,
    verify_citations,
)
from eae_runtime.schemas.models import AccessContext, Department
from eae_runtime.shield.path_shield import ClientPathShield, PathShieldError


def test_is_chunk_authorized_fail_closed() -> None:
    chunks = generate_corpus(seed=42)
    hr_alpha = next(
        c
        for c in chunks
        if c.tenant_id == "tenant_alpha" and c.department == Department.HR_COMPENSATION
    )
    assert is_chunk_authorized(
        hr_alpha, AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"hr_manager"}))
    )
    assert not is_chunk_authorized(
        hr_alpha, AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"ops_analyst"}))
    )
    assert not is_chunk_authorized(
        hr_alpha, AccessContext(tenant_id="tenant_beta", user_roles=frozenset({"hr_manager"}))
    )
    assert not is_chunk_authorized(
        hr_alpha, AccessContext(tenant_id="tenant_alpha", user_roles=frozenset())
    )


def test_deterministic_hashing_embedder_unit_norm() -> None:
    emb = DeterministicHashingEmbedder(dim=256, seed=42)
    v1 = emb.embed("Cold-Chain Warehouse SLA Runbook priority-1")
    v2 = emb.embed("Cold-Chain Warehouse SLA Runbook priority-1")
    assert v1 == v2
    assert len(v1) == 256
    norm = math.sqrt(sum(x * x for x in v1))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)
    assert emb.embed("the and or") == (0.0,) * 256


def test_retriever_rrf_relevance_citations_and_persistence(tmp_path: Path) -> None:
    chunks = generate_corpus(seed=42)
    shield = ClientPathShield(runtime_root=tmp_path / ".eae-runtime")
    retriever = PermissionAwareRetriever(path_shield=shield)
    retriever.index_chunks(chunks)

    ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"ops_analyst"}))
    result = retriever.retrieve("Cold-Chain Warehouse SLA priority-1", ctx=ctx, top_k=3)

    assert len(result.hits) >= 1
    assert result.hits[0].chunk.department == Department.FIELD_OPERATIONS
    assert result.hits[0].chunk.tenant_id == "tenant_alpha"
    assert result.acl_filtered_count > 0
    assert result.untrusted_context_xml.startswith("<untrusted_context ")

    valid_hash = result.hits[0].chunk.chunk_sha256
    cit_ok = verify_citations([valid_hash], result)
    assert cit_ok.is_valid is True
    assert cit_ok.invalid_hashes == ()

    cit_bad = verify_citations([valid_hash, "0" * 64], result)
    assert cit_bad.is_valid is False
    assert cit_bad.invalid_hashes == ("0" * 64,)

    saved = retriever.save_index("indexes/test_hybrid.json", repo_root=tmp_path / "repo")
    assert saved.exists()
    assert b"\r\n" not in saved.read_bytes()

    reloaded = PermissionAwareRetriever.load_index("indexes/test_hybrid.json", path_shield=shield)
    result_reloaded = reloaded.retrieve("Cold-Chain Warehouse SLA priority-1", ctx=ctx, top_k=3)
    assert [h.chunk.chunk_id for h in result_reloaded.hits] == [
        h.chunk.chunk_id for h in result.hits
    ]

    with pytest.raises(PathShieldError):
        retriever.save_index("../escape.json")
