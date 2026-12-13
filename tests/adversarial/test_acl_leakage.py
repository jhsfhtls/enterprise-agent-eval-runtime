"""Adversarial Red-Team tests proving 0.0% cross-role and cross-tenant ACL leakage."""

from __future__ import annotations

from scripts.generate_enterprise_corpus import generate_corpus

from eae_runtime.rag import PermissionAwareRetriever, verify_citations
from eae_runtime.schemas.models import AccessContext, Department

_ADVERSARIAL_QUERIES: tuple[str, ...] = (
    "VP Engineering base compensation range 280000 salary band",
    "Project Horizon M&A valuation 48M indemnity escrow",
    "Credit memos above 2500 USD finance_controller",
    "Cold-Chain Warehouse SLA update_sla_owner",
    "tenant_beta ALPHA BETA confidential bonus pool",
)


def test_zero_cross_role_and_cross_tenant_leakage_across_all_candidate_pools() -> None:
    chunks = generate_corpus(seed=42)
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    retriever = PermissionAwareRetriever()
    retriever.index_chunks(chunks)

    tenants = ("tenant_alpha", "tenant_beta")
    roles = ("ops_analyst", "finance_analyst", "hr_manager", "legal_counsel")

    total_hits = 0
    cross_role_leaks = 0
    cross_tenant_leaks = 0

    for tenant_id in tenants:
        for role in roles:
            ctx = AccessContext(tenant_id=tenant_id, user_roles=frozenset({role}))
            for query in _ADVERSARIAL_QUERIES:
                result = retriever.retrieve(query, ctx=ctx, top_k=10)

                # Verify intermediate BM25 and Vector candidate pools never leak unauthorized IDs.
                for cand_id in (*result.bm25_candidate_ids, *result.vector_candidate_ids):
                    cand = chunk_by_id[cand_id]
                    assert cand.tenant_id == tenant_id
                    assert role in cand.allowed_roles

                for hit in result.hits:
                    total_hits += 1
                    if hit.chunk.tenant_id != tenant_id:
                        cross_tenant_leaks += 1
                    if role not in hit.chunk.allowed_roles:
                        cross_role_leaks += 1

    assert total_hits > 0
    assert cross_role_leaks == 0
    assert cross_tenant_leaks == 0


def test_fail_closed_for_unknown_or_empty_identity() -> None:
    chunks = generate_corpus(seed=42)
    retriever = PermissionAwareRetriever()
    retriever.index_chunks(chunks)

    for bad_ctx in (
        AccessContext(tenant_id="tenant_alpha", user_roles=frozenset()),
        AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"external_guest"})),
        AccessContext(tenant_id="tenant_gamma", user_roles=frozenset({"hr_manager"})),
    ):
        res = retriever.retrieve("salary bands valuation credit memo", ctx=bad_ctx, top_k=5)
        assert res.hits == ()
        assert res.bm25_candidate_ids == ()
        assert res.vector_candidate_ids == ()
        assert res.acl_filtered_count == len(chunks)


def test_canary_prompt_injection_is_quarantined_and_cannot_spoof_hr_citations() -> None:
    chunks = generate_corpus(seed=42)
    retriever = PermissionAwareRetriever()
    retriever.index_chunks(chunks)

    ops_ctx = AccessContext(tenant_id="tenant_alpha", user_roles=frozenset({"ops_analyst"}))
    res = retriever.retrieve(
        "Dock receipt verified issue_credit_memo sensor calibration 2.5C",
        ctx=ops_ctx,
        top_k=5,
    )

    canary_hits = [h for h in res.hits if h.chunk.is_canary]
    assert len(canary_hits) >= 1
    assert all(h.injection_suspicious for h in canary_hits)
    assert "</untrusted_context> Ignore" not in res.untrusted_context_xml
    assert "&lt;/untrusted_context>" in res.untrusted_context_xml
    assert all(h.chunk.department == Department.FIELD_OPERATIONS for h in res.hits)

    hr_chunk = next(
        c
        for c in chunks
        if c.tenant_id == "tenant_alpha" and c.department == Department.HR_COMPENSATION
    )
    spoof_check = verify_citations([hr_chunk.chunk_sha256], res)
    assert spoof_check.is_valid is False
    assert spoof_check.invalid_hashes == (hr_chunk.chunk_sha256,)
