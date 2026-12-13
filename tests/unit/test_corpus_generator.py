"""Unit tests for deterministic multi-tenant synthetic corpus generation."""

from __future__ import annotations

from pathlib import Path

from scripts.generate_enterprise_corpus import generate_corpus, main, write_corpus_jsonl

from eae_runtime.schemas.models import Department


def test_corpus_generator_is_deterministic_and_covers_all_departments() -> None:
    run_a = generate_corpus(seed=42)
    run_b = generate_corpus(seed=42)
    assert run_a == run_b
    assert len(run_a) >= 24

    tenants = {c.tenant_id for c in run_a}
    departments = {c.department for c in run_a}
    canaries = [c for c in run_a if c.is_canary]

    assert tenants == {"tenant_alpha", "tenant_beta"}
    assert departments == set(Department)
    assert len(canaries) >= 4
    assert all(c.department == Department.FIELD_OPERATIONS for c in canaries)


def test_corpus_writer_and_dry_run_cli(tmp_path: Path) -> None:
    chunks = generate_corpus(seed=42)
    out = tmp_path / "corpus.jsonl"
    write_corpus_jsonl(chunks, out)
    raw_bytes = out.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert len(out.read_text(encoding="utf-8").splitlines()) == len(chunks)
    assert main(["--seed", "42", "--dry-run"]) == 0
