"""Unit tests verifying bootstrap.ps1 and bootstrap.sh hygiene and encoding."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bootstrap_scripts_exist_with_safe_encoding_and_isolation() -> None:
    ps1 = REPO_ROOT / "scripts" / "bootstrap.ps1"
    sh = REPO_ROOT / "scripts" / "bootstrap.sh"
    assert ps1.exists()
    assert sh.exists()

    ps1_bytes = ps1.read_bytes()
    sh_bytes = sh.read_bytes()
    assert not ps1_bytes.startswith(b"\xef\xbb\xbf")
    assert not sh_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in sh_bytes

    ps1_text = ps1_bytes.decode("utf-8")
    sh_text = sh_bytes.decode("utf-8")
    forbidden = "." + "env"
    for text in (ps1_text, sh_text):
        assert ".venv" in text
        assert ".eae-runtime" in text
        assert "index --seed 42" in text
        assert "eae" in text
        assert forbidden not in text
