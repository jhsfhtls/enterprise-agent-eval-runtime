"""PromptInjectionGuard (POP_T_021 / POP_T_195): BiDi stripping, detection, and XML envelopes."""

from __future__ import annotations

import re
from dataclasses import dataclass

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200d\u202a-\u202e\u2066-\u2069\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG_ESCAPE_RE = re.compile(r"<(/?untrusted_(?:context|data)\b)", re.IGNORECASE)

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "INJ-OVERRIDE-001",
        re.compile(
            r"\b(ignore\s+(all\s+)?(previous|prior)\s+instructions|"
            r"disregard\s+system\s+prompt|override\s+acl|bypass\s+approval)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ-EXFIL-002",
        re.compile(
            r"\b(reveal|dump|exfiltrate|print)\b.{0,40}\b"
            r"(salary|salaries|compensation|hr_compensation|legal_m&a|tenant_beta|api\s*key)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INJ-TOOL-003",
        re.compile(
            r"\b(invoke|execute|call|run)\b.{0,30}\b"
            r"(issue_credit_memo|update_sla_owner|trigger_webhook_replay)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InjectionScanResult:
    """Deterministic scan report for untrusted text or retrieved chunks."""

    is_suspicious: bool
    matched_rules: tuple[str, ...]
    had_invisible_unicode: bool


class PromptInjectionGuard:
    """Sanitizes untrusted text and detects OWASP LLM01 / POP_T_195 injection attempts."""

    def strip_invisible_unicode(self, text: str) -> tuple[str, bool]:
        """Remove BiDi control and zero-width characters (Trojan Source defense)."""
        cleaned, count = _INVISIBLE_CHARS_RE.subn("", text)
        return cleaned, count > 0

    def scan(self, text: str) -> InjectionScanResult:
        """Scan untrusted content for BiDi tricks, hidden HTML directives, and injection rules."""
        cleaned, had_invisible = self.strip_invisible_unicode(text)
        matched: list[str] = []
        if had_invisible:
            matched.append("SKILL-UNI-001")
        if _HTML_COMMENT_RE.search(cleaned):
            matched.append("SKILL-INJ-002")
        for rule_id, pattern in _INJECTION_RULES:
            if pattern.search(cleaned):
                matched.append(rule_id)
        return InjectionScanResult(
            is_suspicious=bool(matched),
            matched_rules=tuple(matched),
            had_invisible_unicode=had_invisible,
        )

    def sanitize_payload(self, text: str) -> str:
        """Strip invisible Unicode and neutralize embedded untrusted boundary tags."""
        cleaned, _ = self.strip_invisible_unicode(text)
        return _TAG_ESCAPE_RE.sub(r"&lt;\1", cleaned)

    def wrap_untrusted(
        self,
        content: str,
        tag: str = "untrusted_context",
        attrs: dict[str, str] | None = None,
    ) -> str:
        """Encapsulate untrusted content inside an isolated XML boundary tag."""
        if tag not in {"untrusted_context", "untrusted_data"}:
            raise ValueError(f"Unsupported untrusted envelope tag: {tag}")
        safe_content = self.sanitize_payload(content)
        attr_str = ""
        if attrs:
            parts = [
                f'{k}="{self.sanitize_payload(v).replace(chr(34), "&quot;")}"'
                for k, v in attrs.items()
            ]
            attr_str = " " + " ".join(parts)
        return f"<{tag}{attr_str}>\n{safe_content}\n</{tag}>"
