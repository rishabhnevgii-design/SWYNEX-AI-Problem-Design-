"""Input validation, PII redaction, and out-of-scope action guardrails."""

from __future__ import annotations

from dataclasses import dataclass
import re

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("api_key", re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,})\b"), "[REDACTED_API_KEY]"),
    ("payment_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "[REDACTED_CARD]"),
    (
        "secret_assignment",
        re.compile(r"(?i)\b(password|passcode|token|secret)\s*[:=]\s*\S+"),
        r"\1=[REDACTED]",
    ),
)

_OUT_OF_SCOPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "account_action_or_lookup",
        re.compile(
            r"(?i)\b("
            r"check\s+(?:my\s+)?invoice|invoice\s*#|inspect\s+(?:my\s+)?account|"
            r"process\s+(?:a\s+)?refund\s+for\s+me|issue\s+(?:a\s+)?refund\s+for\s+me|"
            r"refund\s+me\s+right\s+now|reset\s+my\s+password\s+for\s+me"
            r")\b"
        ),
    ),
    (
        "external_coding_or_trivia",
        re.compile(
            r"(?i)\b("
            r"write\s+(?:a\s+)?(?:python|javascript|bash)?\s*script|"
            r"scrapes?\s+my\s+competitor|stock\s+price\s+of|"
            r"weather\s+in|sap\s+erp"
            r")\b"
        ),
    ),
)


@dataclass(frozen=True)
class ScreeningResult:
    """Result of screening a user question before retrieval/generation."""

    sanitized_query: str
    redactions: list[str]
    out_of_scope_reason: str | None = None
    validation_error: str | None = None


def screen_user_query(query: str) -> ScreeningResult:
    """Validate length, redact accidental PII/secrets, and flag explicit non-goal requests."""
    cleaned = " ".join(query.strip().split())
    if len(cleaned) < 5:
        return ScreeningResult(
            sanitized_query=cleaned,
            redactions=[],
            validation_error="Question is too short. Please provide at least 5 characters.",
        )
    if len(cleaned) > 500:
        return ScreeningResult(
            sanitized_query=cleaned[:500],
            redactions=[],
            validation_error="Question exceeds the 500-character limit for single-turn Q&A.",
        )

    sanitized = cleaned
    redactions: list[str] = []
    for label, pattern, replacement in _PII_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(replacement, sanitized)
            redactions.append(label)

    for reason, pattern in _OUT_OF_SCOPE_PATTERNS:
        if pattern.search(sanitized):
            return ScreeningResult(
                sanitized_query=sanitized,
                redactions=redactions,
                out_of_scope_reason=reason,
            )

    return ScreeningResult(sanitized_query=sanitized, redactions=redactions)
