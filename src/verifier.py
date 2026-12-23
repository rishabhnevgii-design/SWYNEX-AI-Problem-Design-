"""Citation verification and confidence calibration for CloudDesk Q&A answers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

from .retriever import PolicyDocument, RetrievedDoc, tokenize

_KB_TAG_RE = re.compile(r"\[KB-\d+\]")
_NUMBER_RE = re.compile(r"\$?\d+(?:\.\d+)?%?")


@dataclass(frozen=True)
class VerificationResult:
    """Audit result verifying answer claims and calibrating confidence."""

    verified: bool
    confidence: float
    confidence_tier: str  # "high" | "medium" | "low"
    grounding_overlap: float
    ungrounded_numbers: list[str]
    issues: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize VerificationResult into a JSON-compatible dictionary."""
        return asdict(self)


def _normalize_number(raw: str) -> str:
    """Normalize numeric tokens like '$15' or '14.0' for comparison."""
    cleaned = raw.strip().lower()
    return cleaned.lstrip("$")


def verify_and_calibrate(
    status: str,
    answer: str,
    cited_doc_ids: list[str],
    retrieved_docs: list[RetrievedDoc],
    doc_by_id: dict[str, PolicyDocument],
) -> VerificationResult:
    """Verify answer grounding against cited KB articles and calibrate confidence."""
    top_score = retrieved_docs[0].score if retrieved_docs else 0.0
    second_score = retrieved_docs[1].score if len(retrieved_docs) > 1 else 0.0
    margin = max(0.0, top_score - second_score)

    if status != "answered":
        conf = round(max(0.0, min(1.0, 1.0 - top_score)) if status == "escalate" else 0.0, 3)
        return VerificationResult(
            verified=True,
            confidence=conf,
            confidence_tier="high" if conf >= 0.75 else ("medium" if conf >= 0.45 else "low"),
            grounding_overlap=1.0 if status == "escalate" else 0.0,
            ungrounded_numbers=[],
            issues=[],
        )

    valid_docs = [doc_by_id[doc_id] for doc_id in cited_doc_ids if doc_id in doc_by_id]
    if not valid_docs:
        return VerificationResult(
            verified=False,
            confidence=0.1,
            confidence_tier="low",
            grounding_overlap=0.0,
            ungrounded_numbers=[],
            issues=["Answered response has no valid KB citation."],
        )

    cited_corpus = " ".join(f"{doc.title} {doc.content}" for doc in valid_docs)
    clean_answer = _KB_TAG_RE.sub(" ", answer)

    answer_tokens = set(tokenize(clean_answer, expand_synonyms=True))
    cited_tokens = set(tokenize(cited_corpus, expand_synonyms=True))
    overlap = (len(answer_tokens & cited_tokens) / len(answer_tokens)) if answer_tokens else 0.0

    # Numeric/timeline consistency check against cited KB text
    cited_numbers = {_normalize_number(num) for num in _NUMBER_RE.findall(cited_corpus)}
    ungrounded_numbers: list[str] = []
    for raw_num in _NUMBER_RE.findall(clean_answer):
        norm = _normalize_number(raw_num)
        if norm and norm not in cited_numbers:
            ungrounded_numbers.append(raw_num)

    issues: list[str] = []
    if ungrounded_numbers:
        issues.append(f"Ungrounded numeric claim(s) not in cited KB docs: {', '.join(ungrounded_numbers)}")
    if overlap < 0.25:
        issues.append(f"Low lexical grounding overlap ({overlap:.2f}) with cited policy text.")

    verified = len(issues) == 0

    retrieval_component = min(1.0, top_score / 0.55) * 0.45
    margin_component = min(0.15, margin * 0.45)
    grounding_component = min(1.0, overlap / 0.85) * 0.40
    confidence = retrieval_component + margin_component + grounding_component
    if not verified:
        confidence *= 0.35
    confidence = round(max(0.0, min(1.0, confidence)), 3)

    if confidence >= 0.72:
        tier = "high"
    elif confidence >= 0.45:
        tier = "medium"
    else:
        tier = "low"

    return VerificationResult(
        verified=verified,
        confidence=confidence,
        confidence_tier=tier,
        grounding_overlap=round(overlap, 3),
        ungrounded_numbers=ungrounded_numbers,
        issues=issues,
    )
