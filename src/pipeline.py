"""End-to-end CloudDesk Support Knowledge Q&A pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

from .config import AppConfig, load_config
from .generator import ESCALATION_MESSAGE, GeminiAnswerGenerator, OfflineExtractiveGenerator
from .pii_guard import screen_user_query
from .retriever import PolicyRetriever, RetrievedDoc, load_knowledge_base
from .verifier import verify_and_calibrate

_FOLLOWUP_MARKERS = ("it", "that", "those", "them", "they", "what about", "how about", "after", "then")


@dataclass(frozen=True)
class Citation:
    """Grounded policy citation attached to an answered query."""

    doc_id: str
    title: str
    category: str


@dataclass(frozen=True)
class QAResponse:
    """Structured output returned for every CloudDesk Q&A request."""

    question: str
    sanitized_question: str
    status: str  # "answered" | "escalate" | "invalid"
    answer: str
    citations: list[Citation]
    retrieved_docs: list[dict[str, Any]]
    backend: str
    latency_ms: float
    warnings: list[str]
    confidence: float = 0.0
    confidence_tier: str = "low"
    verification: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize QAResponse into plain JSON-compatible dictionaries."""
        return asdict(self)


def _create_genai_client(api_key: str) -> Any:
    """Instantiate the Google Gen AI SDK client lazily."""
    from google import genai

    return genai.Client(api_key=api_key)


def _contextualize_query(sanitized_query: str, history: list[dict[str, str]] | None) -> str:
    """Augment short/anaphoric follow-up questions using the previous user turn."""
    if not history:
        return sanitized_query

    prior_questions = [
        turn.get("question", "").strip()
        for turn in history
        if isinstance(turn, dict) and turn.get("question", "").strip()
    ]
    if not prior_questions:
        return sanitized_query

    lower = sanitized_query.lower()
    word_count = len(lower.split())
    looks_like_followup = word_count <= 7 or any(
        f" {marker} " in f" {lower} " or lower.startswith(f"{marker} ")
        for marker in _FOLLOWUP_MARKERS
    )
    if not looks_like_followup:
        return sanitized_query

    last_q = prior_questions[-1]
    return f"{last_q} Follow-up: {sanitized_query}"


class CloudDeskQAPipeline:
    """Coordinates screening, multi-turn context, retrieval, verification, and generation."""

    def __init__(
        self,
        config: AppConfig | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.config = config or load_config()
        self.documents = load_knowledge_base(self.config.kb_path)

        use_gemini = self._should_use_gemini(genai_client)
        self._client = genai_client
        if use_gemini and self._client is None:
            assert self.config.gemini_api_key is not None
            self._client = _create_genai_client(self.config.gemini_api_key)

        self.retriever = PolicyRetriever(
            documents=self.documents,
            embed_client=self._client if use_gemini else None,
            embed_model=self.config.embed_model,
        )
        self._offline_generator = OfflineExtractiveGenerator()
        self.generator = (
            GeminiAnswerGenerator(self._client, model=self.config.chat_model)
            if use_gemini
            else self._offline_generator
        )
        self._doc_by_id = {doc.id: doc for doc in self.documents}

    def _should_use_gemini(self, injected_client: Any | None) -> bool:
        """Determine whether to run live Gemini API or offline fallback."""
        if self.config.mode == "offline":
            return False
        if injected_client is not None:
            return True
        if self.config.mode == "gemini":
            if not self.config.has_api_key:
                raise RuntimeError(
                    "CLOUDDESK_MODE=gemini requires GEMINI_API_KEY (or GOOGLE_API_KEY) to be set."
                )
            return True
        if not self.config.has_api_key:
            return False
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return False
        return True

    def answer_question(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> QAResponse:
        """Run the full Q&A pipeline for a single user question (with optional turn history)."""
        start = time.perf_counter()
        screening = screen_user_query(question)
        warnings: list[str] = []
        if screening.redactions:
            warnings.append(f"Redacted sensitive input before processing: {', '.join(screening.redactions)}")

        if screening.validation_error:
            return QAResponse(
                question=question if isinstance(question, str) else str(question),
                sanitized_question=screening.sanitized_query,
                status="invalid",
                answer=screening.validation_error,
                citations=[],
                retrieved_docs=[],
                backend="guardrail:input-validator",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                warnings=warnings,
                confidence=0.0,
                confidence_tier="low",
                verification={"verified": False, "issues": [screening.validation_error]},
            )

        if screening.out_of_scope_reason:
            warnings.append(f"Guardrail triggered ({screening.out_of_scope_reason}).")
            return QAResponse(
                question=question,
                sanitized_question=screening.sanitized_query,
                status="escalate",
                answer=ESCALATION_MESSAGE,
                citations=[],
                retrieved_docs=[],
                backend="guardrail:scope-filter",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                warnings=warnings,
                confidence=0.95,
                confidence_tier="high",
                verification={"verified": True, "issues": []},
            )

        effective_query = _contextualize_query(screening.sanitized_query, history)
        retrieved: list[RetrievedDoc] = self.retriever.retrieve(
            effective_query, top_k=self.config.top_k
        )
        retrieved_summary = [
            {
                "doc_id": item.doc.id,
                "title": item.doc.title,
                "score": item.score,
                "lexical_score": item.lexical_score,
                "semantic_score": item.semantic_score,
            }
            for item in retrieved
        ]

        if not retrieved or retrieved[0].score < self.config.min_retrieval_score:
            warnings.append("Top retrieval score below confidence threshold; safely abstaining.")
            ver = verify_and_calibrate("escalate", ESCALATION_MESSAGE, [], retrieved, self._doc_by_id)
            return QAResponse(
                question=question,
                sanitized_question=screening.sanitized_query,
                status="escalate",
                answer=ESCALATION_MESSAGE,
                citations=[],
                retrieved_docs=retrieved_summary,
                backend="guardrail:confidence-threshold",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                warnings=warnings,
                confidence=ver.confidence,
                confidence_tier=ver.confidence_tier,
                verification=ver.to_dict(),
            )

        try:
            generated = self.generator.generate(effective_query, retrieved)
        except Exception as exc:
            warnings.append(
                f"Primary generator failed ({type(exc).__name__}): {exc}. Fell back to offline extractor."
            )
            generated = self._offline_generator.generate(effective_query, retrieved)

        verification = verify_and_calibrate(
            status=generated.status,
            answer=generated.answer,
            cited_doc_ids=generated.cited_doc_ids,
            retrieved_docs=retrieved,
            doc_by_id=self._doc_by_id,
        )

        final_status = generated.status
        final_answer = generated.answer
        final_backend = generated.backend
        final_cited_ids = generated.cited_doc_ids

        if generated.status == "answered" and not verification.verified:
            warnings.extend(verification.issues)
            final_status = "escalate"
            final_answer = ESCALATION_MESSAGE
            final_cited_ids = []
            final_backend = f"{generated.backend}->guardrail:citation-verifier"

        citations = [
            Citation(
                doc_id=doc_id,
                title=self._doc_by_id[doc_id].title,
                category=self._doc_by_id[doc_id].category,
            )
            for doc_id in final_cited_ids
            if doc_id in self._doc_by_id
        ]

        return QAResponse(
            question=question,
            sanitized_question=screening.sanitized_query,
            status=final_status,
            answer=final_answer,
            citations=citations,
            retrieved_docs=retrieved_summary,
            backend=final_backend,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            warnings=warnings,
            confidence=verification.confidence,
            confidence_tier=verification.confidence_tier,
            verification=verification.to_dict(),
        )
