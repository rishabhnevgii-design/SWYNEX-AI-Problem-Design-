"""End-to-end CloudDesk Support Knowledge Q&A pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

from .config import AppConfig, load_config
from .generator import ESCALATION_MESSAGE, GeminiAnswerGenerator, OfflineExtractiveGenerator
from .pii_guard import screen_user_query
from .retriever import PolicyRetriever, RetrievedDoc, load_knowledge_base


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

    def to_dict(self) -> dict[str, Any]:
        """Serialize QAResponse into plain JSON-compatible dictionaries."""
        return asdict(self)


def _create_genai_client(api_key: str) -> Any:
    """Instantiate the Google Gen AI SDK client lazily."""
    from google import genai

    return genai.Client(api_key=api_key)


class CloudDeskQAPipeline:
    """Coordinates screening, retrieval, abstention checks, and answer generation."""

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
        self.generator = (
            GeminiAnswerGenerator(self._client, model=self.config.chat_model)
            if use_gemini
            else OfflineExtractiveGenerator()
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
        # mode == "auto"
        if not self.config.has_api_key:
            return False
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return False
        return True

    def answer_question(self, question: str) -> QAResponse:
        """Run the full Q&A pipeline for a single user question."""
        start = time.perf_counter()
        screening = screen_user_query(question)
        warnings: list[str] = []
        if screening.redactions:
            warnings.append(f"Redacted sensitive input before processing: {', '.join(screening.redactions)}")

        if screening.validation_error:
            return QAResponse(
                question=question,
                sanitized_question=screening.sanitized_query,
                status="invalid",
                answer=screening.validation_error,
                citations=[],
                retrieved_docs=[],
                backend="guardrail:input-validator",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                warnings=warnings,
            )

        if screening.out_of_scope_reason:
            warnings.append(f"Out-of-scope intent detected ({screening.out_of_scope_reason}).")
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
            )

        retrieved: list[RetrievedDoc] = self.retriever.retrieve(
            screening.sanitized_query, top_k=self.config.top_k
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
            )

        generated = self.generator.generate(screening.sanitized_query, retrieved)
        citations = [
            Citation(
                doc_id=doc_id,
                title=self._doc_by_id[doc_id].title,
                category=self._doc_by_id[doc_id].category,
            )
            for doc_id in generated.cited_doc_ids
            if doc_id in self._doc_by_id
        ]

        return QAResponse(
            question=question,
            sanitized_question=screening.sanitized_query,
            status=generated.status,
            answer=generated.answer,
            citations=citations,
            retrieved_docs=retrieved_summary,
            backend=generated.backend,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            warnings=warnings,
        )
