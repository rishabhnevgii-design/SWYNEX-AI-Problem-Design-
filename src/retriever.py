"""Policy knowledge-base retrieval (TF-IDF lexical + optional Gemini embeddings)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "does", "for", "from", "get", "how", "i", "if", "in", "is", "it",
        "me", "my", "of", "on", "or", "our", "the", "their", "them", "they",
        "this", "to", "us", "we", "what", "when", "where", "which", "who",
        "will", "with", "you", "your",
    }
)

_SYNONYMS: dict[str, tuple[str, ...]] = {
    "drop": ("remove", "downgrade"),
    "remove": ("drop", "downgrade"),
    "money": ("refund", "cash"),
    "university": ("educational", "education"),
    "college": ("educational", "education"),
    "school": ("educational", "education"),
    "text": ("sms",),
    "texts": ("sms",),
    "message": ("sms",),
    "messages": ("sms",),
    "okta": ("sso", "saml"),
    "login": ("sso", "saml", "password"),
    "teammate": ("member", "user"),
    "teammates": ("member", "user"),
    "team": ("member", "seat"),
    "members": ("seat", "user"),
    "seats": ("member", "user"),
    "frankfurt": ("eu-central", "region", "residency"),
    "deleted": ("deletion", "purge", "recovery"),
    "delete": ("deletion", "purge", "recovery"),
    "deleting": ("deletion", "purge", "recovery"),
    "recovered": ("recovery", "restore"),
    "recover": ("recovery", "restore"),
    "wrong": ("failed",),
    "declined": ("failed",),
    "fails": ("failed",),
    "fail": ("failed",),
    "2fa": ("mfa", "two-factor", "authenticator"),
    "mfa": ("2fa", "two-factor", "authenticator"),
    "two-factor": ("2fa", "mfa", "authenticator"),
    "script": ("executable", "sh"),
    "idle": ("timeout", "inactivity"),
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.\-]*")


@dataclass(frozen=True)
class PolicyDocument:
    """Single article from data/knowledge_base.json."""

    id: str
    title: str
    category: str
    last_updated: str
    tags: tuple[str, ...]
    content: str


@dataclass(frozen=True)
class RetrievedDoc:
    """Retrieved knowledge-base article with normalized similarity score."""

    doc: PolicyDocument
    score: float
    lexical_score: float
    semantic_score: float | None = None


def load_knowledge_base(kb_path: Path) -> list[PolicyDocument]:
    """Load policy articles from JSON into typed PolicyDocument records."""
    raw = json.loads(kb_path.read_text(encoding="utf-8"))
    return [
        PolicyDocument(
            id=item["id"],
            title=item["title"],
            category=item["category"],
            last_updated=item["last_updated"],
            tags=tuple(item["tags"]),
            content=item["content"],
        )
        for item in raw
    ]


def _normalize_token(token: str) -> str:
    """Apply lightweight normalization so plural/inflected terms align."""
    tok = token.lower().strip(".")
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 3 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str, expand_synonyms: bool = False) -> list[str]:
    """Tokenize text into normalized keywords, optionally adding domain synonyms."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        norm = _normalize_token(raw)
        if norm in _STOPWORDS or len(norm) < 2:
            continue
        tokens.append(norm)
        if expand_synonyms:
            for syn in _SYNONYMS.get(raw, ()) + _SYNONYMS.get(norm, ()):
                tokens.append(_normalize_token(syn))
    return tokens


def cosine_similarity(vec_a: dict[str, float] | list[float], vec_b: dict[str, float] | list[float]) -> float:
    """Compute cosine similarity for sparse dict vectors or dense float lists."""
    if isinstance(vec_a, dict) and isinstance(vec_b, dict):
        if not vec_a or not vec_b:
            return 0.0
        dot = sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    else:
        assert isinstance(vec_a, list) and isinstance(vec_b, list)
        if not vec_a or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class PolicyRetriever:
    """Hybrid retriever combining weighted TF-IDF and optional Gemini embeddings."""

    def __init__(
        self,
        documents: list[PolicyDocument],
        embed_client: Any | None = None,
        embed_model: str = "gemini-embedding-001",
    ) -> None:
        self.documents = documents
        self._embed_client = embed_client
        self._embed_model = embed_model
        self._idf: dict[str, float] = {}
        self._doc_tfidf: list[dict[str, float]] = []
        self._doc_embeddings: list[list[float]] | None = None
        self._build_tfidf_index()

    def _build_tfidf_index(self) -> None:
        """Compute IDF weights and field-weighted TF-IDF vectors for all KB docs."""
        doc_term_counts: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for doc in self.documents:
            counts: Counter[str] = Counter()
            for tok in tokenize(doc.title):
                counts[tok] += 2.5
            for tok in tokenize(" ".join(doc.tags)):
                counts[tok] += 2.0
            for tok in tokenize(doc.category):
                counts[tok] += 1.2
            for tok in tokenize(doc.content):
                counts[tok] += 1.0
            doc_term_counts.append(counts)
            for term in counts:
                df[term] += 1

        total_docs = len(self.documents)
        self._idf = {
            term: math.log((1 + total_docs) / (1 + freq)) + 1.0
            for term, freq in df.items()
        }
        self._doc_tfidf = [
            {term: tf * self._idf[term] for term, tf in counts.items()}
            for counts in doc_term_counts
        ]

    def _ensure_doc_embeddings(self) -> bool:
        """Lazily embed all KB documents with Gemini when an API client is configured."""
        if self._doc_embeddings is not None:
            return True
        if self._embed_client is None:
            return False
        texts = [
            f"{doc.id} | {doc.category} | {doc.title}\nTags: {', '.join(doc.tags)}\n{doc.content}"
            for doc in self.documents
        ]
        result = self._embed_client.models.embed_content(
            model=self._embed_model,
            contents=texts,
        )
        self._doc_embeddings = [list(emb.values) for emb in result.embeddings]
        return True

    def _embed_query(self, query: str) -> list[float] | None:
        """Compute a dense embedding for a single user query."""
        if not self._ensure_doc_embeddings() or self._embed_client is None:
            return None
        result = self._embed_client.models.embed_content(
            model=self._embed_model,
            contents=query,
        )
        return list(result.embeddings[0].values)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDoc]:
        """Return the top-k policy articles ranked by lexical or hybrid similarity."""
        q_tokens = tokenize(query, expand_synonyms=True)
        q_counts = Counter(q_tokens)
        q_vec = {
            term: tf * self._idf.get(term, 1.0)
            for term, tf in q_counts.items()
            if term in self._idf
        }

        query_emb: list[float] | None = None
        if self._embed_client is not None:
            try:
                query_emb = self._embed_query(query)
            except Exception:
                query_emb = None

        scored: list[RetrievedDoc] = []
        for idx, doc in enumerate(self.documents):
            lex = cosine_similarity(q_vec, self._doc_tfidf[idx])
            sem: float | None = None
            if query_emb is not None and self._doc_embeddings is not None:
                sem = max(0.0, cosine_similarity(query_emb, self._doc_embeddings[idx]))
                combined = 0.65 * sem + 0.35 * lex
            else:
                combined = lex
            scored.append(
                RetrievedDoc(
                    doc=doc,
                    score=round(combined, 4),
                    lexical_score=round(lex, 4),
                    semantic_score=round(sem, 4) if sem is not None else None,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
