# Task 2: Model & API Integration Notes

## Architecture Overview

```text
User Query
  │
  ▼
[src/pii_guard.py]     ──► Input validation, PII/API-key redaction, non-goal scope filter
  │
  ▼
[src/retriever.py]     ──► Top-3 Retrieval:
  │                          • Offline: Field-weighted TF-IDF + SaaS synonym expansion
  │                          • Gemini : Hybrid (0.65 * gemini-embedding-001 + 0.35 * TF-IDF)
  ▼
Confidence Check       ──► If top_score < 0.14 -> status="escalate" (safe fallback)
  │
  ▼
[src/generator.py]     ──► Grounded Answer Synthesis:
  │                          • Gemini : gemini-2.5-flash (structured JSON + strict grounding prompt)
  │                          • Offline: Deterministic extractive sentence ranking
  ▼
Structured QAResponse  ──► {status, answer, citations, retrieved_docs, backend, latency_ms, warnings}
```

## Secret Management Policy
- API keys are **never** hardcoded or committed.
- [`src/config.py`](../src/config.py) reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) from process environment variables or a gitignored `.env` file (see [`.env.example`](../.env.example)).
- [`src/pii_guard.py`](../src/pii_guard.py) redacts accidental API keys (`AIza...`, `sk-...`), payment card numbers, and inline secrets from user queries before retrieval or LLM invocation.

## Baseline Benchmark Results (Offline Mode)
Measured by running `python scripts/run_eval.py` across all 16 queries in `data/eval_questions.json`:

| Metric | Task 1 Target | Baseline Result |
| :--- | :--- | :--- |
| **Retrieval Recall@3** | >= 90% | **100.0%** |
| **Citation Precision** | >= 90% | **92.9%** |
| **Out-of-Scope Abstention** | 100% | **100.0%** |
| **Avg In-Scope Token F1** | — | **64.1%** |
| **P95 Latency** | <= 2000 ms | **0.27 ms** |
