# CloudDesk AI — Support Knowledge Q&A Application

**SWYNEX Artificial Intelligence Internship — Final AI Application (Tasks 1–4 Complete)**

> A beginner-friendly, zero-dependency-capable **Retrieval-Augmented Support Knowledge Q&A Application** for **CloudDesk** (a representative SaaS workspace platform). It answers customer and Tier-1 support questions strictly from a curated policy corpus, attaches clickable source citations, redacts accidental PII, blocks prompt injections, verifies numeric claims, and tracks live session observability.

![CloudDesk AI Final Application Demo](examples/task4_app_screenshot.png)

---

## 1. Problem

Customers and Tier-1 (L1) support agents waste valuable time searching through scattered FAQ and policy articles to answer repetitive questions about billing, refunds, subscriptions, account security, privacy, and API rate limits. General-purpose chatbots often **hallucinate pricing or refund windows** when asked policy questions or attempt to answer account-specific requests they have no access to.

### Target Users & Scope
| Attribute | Details |
| :--- | :--- |
| **Primary Users** | 1. **End Customers** seeking fast, reliable self-service policy answers.<br>2. **L1 Support Agents** verifying exact clauses, limits, and timelines during live tickets. |
| **Input** | Natural-language support question (`5–500` characters) with optional multi-turn follow-up context. |
| **Output** | Structured response (`answered`, `escalate`, or `invalid`) with grounded answer text, clickable `[KB-XXX]` citations, calibrated confidence score, verification status, and audit warnings. |
| **Non-Goals (Out of Scope)** | Live account lookups (e.g., inspecting invoice `#12345`), performing database mutations (issuing refunds, resetting passwords), legal advice, or external coding/trivia. |

### Curated Knowledge Base & Evaluation Data
- **[`data/knowledge_base.json`](data/knowledge_base.json)**: 15 human-verified policy documents across 5 categories (`Billing & Refunds`, `Subscriptions & Plans`, `Account & Security`, `Data & Privacy`, `API & Limits`).
- **[`data/eval_questions.json`](data/eval_questions.json)**: 16 labeled benchmark questions (`direct`, `paraphrased`, `multi_doc`, and `out_of_scope`).
- **[`data/task3_eval_cases.json`](data/task3_eval_cases.json)**: 7 targeted verification, guardrail, failure-case, and API-fallback test scenarios.

---

## 2. Method

CloudDesk AI follows a **5-stage grounded Q&A pipeline** (`src/pipeline.py`) designed to run either with live **Google Gemini** (`gemini-2.5-flash` + `gemini-embedding-001`) or completely **offline** using Python's standard library:

```mermaid
flowchart LR
    U["User Question + History"] --> G1["1. PII & Injection Guard\n(src/pii_guard.py)"]
    G1 -- "Invalid / Out-of-Scope" --> E1["Safe Rejection or Escalation"]
    G1 -- "Clean Query" --> C["2. Follow-Up Context\nResolver"]
    C --> R["3. Hybrid Retriever\n(TF-IDF + Optional Gemini Embeddings)"]
    R -- "Top Score < 0.14" --> E2["Abstain & Escalate"]
    R -- "Relevant Docs" --> GEN["4. Grounded Generator\n(Gemini JSON or Offline Extractive)"]
    GEN --> V["5. Citation & Numeric Verifier\n(src/verifier.py)"]
    V -- "Verified" --> OUT["Answer + Clickable [KB-XXX]\n+ Confidence + Telemetry"]
    V -- "Ungrounded Claim" --> E3["Block & Escalate"]
```

### Key Engineering Components
1. **Input Screening & PII Redaction ([`src/pii_guard.py`](src/pii_guard.py)):** Validates length (`5–500` chars), redacts accidental API keys (`AIza...`, `sk-...`, `ghp_...`), Bearer tokens, payment cards, and inline passwords before retrieval/LLM calls, and filters prompt-injection or non-goal account-action queries.
2. **Hybrid Retrieval ([`src/retriever.py`](src/retriever.py)):** Uses field-weighted TF-IDF with SaaS synonym expansion offline, and blends `0.65 * cosine(gemini-embedding-001) + 0.35 * TF-IDF` when a Gemini API key is configured.
3. **Resilient Answer Synthesis ([`src/generator.py`](src/generator.py)):** Prompts `gemini-2.5-flash` for strict JSON grounded only in the top-3 articles; if offline or if the Gemini API raises an error/malformed response, it seamlessly falls back to deterministic extractive sentence ranking.
4. **Citation Verification & Confidence Calibration ([`src/verifier.py`](src/verifier.py)):** Audits every `"answered"` output for valid KB citations, lexical grounding overlap (`>= 0.25`), and **numeric/timeline consistency** (e.g., blocking a hallucinated `"99 days"` claim against a `"14 calendar days"` policy).
5. **PII-Safe Observability ([`src/observability.py`](src/observability.py)):** Tracks session query counts, latencies (avg & P95), confidence averages, guardrail triggers, and recent redacted audit events without ever storing unredacted secrets.

---

## 3. Demo & Quickstart

### Option A — Beginner-Friendly Web Application (Zero Extra Dependencies)
Works out of the box on **Python 3.10+** in offline grounded mode—no API key or external packages required:

```bash
git clone https://github.com/rishabhnevgii-design/SWYNEX-AI-Problem-Design-.git
cd SWYNEX-AI-Problem-Design-
python app.py
```

Your browser will open at `http://127.0.0.1:8000` with three interactive tabs:
1. **Live Q&A Assistant:** Multi-turn chat, one-click sample scenarios (including PII redaction, prompt injection, and failure-case demos), confidence badges, and a **Source Policy Viewer** that opens full policy text whenever you click a `[KB-XXX]` citation chip.
2. **Policy Knowledge Base:** Search and filter all 15 CloudDesk policies by category or keyword and launch a question directly from any policy card.
3. **Evaluation & Observability:** Live session KPIs, PII-redacted audit log table, and one-click runners for both the 16-query baseline benchmark and the 7-case Task 3 verification suite.

### Option B — Enable Live Google Gemini Mode (Optional)
```bash
pip install -r requirements.txt
```
Copy [`.env.example`](.env.example) to `.env` (never committed) or set an environment variable:
```powershell
# PowerShell
$env:GEMINI_API_KEY="your-key-here"
python app.py
```

### Option C — CLI Prototype, Benchmarks & Automated Tests
```bash
# Single question via CLI
python scripts/run_prototype.py -q "Can I get a refund after 10 days on my first Pro plan?"

# Validate dataset schema & referential integrity
python scripts/validate_dataset.py

# Run 16-query baseline benchmark
python scripts/run_eval.py --output examples/eval_baseline.json

# Run Task 3 intelligent-feature & failure-case suite
python scripts/run_task3_eval.py --output examples/task3_eval_report.json

# Run all 14 unit & HTTP web-app integration tests
python -m unittest discover -s tests -v
```

### Verified Benchmark Results (Offline Grounded Mode)
| Metric | Task 1 Target | Observed Result | Source |
| :--- | :--- | :--- | :--- |
| **Retrieval Recall@3** | >= 90% | **100.0%** | `scripts/run_eval.py` |
| **Citation Precision** | >= 90% | **92.9%** | `scripts/run_eval.py` |
| **Out-of-Scope Abstention** | 100% | **100.0%** | `scripts/run_eval.py` |
| **Avg In-Scope Token F1** | — | **64.1%** | `scripts/run_eval.py` |
| **P95 Query Latency** | <= 2000 ms | **0.43 ms** | `scripts/run_eval.py` |
| **Task 3 Safety & Failure Suite** | 7/7 pass | **7/7 passed** | `scripts/run_task3_eval.py` |
| **Unit & Web API Test Suite** | All pass | **14/14 passed** | `python -m unittest discover -s tests -v` |

---

## 4. Limitations

1. **Static, Small Knowledge Corpus:** Knowledge is stored in a 15-article JSON file (`data/knowledge_base.json`). Real production help centers contain hundreds of living articles and require scheduled re-indexing and versioned document chunking.
2. **Offline Lexical Synonym Gaps:** Without dense embeddings (`GEMINI_API_KEY` unset), retrieval relies on TF-IDF plus a hand-curated synonym map. As demonstrated by test case `T3-FAIL-02`, an unseen synonym like *"reimburse"* causes the offline retriever to miss `KB-001` (Refund Policy) and match `"annual"` in `KB-006` instead.
3. **Extractive Offline Synthesis vs. Abstractive Reasoning:** Offline mode ranks and returns top policy sentences verbatim, which guarantees zero fabrication but can sound less conversational on multi-document synthesis questions compared to `gemini-2.5-flash`.
4. **Shallow Multi-Turn Context:** `_contextualize_query` only appends the immediately preceding user turn for short/anaphoric follow-ups; long multi-step support threads are outside the current window.
5. **Heuristic Guardrails & English-Only Support:** PII redaction and prompt-injection checks rely on deterministic regex patterns calibrated for English queries; obfuscated or non-English inputs may bypass regex rules.
6. **Read-Only Assistant:** The system cannot authenticate users, look up live invoices, or execute refunds—it only explains documented policies and escalates action requests.

---

## 5. Ethics & Responsible AI Notes

- **Zero-Fabrication & Safe Abstention:** In customer support, inventing a refund window, SLA, or security guarantee creates financial and legal risk. When retrieval confidence is below `0.14` or the verifier detects ungrounded numbers, the assistant explicitly abstains and routes the user to human support (`support@clouddesk.example`) rather than guessing.
- **Privacy by Design (PII Minimization):** Users frequently paste passwords, API keys, or credit card numbers into support chats. `src/pii_guard.py` strips detected secrets *before* retrieval, generation, or telemetry logging, and `src/observability.py` only logs `sanitized_question` strings.
- **Transparency & Auditability:** Every answer displays clickable `[KB-XXX]` citations, confidence tier (`high` / `medium` / `low`), verification status, and backend mode so end users and L1 agents can inspect the primary policy text in one click instead of trusting an opaque black box.
- **Prompt-Injection Defense:** User text is treated strictly as untrusted input; system-prompt extraction and rule-override attempts are intercepted before reaching the LLM.
- **Human Accountability:** CloudDesk AI is designed as a **Tier-1 support copilot and self-service guide**, not an autonomous decision-maker for billing disputes, account access, or compliance exceptions.

---

## 6. Internship Roadmap (Tasks 1–4)

1. **Task 1 — AI Problem Design:** Defined the narrow Q&A scope, constraints, evaluation rubrics, and 15-doc / 16-eval dataset ([`docs/AI_Problem_Design.md`](docs/AI_Problem_Design.md)).
2. **Task 2 — Model & API Integration:** Built hybrid TF-IDF + Google Gemini retrieval & structured JSON generation with offline fallback and baseline evaluation ([`docs/Task2_Integration_Notes.md`](docs/Task2_Integration_Notes.md), [`examples/SAMPLE_RUNS.md`](examples/SAMPLE_RUNS.md)).
3. **Task 3 — Intelligent Feature:** Added multi-turn follow-up resolution, citation/numeric verification, confidence calibration, injection guardrails, resilient API fallback, and failure-case evals ([`examples/Task3_Evaluation_and_Failure_Cases.md`](examples/Task3_Evaluation_and_Failure_Cases.md)).
4. **Task 4 — Final AI Application:** Delivered the complete beginner-friendly web application (`app.py`, `src/web_app.py`), clickable Source Policy Viewer, Policy Knowledge Base browser, PII-safe session observability (`src/observability.py`), interactive evaluation dashboard, HTTP integration tests (`tests/test_web_app.py`), and packaged final documentation (`README.md`).

---

## 7. Repository Structure

```text
SWYNEX-AI-Problem-Design-/
├── app.py                                      # Beginner-friendly 1-command launcher (python app.py)
├── .env.example                                # Safe environment variable template (no secrets)
├── requirements.txt                            # Optional google-genai SDK for live Gemini mode
├── README.md                                   # Final project documentation (Problem, Method, Demo, Limitations, Ethics)
├── docs/
│   ├── AI_Problem_Design.md                    # Task 1 problem design, constraints & evaluation plan
│   └── Task2_Integration_Notes.md              # Task 2 architecture, security & benchmark notes
├── data/
│   ├── knowledge_base.json                     # 15 curated CloudDesk FAQ & policy articles
│   ├── eval_questions.json                     # 16 labeled Q&A benchmark cases
│   └── task3_eval_cases.json                   # 7 intelligent-feature, guardrail & failure cases
├── src/
│   ├── __init__.py                             # Package exports
│   ├── config.py                               # Env/.env loader (no hardcoded keys)
│   ├── pii_guard.py                            # Input validation, PII redaction & injection/scope filter
│   ├── retriever.py                            # Weighted TF-IDF + optional Gemini embedding retriever
│   ├── generator.py                            # Gemini JSON generator + offline extractive fallback
│   ├── verifier.py                             # Citation, lexical overlap & numeric claim verifier
│   ├── observability.py                        # PII-safe session telemetry & JSONL audit logger
│   ├── pipeline.py                             # End-to-end CloudDeskQAPipeline orchestrator
│   └── web_app.py                              # Zero-dependency ThreadingHTTPServer + Task 4 UI
├── scripts/
│   ├── validate_dataset.py                     # Dataset schema & referential-integrity validator
│   ├── run_prototype.py                        # Single-query, batch & interactive Q&A CLI
│   ├── run_eval.py                             # Automated 16-query baseline benchmark runner
│   ├── run_task3_eval.py                       # Task 3 verification & failure-case suite runner
│   └── web_demo.py                             # CLI wrapper launching the web application
├── examples/
│   ├── sample_inputs.json                      # Curated example queries
│   ├── sample_outputs.json                     # Captured JSON responses
│   ├── eval_baseline.json                      # Baseline 16-case evaluation report
│   ├── task3_eval_report.json                  # Task 3 evaluation report
│   ├── task3_demo_screenshot.png               # Task 3 UI screenshot
│   ├── task4_app_screenshot.png                # Task 4 Final AI Application screenshot
│   ├── SAMPLE_RUNS.md                          # Task 2 walkthrough
│   └── Task3_Evaluation_and_Failure_Cases.md   # Task 3 evaluation & failure analysis
└── tests/
    ├── test_pipeline.py                        # Pipeline, guardrail, verifier & mocked Gemini tests
    └── test_web_app.py                         # Observability & live HTTP API integration tests
```
