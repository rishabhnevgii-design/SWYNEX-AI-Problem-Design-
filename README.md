# SWYNEX-AI-Problem-Design

**SWYNEX Artificial Intelligence Internship — Tasks 1–3: AI Problem Design, Model Integration & Intelligent Feature**

> **Use Case:** Support Knowledge Q&A Assistant over a small curated FAQ & Policy dataset (`CloudDesk` SaaS Help Center).

![CloudDesk Task 3 Web Demo & Evaluation Suite](examples/task3_demo_screenshot.png)

---

## 1. Problem Overview

Customers and Tier-1 (L1) support agents often spend unnecessary time searching through scattered FAQ and policy articles to answer repetitive questions about billing, refunds, account security, subscriptions, and workspace limits.

This project defines a **narrow AI Q&A system** that answers user questions strictly from a curated, versioned knowledge base (`data/knowledge_base.json`), provides **source citations**, and **safely abstains** when a question falls outside the documented policies.

## 2. Target User & Workflow

| Attribute | Details |
| :--- | :--- |
| **Primary Users** | 1. **End Customers** seeking immediate self-service answers.<br>2. **L1 Support Agents** looking up exact policy clauses while handling tickets. |
| **User Goal** | Get an accurate, concise, policy-grounded answer in seconds without reading multiple help pages. |
| **Input** | Natural-language support question (e.g., *"Can I get a refund after 20 days on the Pro plan?"*). |
| **Output** | Grounded answer + cited policy document ID(s)/title(s), or an explicit escalation message if unsupported by the knowledge base. |

```mermaid
flowchart LR
    U["User Question"] --> P["Input Validation & PII Check"]
    P --> R["Retriever (Top-K Policy Articles)"]
    R --> G{"Confidence / Grounding Check"}
    G -- "Supported" --> A["Grounded Answer + Source Citation"]
    G -- "Out-of-Scope / Low Confidence" --> F["Safe Fallback + Escalate to Human Support"]
```

## 3. Data Source & Dataset

All knowledge is stored locally in a small, structured, human-verified dataset so every claim can be audited:

- **`data/knowledge_base.json`**: 15 curated policy and FAQ articles across 5 categories (`Billing & Refunds`, `Subscriptions & Plans`, `Account & Security`, `Data & Privacy`, `API & Limits`), each with `id`, `title`, `category`, `last_updated`, `tags`, and `content`.
- **`data/eval_questions.json`**: 16 labeled evaluation queries with expected answers, `expected_doc_ids`, query type (`direct`, `paraphrased`, `multi_doc`, `out_of_scope`), and `in_scope` flags.

## 4. Constraints & Non-Goals

- **Strict Groundedness (Zero Hallucination Tolerance):** The assistant must never invent pricing, timelines, or policy exceptions not present in `knowledge_base.json`.
- **Explicit Abstention:** Out-of-scope queries (e.g., custom legal advice, unsupported integrations, or personal account lookups) must trigger a safe fallback rather than a guess.
- **Latency Budget:** Target **< 2.0 seconds** end-to-end response time (P95) on single queries.
- **Privacy & Safety:** No storage or logging of sensitive user PII (passwords, full card numbers, tokens); inputs are screened before model invocation.
- **Non-Goals (Out of Scope for v1):** Performing live database mutations (issuing refunds, resetting passwords) or accessing private user account records.

## 5. Evaluation Approach & Success Criteria

| Metric | What It Measures | Target Threshold |
| :--- | :--- | :--- |
| **Retrieval Recall@3** | Whether the expected source document(s) appear in the top-3 retrieved articles | **>= 90%** |
| **Groundedness / Faithfulness** | % of answer claims directly supported by retrieved context (human/LLM-judge rubric) | **>= 95%** |
| **Answer Correctness** | Match against gold answers on `in_scope` evaluation queries | **>= 85%** |
| **Abstention Accuracy** | % of `out_of_scope` queries correctly refused/escalated without hallucination | **100%** |
| **P95 Latency** | 95th-percentile response latency per query | **<= 2.0 s** |

Full design specifications, rubrics, and edge-case failure modes are documented in [`docs/AI_Problem_Design.md`](docs/AI_Problem_Design.md).

## 6. Internship Roadmap (Tasks 1–4)

This Task 1 design is structured to extend cleanly across the remaining SWYNEX internship milestones:

1. **Task 1 — AI Problem Design (Done):** Narrow Q&A problem definition, curated dataset, constraints, and evaluation framework.
2. **Task 2 — Model or API Integration (Done):** Hybrid TF-IDF + Google Gemini (`google-genai`) retrieval & structured JSON generation pipeline with offline fallback, PII guardrails, example runs, and automated benchmarks against `data/eval_questions.json`.
3. **Task 3 — Intelligent Feature (Current / Done):** Added multi-turn follow-up context resolution, confidence calibration, grounded citation verification (`src/verifier.py`), prompt-injection guardrails, resilient API error fallback, Task 3 evaluation & failure cases (`scripts/run_task3_eval.py`), and a zero-dependency web demo (`scripts/web_demo.py`).
4. **Task 4 — Final AI Application:** Package into a production-ready deployment with extended observability and dashboarding.

## 7. Task 2 Prototype Setup & Usage

### Install Optional Gemini SDK (for Live API Mode)
Offline fallback mode runs on Python 3.10+ standard library only. To enable live **Gemini 2.5 Flash** + **Gemini Embeddings** (`gemini-embedding-001`):

```bash
pip install -r requirements.txt
```

Set your API key via environment variable or a local `.env` file (copied from [`.env.example`](.env.example), never committed):

```bash
# PowerShell
$env:GEMINI_API_KEY="your-key-here"
```

### Run the Prototype CLI

```bash
# Single question (auto-selects Gemini when GEMINI_API_KEY is set, otherwise offline fallback)
python scripts/run_prototype.py -q "Can I get a refund after 10 days on my first Pro plan?"

# Run all curated sample inputs and save structured outputs
python scripts/run_prototype.py --samples examples/sample_inputs.json --output examples/sample_outputs.json

# Interactive Q&A session
python scripts/run_prototype.py --interactive
```

### Run Evaluation & Tests

```bash
# Validate dataset integrity
python scripts/validate_dataset.py

# Run 16-query baseline benchmark (outputs Retrieval Recall@3, Citation Precision, Abstention, P95 Latency)
python scripts/run_eval.py --output examples/eval_baseline.json

# Run Task 3 intelligent-feature evaluation & failure-case suite
python scripts/run_task3_eval.py --output examples/task3_eval_report.json

# Launch zero-dependency interactive web demo (Task 3 UI)
python scripts/web_demo.py

# Run unit & mocked-API integration tests
python -m unittest discover -s tests -v
```

See [`examples/SAMPLE_RUNS.md`](examples/SAMPLE_RUNS.md) for Task 2 walkthroughs, [`examples/Task3_Evaluation_and_Failure_Cases.md`](examples/Task3_Evaluation_and_Failure_Cases.md) for Task 3 evaluation/failure cases, and [`docs/Task2_Integration_Notes.md`](docs/Task2_Integration_Notes.md) for architecture details.

## 8. Repository Structure

```text
SWYNEX-AI-Problem-Design/
├── .env.example                     # Safe environment variable template (no secrets)
├── requirements.txt                 # google-genai SDK dependency for live Gemini mode
├── README.md                        # Project overview, setup, CLI usage & roadmap
├── docs/
│   ├── AI_Problem_Design.md         # Task 1 problem design, constraints & evaluation plan
│   └── Task2_Integration_Notes.md   # Task 2 architecture, security & benchmark notes
├── data/
│   ├── knowledge_base.json          # 15 curated CloudDesk FAQ & policy articles
│   └── eval_questions.json          # 16 labeled Q&A test cases (in-scope & out-of-scope)
├── src/
│   ├── config.py                    # Env/.env loader (no hardcoded keys)
│   ├── pii_guard.py                 # Input validation, PII redaction & scope filter
│   ├── retriever.py                 # Weighted TF-IDF + optional Gemini embedding retriever
│   ├── generator.py                 # Gemini JSON generator + offline extractive fallback
│   └── pipeline.py                  # End-to-end CloudDeskQAPipeline orchestrator
├── scripts/
│   ├── validate_dataset.py          # Dataset schema & referential-integrity validator
│   ├── run_prototype.py             # Single-query, batch & interactive Q&A CLI
│   └── run_eval.py                  # Automated benchmark runner over eval_questions.json
├── examples/
│   ├── sample_inputs.json           # Curated example queries (in-scope, out-of-scope, PII)
│   ├── sample_outputs.json          # Captured JSON responses
│   ├── eval_baseline.json           # Baseline 16-case evaluation report
│   └── SAMPLE_RUNS.md               # Readable walkthrough of example inputs & outputs
└── tests/
    └── test_pipeline.py             # Unit & mocked Gemini integration tests
```
