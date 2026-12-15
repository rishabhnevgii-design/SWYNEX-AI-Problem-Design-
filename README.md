# SWYNEX-AI-Problem-Design

**SWYNEX Artificial Intelligence Internship — Task 1: AI Problem Design**

> **Use Case:** Support Knowledge Q&A Assistant over a small curated FAQ & Policy dataset (`CloudDesk` SaaS Help Center).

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

1. **Task 1 — AI Problem Design (Current):** Narrow Q&A problem definition, curated dataset, constraints, and evaluation framework.
2. **Task 2 — Model or API Integration:** Connect retrieval + LLM/embedding API pipeline over `data/knowledge_base.json` and run baseline benchmarks against `data/eval_questions.json`.
3. **Task 3 — Intelligent Feature:** Add grounded source citations, similarity-threshold abstention, and PII/scope guardrails.
4. **Task 4 — Final AI Application:** Package into an interactive web application with live Q&A, citation inspection, and an automated evaluation dashboard.

## 7. Repository Structure

```text
SWYNEX-AI-Problem-Design/
├── README.md                     # Executive summary & submission overview
├── docs/
│   └── AI_Problem_Design.md      # Detailed problem design, constraints & evaluation plan
├── data/
│   ├── knowledge_base.json       # 15 curated CloudDesk FAQ & policy articles
│   └── eval_questions.json       # 16 labeled Q&A test cases (in-scope & out-of-scope)
└── scripts/
    └── validate_dataset.py       # Python schema & referential-integrity validator
```

## 8. Quick Verification

Run the dataset integrity validator (requires Python 3.10+, standard library only):

```bash
python scripts/validate_dataset.py
```
