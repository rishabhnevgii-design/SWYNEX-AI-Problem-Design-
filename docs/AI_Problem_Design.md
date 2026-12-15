# AI Problem Design: Support Knowledge Q&A Assistant

**Project:** CloudDesk Support Knowledge Q&A  
**Track:** SWYNEX Artificial Intelligence Internship — Task 1  
**Version:** 1.0  

---

## 1. Executive Summary

Organizations with growing SaaS products accumulate customer-facing policies across billing, refunds, security, privacy, and API usage. When customers or new Tier-1 support agents search these documents manually, they encounter slow keyword matches, outdated wording, and inconsistent interpretations.

This document specifies a **narrow AI Question-Answering (Q&A) system** designed to answer user questions strictly over a small, curated policy dataset (`data/knowledge_base.json`). Rather than acting as an open-ended chatbot, the assistant operates under strict groundedness, citation, and abstention rules—making its behavior measurable, auditable, and safe for customer-facing support.

---

## 2. Problem Definition & Scope

### 2.1 Narrow Use Case
- **Task Type:** Extractive / Retrieval-Augmented Question Answering (Q&A) over a small domain-specific text corpus.
- **Domain:** Customer Support & Policy Q&A for **CloudDesk** (a representative SaaS workspace platform).
- **Input:** A single natural-language user question (10–300 characters recommended).
- **Output:** A structured response containing:
  1. `answer`: Concise plain-language response grounded only in retrieved policy text.
  2. `citations`: List of exact `doc_id` and `title` references used to produce the answer.
  3. `status`: `"answered"` or `"escalate"` (when no policy covers the query).

### 2.2 In-Scope vs. Out-of-Scope Boundaries
| In-Scope (System Must Answer) | Out-of-Scope (System Must Refuse / Escalate) |
| :--- | :--- |
| Standard refund eligibility windows and proration rules | Requests to issue a refund or inspect a specific invoice |
| Plan tiers, seat limits, annual vs. monthly billing terms | Custom enterprise contract negotiations or legal advice |
| 2FA, SSO, session timeouts, and password reset rules | Account-specific debugging, resetting a user's password |
| Data retention, GDPR export timelines, encryption standards | Questions about unrelated third-party products or general trivia |
| Public API rate limits, webhook retries, and OAuth scopes | Writing custom application code or debugging external servers |

---

## 3. Target User & User Journey

### 3.1 Personas
1. **End Customer (Self-Service):** Wants a fast, unambiguous answer (e.g., *"How long do I have to cancel for a full refund?"*) without filing a support ticket.
2. **Tier-1 Support Agent (Copilot):** Uses the tool during live chat/email support to verify exact policy numbers (days, limits, percentages) and reduce response errors.

### 3.2 End-to-End Interaction Flow
1. User submits a support question.
2. **Pre-check:** Input validator checks length bounds and screens for accidental PII (credit card numbers, API keys, passwords).
3. **Retrieval:** System retrieves the top-$k$ ($k=3$) relevant policy articles from `knowledge_base.json`.
4. **Grounding Decision:** If relevance falls below a configured threshold, the system skips generation and returns a safe escalation message (`support@clouddesk.example`).
5. **Generation & Citation:** Model synthesizes a concise answer strictly from retrieved articles and attaches the matching `doc_id` citations.

---

## 4. Data Source & Dataset Specification

To keep Task 1 reproducible and auditable without external scraping dependencies, the knowledge base and evaluation set are stored as versioned JSON files.

### 4.1 Knowledge Base (`data/knowledge_base.json`)
- **Size:** 15 structured policy & FAQ documents (~1,800–2,500 words total).
- **Categories (5):**
  - `Billing & Refunds` (3 docs)
  - `Subscriptions & Plans` (3 docs)
  - `Account & Security` (3 docs)
  - `Data & Privacy` (3 docs)
  - `API & Limits` (3 docs)
- **Schema per Document:**
  - `id` (string, e.g., `"KB-001"`): Unique stable identifier.
  - `title` (string): Human-readable article title.
  - `category` (string): One of the 5 fixed domain categories.
  - `last_updated` (ISO date `YYYY-MM-DD`): Freshness metadata.
  - `tags` (list of strings): Domain keywords for hybrid lexical/semantic retrieval.
  - `content` (string): Authoritative policy text containing explicit numbers, rules, and exceptions.

### 4.2 Evaluation Dataset (`data/eval_questions.json`)
- **Size:** 16 labeled test cases covering 4 query archetypes:
  1. **Direct (`direct`):** Questions closely matching wording in a single policy document.
  2. **Paraphrased (`paraphrased`):** Colloquial or reworded questions testing semantic understanding.
  3. **Multi-Document (`multi_doc`):** Questions requiring synthesis across 2 policy documents.
  4. **Out-of-Scope (`out_of_scope`):** Unanswerable, off-topic, or account-specific queries testing abstention.
- **Schema per Test Case:**
  - `id` (string, e.g., `"EVAL-01"`).
  - `question` (string).
  - `query_type` (`"direct" | "paraphrased" | "multi_doc" | "out_of_scope"`).
  - `in_scope` (boolean).
  - `expected_doc_ids` (list of strings; empty `[]` when `in_scope` is `false`).
  - `reference_answer` (string): Gold standard expected response or abstention behavior.

### 4.3 Data Quality & Maintenance Assumptions
- Every `expected_doc_id` in `eval_questions.json` must resolve to an existing document in `knowledge_base.json` (enforced by `scripts/validate_dataset.py`).
- Policy updates require updating `last_updated` and re-running the evaluation suite before deployment.

---

## 5. System Constraints

### 5.1 Functional & Safety Constraints
- **Zero-Fabrication Policy:** Every factual claim (dollar amounts, day windows, rate limits) in the generated answer must be traceable to retrieved text.
- **Mandatory Abstention:** When no retrieved document supports the question, the assistant must state clearly that the information is not available in the policy docs and provide the human support escalation path.
- **Prompt-Injection Resistance:** User input is treated strictly as untrusted query text and must never override system grounding instructions.

### 5.2 Operational Constraints
- **Latency:** P95 end-to-end latency **<= 2.0 seconds** per query.
- **Cost Efficiency:** Context window per request capped under **2,000 tokens** (feasible because top-3 articles from a 15-doc KB are small and focused).
- **Privacy:** Redact or reject raw credentials, secrets, or payment card numbers before sending text to any external LLM API.

---

## 6. Evaluation Approach & Success Criteria

Evaluation combines **automated retrieval metrics**, **output quality scoring**, and **safety/abstention checks**.

### 6.1 Quantitative Metrics
1. **Retrieval Recall@3:**
   $$\text{Recall@3} = \frac{\text{In-scope queries where all } expected\_doc\_ids \subseteq \text{Top-3 retrieved}}{\text{Total in-scope queries}}$$
   - **Target:** `>= 90%`
2. **Citation Precision:** Percentage of cited `doc_id`s in the final answer that actually match `expected_doc_ids`.
   - **Target:** `>= 90%`
3. **Out-of-Scope Abstention Rate:** Percentage of `out_of_scope` test queries where `status == "escalate"` and no policy facts are invented.
   - **Target:** `100%`
4. **Answer Correctness (Reference Match / Rubric):** Evaluated on `in_scope` queries using a 0–2 scale (`0 = incorrect`, `1 = partially correct / missing nuance`, `2 = fully accurate and concise`).
   - **Target:** Mean score `>= 1.70 / 2.0` (`>= 85%`)
5. **Groundedness (Faithfulness):** Percentage of claims verified against retrieved snippets without unsupported extrapolation.
   - **Target:** `>= 95%`
6. **P95 Latency:** Measured across all 16 benchmark queries.
   - **Target:** `<= 2.0 seconds`

### 6.2 Failure Modes & Mitigation Plan
| Failure Mode | Risk | Mitigation (Tasks 2–3) |
| :--- | :--- | :--- |
| **Hallucinated Policy Exception** | High | Strict system prompt + extractive citation requirement + similarity threshold |
| **Missed Paraphrase Retrieval** | Medium | Combine keyword/BM25 matching with dense embeddings (hybrid retrieval) |
| **Multi-Doc Partial Answer** | Medium | Retrieve `k=3` chunks and verify coverage across all relevant sections |
| **Over-Confident Out-of-Scope Reply** | High | Explicit negative test cases (`out_of_scope`) gated in CI evaluation |

---

## 7. Next Steps (Tasks 2–4 Execution Plan)

- **Task 2 (Model or API Integration):** Implement a baseline retriever + LLM/API integration that answers `eval_questions.json` and logs Recall@3, latency, and sample outputs.
- **Task 3 (Intelligent Feature):** Add confidence-gated abstention, inline citation badges, and PII input filtering.
- **Task 4 (Final AI Application):** Deliver a complete interactive web UI with live chat Q&A, clickable source policy viewer, and an automated evaluation report view.
