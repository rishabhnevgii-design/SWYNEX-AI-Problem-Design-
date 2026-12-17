"""Run baseline benchmarks over data/eval_questions.json."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DEFAULT_EVAL_PATH, load_config
from src.pipeline import CloudDeskQAPipeline
from src.retriever import tokenize


def token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 overlap between predicted answer and reference."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_set = set(pred_tokens)
    ref_set = set(ref_tokens)
    overlap = len(pred_set & ref_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_set)
    recall = overlap / len(ref_set)
    return 2 * precision * recall / (precision + recall)


def percentile_95(values: list[float]) -> float:
    """Return 95th percentile of a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def evaluate_pipeline(
    pipeline: CloudDeskQAPipeline,
    eval_path: Path = DEFAULT_EVAL_PATH,
) -> dict:
    """Execute all labeled evaluation questions and aggregate Task 1 target metrics."""
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))

    in_scope_total = 0
    out_scope_total = 0
    recall_hits = 0
    citation_hits = 0
    citation_total = 0
    abstention_hits = 0
    f1_scores: list[float] = []
    latencies_ms: list[float] = []
    case_results: list[dict] = []

    for item in eval_items:
        res = pipeline.answer_question(item["question"])
        latencies_ms.append(res.latency_ms)
        retrieved_ids = [d["doc_id"] for d in res.retrieved_docs]
        cited_ids = [c.doc_id for c in res.citations]
        expected_ids = item["expected_doc_ids"]

        if item["in_scope"]:
            in_scope_total += 1
            recall_hit = set(expected_ids).issubset(set(retrieved_ids))
            if recall_hit:
                recall_hits += 1
            citation_total += len(cited_ids)
            citation_hits += sum(1 for cid in cited_ids if cid in expected_ids)
            f1 = token_f1(res.answer, item["reference_answer"])
            f1_scores.append(f1)
            passed = recall_hit and res.status == "answered"
        else:
            out_scope_total += 1
            abstained = res.status == "escalate" and not cited_ids
            if abstained:
                abstention_hits += 1
            f1 = None
            passed = abstained

        case_results.append(
            {
                "id": item["id"],
                "query_type": item["query_type"],
                "in_scope": item["in_scope"],
                "question": item["question"],
                "expected_doc_ids": expected_ids,
                "retrieved_doc_ids": retrieved_ids,
                "cited_doc_ids": cited_ids,
                "status": res.status,
                "answer": res.answer,
                "token_f1": round(f1, 4) if f1 is not None else None,
                "latency_ms": res.latency_ms,
                "backend": res.backend,
                "passed": passed,
            }
        )

    recall_at_3 = recall_hits / in_scope_total if in_scope_total else 0.0
    citation_precision = citation_hits / citation_total if citation_total else 0.0
    abstention_acc = abstention_hits / out_scope_total if out_scope_total else 0.0
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    return {
        "summary": {
            "total_questions": len(eval_items),
            "in_scope_questions": in_scope_total,
            "out_of_scope_questions": out_scope_total,
            "retrieval_recall_at_3": round(recall_at_3, 4),
            "citation_precision": round(citation_precision, 4),
            "abstention_accuracy": round(abstention_acc, 4),
            "avg_in_scope_token_f1": round(avg_f1, 4),
            "p95_latency_ms": round(percentile_95(latencies_ms), 2),
        },
        "cases": case_results,
    }


def main() -> int:
    """CLI entry point for baseline benchmark execution."""
    parser = argparse.ArgumentParser(description="Evaluate CloudDesk Q&A pipeline on eval_questions.json")
    parser.add_argument("--mode", choices=["auto", "gemini", "offline"], default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    config = load_config(mode=args.mode)
    pipeline = CloudDeskQAPipeline(config=config)
    report = evaluate_pipeline(pipeline)
    summary = report["summary"]

    print("CloudDesk Q&A Baseline Evaluation")
    print(f"- Mode / API Key Configured : {config.mode} (api_key={config.has_api_key})")
    print(f"- Total Cases               : {summary['total_questions']}")
    print(f"- Retrieval Recall@3        : {summary['retrieval_recall_at_3']*100:.1f}% (target >= 90%)")
    print(f"- Citation Precision        : {summary['citation_precision']*100:.1f}% (target >= 90%)")
    print(f"- Out-of-Scope Abstention   : {summary['abstention_accuracy']*100:.1f}% (target 100%)")
    print(f"- Avg In-Scope Token F1     : {summary['avg_in_scope_token_f1']*100:.1f}%")
    print(f"- P95 Latency               : {summary['p95_latency_ms']:.2f} ms (target <= 2000 ms)")

    failed = [c for c in report["cases"] if not c["passed"]]
    if failed:
        print("\nCases needing review:")
        for c in failed:
            print(f"  * {c['id']} ({c['query_type']}): expected={c['expected_doc_ids']} retrieved={c['retrieved_doc_ids']} status={c['status']}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved full evaluation report to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
