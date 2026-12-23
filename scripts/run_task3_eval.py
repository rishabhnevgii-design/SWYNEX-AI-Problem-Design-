"""Run Task 3 intelligent-feature evaluation examples, failure cases, and error-handling checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import AppConfig, DEFAULT_KB_PATH, load_config
from src.pipeline import CloudDeskQAPipeline

DEFAULT_TASK3_EVAL_PATH = ROOT_DIR / "data" / "task3_eval_cases.json"


class _StubEmbedResp:
    def __init__(self, count: int) -> None:
        self.embeddings = [type("_E", (), {"values": [1.0, 0.0, 0.0]})() for _ in range(count)]


class _MockClient:
    """Mock Gemini client for testing hallucination catching and API error fallback."""

    def __init__(self, payload: dict | None = None, raise_error: bool = False) -> None:
        self.models = self
        self._payload = payload or {}
        self._raise_error = raise_error

    def embed_content(self, model: str, contents: str | list[str]) -> _StubEmbedResp:
        count = len(contents) if isinstance(contents, list) else 1
        return _StubEmbedResp(count)

    def generate_content(self, model: str, contents: str, config: object) -> object:
        if self._raise_error:
            raise RuntimeError("Simulated Gemini 503 service unavailable")
        return type("_R", (), {"text": json.dumps(self._payload)})()


def _ensure_google_genai_stub() -> bool:
    """Provide minimal google.genai.types stub when running without google-genai installed."""
    if "google.genai" in sys.modules:
        return False
    google_pkg = sys.modules.setdefault("google", types.ModuleType("google"))
    genai_mod = types.ModuleType("google.genai")
    types_mod = types.ModuleType("google.genai.types")
    types_mod.GenerateContentConfig = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    genai_mod.types = types_mod  # type: ignore[attr-defined]
    google_pkg.genai = genai_mod  # type: ignore[attr-defined]
    sys.modules["google.genai"] = genai_mod
    sys.modules["google.genai.types"] = types_mod
    return True


def run_task3_suite(eval_path: Path = DEFAULT_TASK3_EVAL_PATH) -> dict:
    """Execute all Task 3 evaluation, failure-case, and error-handling scenarios."""
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    offline_pipeline = CloudDeskQAPipeline(config=load_config(mode="offline"))
    created_stub = _ensure_google_genai_stub()

    results: list[dict] = []
    try:
        for item in cases:
            if "mock_gemini_payload" in item or item.get("simulate_gemini_error"):
                client = _MockClient(
                    payload=item.get("mock_gemini_payload"),
                    raise_error=bool(item.get("simulate_gemini_error")),
                )
                cfg = AppConfig(gemini_api_key=None, mode="gemini", kb_path=DEFAULT_KB_PATH)
                pipe = CloudDeskQAPipeline(config=cfg, genai_client=client)
            else:
                pipe = offline_pipeline

            res = pipe.answer_question(item["question"], history=item.get("history"))
            cited_ids = [c.doc_id for c in res.citations]
            ver_flag = bool((res.verification or {}).get("verified", False))

            status_ok = res.status == item["expected_status"]
            docs_ok = set(item["expected_doc_ids"]).issubset(set(cited_ids))
            forbidden_ok = not (set(item.get("forbidden_doc_ids", [])) & set(cited_ids))
            ver_ok = ver_flag == item["expect_verified"]
            passed = status_ok and docs_ok and forbidden_ok and ver_ok

            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "description": item["description"],
                    "question": item["question"],
                    "status": res.status,
                    "confidence": res.confidence,
                    "confidence_tier": res.confidence_tier,
                    "cited_doc_ids": cited_ids,
                    "verified": ver_flag,
                    "backend": res.backend,
                    "warnings": res.warnings,
                    "answer": res.answer,
                    "passed": passed,
                }
            )
    finally:
        if created_stub:
            sys.modules.pop("google.genai.types", None)
            sys.modules.pop("google.genai", None)

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": len(results) - passed_count,
        },
        "cases": results,
    }


def main() -> int:
    """CLI entry point for Task 3 evaluation suite."""
    parser = argparse.ArgumentParser(description="Run Task 3 intelligent feature evaluation suite")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output file")
    args = parser.parse_args()

    report = run_task3_suite()
    summary = report["summary"]
    print("CloudDesk Q&A — Task 3 Evaluation & Failure-Case Suite")
    print(f"Passed: {summary['passed']}/{summary['total']}\n")
    for case in report["cases"]:
        tag = "PASS" if case["passed"] else "FAIL"
        print(
            f"[{tag}] {case['id']} ({case['category']})\n"
            f"  Status={case['status']} | Confidence={case['confidence']} ({case['confidence_tier']}) | "
            f"Citations={case['cited_doc_ids']} | Backend={case['backend']}\n"
            f"  Note: {case['description']}"
        )
        if case["warnings"]:
            print(f"  Warnings: {'; '.join(case['warnings'])}")
        print()

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved Task 3 report to {args.output}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
