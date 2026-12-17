"""Unit and integration tests for the CloudDesk Q&A Task 2 prototype."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_eval import evaluate_pipeline
from src.config import AppConfig, DEFAULT_KB_PATH, load_config
from src.pii_guard import screen_user_query
from src.pipeline import CloudDeskQAPipeline


class _FakeEmbedding:
    def __init__(self, values: list[float]) -> None:
        self.values = values


class _FakeEmbedResponse:
    def __init__(self, count: int) -> None:
        self.embeddings = [_FakeEmbedding([1.0, 0.0, 0.0]) for _ in range(count)]


class _FakeGenResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    def __init__(self, response_payload: dict) -> None:
        self._payload = response_payload
        self.calls: list[dict] = []

    def embed_content(self, model: str, contents: str | list[str]) -> _FakeEmbedResponse:
        count = len(contents) if isinstance(contents, list) else 1
        return _FakeEmbedResponse(count)

    def generate_content(self, model: str, contents: str, config: object) -> _FakeGenResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return _FakeGenResponse(json.dumps(self._payload))


class _FakeGenAIClient:
    def __init__(self, response_payload: dict) -> None:
        self.models = _FakeModels(response_payload)


class TestCloudDeskPrototype(unittest.TestCase):
    """Covers guardrails, offline retrieval/abstention, config, and mocked Gemini API."""

    def test_pii_redaction_strips_api_keys_and_cards(self) -> None:
        fake_key = "AIza" + "TestKeyValue0123456789ABCDEF"
        screened = screen_user_query(f"My key is {fake_key} and card 4111 1111 1111 1111, help?")
        self.assertNotIn(fake_key, screened.sanitized_query)
        self.assertIn("[REDACTED_API_KEY]", screened.sanitized_query)
        self.assertIn("[REDACTED_CARD]", screened.sanitized_query)
        self.assertEqual(set(screened.redactions), {"api_key", "payment_card"})

    def test_validation_rejects_too_short_query(self) -> None:
        pipeline = CloudDeskQAPipeline(config=load_config(mode="offline"))
        res = pipeline.answer_question("hi")
        self.assertEqual(res.status, "invalid")
        self.assertEqual(res.citations, [])

    def test_offline_eval_meets_task1_targets(self) -> None:
        pipeline = CloudDeskQAPipeline(config=load_config(mode="offline"))
        report = evaluate_pipeline(pipeline)
        summary = report["summary"]
        self.assertGreaterEqual(summary["retrieval_recall_at_3"], 0.90)
        self.assertGreaterEqual(summary["citation_precision"], 0.90)
        self.assertEqual(summary["abstention_accuracy"], 1.0)
        self.assertLessEqual(summary["p95_latency_ms"], 2000.0)

    def test_mocked_gemini_integration_end_to_end(self) -> None:
        # Install a minimal stub for `google.genai.types` if google-genai isn't installed in test env.
        created_stub = False
        if "google.genai" not in sys.modules:
            google_pkg = sys.modules.setdefault("google", types.ModuleType("google"))
            genai_mod = types.ModuleType("google.genai")
            types_mod = types.ModuleType("google.genai.types")

            class _StubConfig:
                def __init__(self, **kwargs: object) -> None:
                    self.kwargs = kwargs

            types_mod.GenerateContentConfig = _StubConfig  # type: ignore[attr-defined]
            genai_mod.types = types_mod  # type: ignore[attr-defined]
            google_pkg.genai = genai_mod  # type: ignore[attr-defined]
            sys.modules["google.genai"] = genai_mod
            sys.modules["google.genai.types"] = types_mod
            created_stub = True

        try:
            fake_client = _FakeGenAIClient(
                {
                    "status": "answered",
                    "answer": "First-time subscriptions are eligible for a full refund within 14 calendar days.",
                    "cited_doc_ids": ["KB-001", "KB-999"],  # KB-999 should be filtered out
                }
            )
            cfg = AppConfig(
                gemini_api_key=None,
                mode="gemini",
                kb_path=DEFAULT_KB_PATH,
            )
            pipeline = CloudDeskQAPipeline(config=cfg, genai_client=fake_client)
            res = pipeline.answer_question("Can I get a refund within 10 days on my first Pro plan?")
            self.assertEqual(res.status, "answered")
            self.assertEqual(res.backend, "gemini:gemini-2.5-flash")
            self.assertEqual([c.doc_id for c in res.citations], ["KB-001"])
            self.assertEqual(len(fake_client.models.calls), 1)
        finally:
            if created_stub:
                sys.modules.pop("google.genai.types", None)
                sys.modules.pop("google.genai", None)


if __name__ == "__main__":
    unittest.main()
