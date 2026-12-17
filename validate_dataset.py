"""Validate schema and referential integrity for the Task 1 Q&A dataset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_PATH = ROOT_DIR / "data" / "knowledge_base.json"
EVAL_PATH = ROOT_DIR / "data" / "eval_questions.json"

REQUIRED_KB_FIELDS = {"id", "title", "category", "last_updated", "tags", "content"}
REQUIRED_EVAL_FIELDS = {
    "id",
    "question",
    "query_type",
    "in_scope",
    "expected_doc_ids",
    "reference_answer",
}
VALID_QUERY_TYPES = {"direct", "paraphrased", "multi_doc", "out_of_scope"}


def load_json(path: Path) -> list[dict]:
    """Load a JSON array from disk and verify its top-level type."""
    if not path.exists():
        raise FileNotFoundError(f"Missing required dataset file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty JSON list in {path}")
    return data


def validate_knowledge_base(kb_docs: list[dict]) -> set[str]:
    """Validate knowledge base entries and return the set of document IDs."""
    seen_ids: set[str] = set()
    for idx, doc in enumerate(kb_docs):
        missing = REQUIRED_KB_FIELDS - set(doc.keys())
        if missing:
            raise ValueError(f"KB entry {idx} missing fields: {sorted(missing)}")
        doc_id = doc["id"]
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate KB id found: {doc_id}")
        if not isinstance(doc["tags"], list) or not doc["tags"]:
            raise ValueError(f"KB entry {doc_id} must have a non-empty tags list")
        if not isinstance(doc["content"], str) or len(doc["content"].strip()) < 20:
            raise ValueError(f"KB entry {doc_id} content is too short")
        seen_ids.add(doc_id)
    return seen_ids


def validate_eval_questions(eval_items: list[dict], valid_doc_ids: set[str]) -> None:
    """Validate evaluation questions and check every expected_doc_id exists."""
    seen_ids: set[str] = set()
    for idx, item in enumerate(eval_items):
        missing = REQUIRED_EVAL_FIELDS - set(item.keys())
        if missing:
            raise ValueError(f"Eval entry {idx} missing fields: {sorted(missing)}")
        eval_id = item["id"]
        if eval_id in seen_ids:
            raise ValueError(f"Duplicate eval id found: {eval_id}")
        seen_ids.add(eval_id)

        if item["query_type"] not in VALID_QUERY_TYPES:
            raise ValueError(f"{eval_id} has invalid query_type: {item['query_type']}")
        if not isinstance(item["in_scope"], bool):
            raise ValueError(f"{eval_id} field 'in_scope' must be boolean")

        expected_ids = item["expected_doc_ids"]
        if not isinstance(expected_ids, list):
            raise ValueError(f"{eval_id} expected_doc_ids must be a list")

        if item["in_scope"] and not expected_ids:
            raise ValueError(f"{eval_id} is in_scope=True but expected_doc_ids is empty")
        if not item["in_scope"] and expected_ids:
            raise ValueError(f"{eval_id} is in_scope=False but expected_doc_ids is non-empty")

        unknown_refs = set(expected_ids) - valid_doc_ids
        if unknown_refs:
            raise ValueError(f"{eval_id} references unknown KB IDs: {sorted(unknown_refs)}")


def main() -> int:
    """Run all dataset checks and print a concise summary."""
    kb_docs = load_json(KB_PATH)
    eval_items = load_json(EVAL_PATH)

    doc_ids = validate_knowledge_base(kb_docs)
    validate_eval_questions(eval_items, doc_ids)

    category_counts = Counter(doc["category"] for doc in kb_docs)
    query_type_counts = Counter(item["query_type"] for item in eval_items)
    in_scope_count = sum(1 for item in eval_items if item["in_scope"])
    out_of_scope_count = len(eval_items) - in_scope_count

    print("Dataset validation PASSED")
    print(f"- Knowledge Base documents: {len(kb_docs)}")
    for category, count in sorted(category_counts.items()):
        print(f"  * {category}: {count}")
    print(f"- Evaluation questions: {len(eval_items)} ({in_scope_count} in-scope, {out_of_scope_count} out-of-scope)")
    for qtype, count in sorted(query_type_counts.items()):
        print(f"  * {qtype}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
