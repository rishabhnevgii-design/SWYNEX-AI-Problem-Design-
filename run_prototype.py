"""Interactive and batch CLI for the CloudDesk Support Knowledge Q&A prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_config
from src.pipeline import CloudDeskQAPipeline, QAResponse


def format_response_text(result: QAResponse) -> str:
    """Render a QAResponse in a readable terminal layout."""
    lines = [
        f"Question : {result.question}",
        f"Status   : {result.status.upper()}  (backend={result.backend}, latency={result.latency_ms:.2f} ms)",
        f"Answer   : {result.answer}",
    ]
    if result.citations:
        cites = ", ".join(f"{c.doc_id} ({c.title})" for c in result.citations)
        lines.append(f"Citations: {cites}")
    else:
        lines.append("Citations: None")
    if result.retrieved_docs:
        top_str = ", ".join(f"{d['doc_id']}:{d['score']:.3f}" for d in result.retrieved_docs)
        lines.append(f"Top-K    : {top_str}")
    if result.warnings:
        lines.append(f"Warnings : {'; '.join(result.warnings)}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="CloudDesk Support Knowledge Q&A Prototype (Task 2: Model/API Integration)"
    )
    parser.add_argument("-q", "--question", type=str, help="Ask a single support question.")
    parser.add_argument(
        "--samples",
        type=Path,
        help="Path to a JSON file containing sample questions (list of strings or objects with 'question').",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to save structured JSON responses when running --samples.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "gemini", "offline"],
        default=None,
        help="Execution backend: 'auto' uses Gemini when GEMINI_API_KEY is set, else offline fallback.",
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON output.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive Q&A loop.",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for CLI execution."""
    args = parse_args()
    config = load_config(mode=args.mode)
    pipeline = CloudDeskQAPipeline(config=config)

    if args.question:
        res = pipeline.answer_question(args.question)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(format_response_text(res))
        return 0

    if args.samples:
        raw_samples = json.loads(args.samples.read_text(encoding="utf-8"))
        outputs = []
        for idx, item in enumerate(raw_samples, start=1):
            question = item if isinstance(item, str) else item["question"]
            res = pipeline.answer_question(question)
            payload = res.to_dict()
            if isinstance(item, dict) and "label" in item:
                payload["label"] = item["label"]
            outputs.append(payload)
            if not args.json:
                print(f"--- Sample {idx} ---")
                print(format_response_text(res))
                print()

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {len(outputs)} sample outputs to {args.output}")
        elif args.json:
            print(json.dumps(outputs, indent=2))
        return 0

    # Interactive mode (default if no --question or --samples passed)
    print(f"CloudDesk Q&A Interactive CLI (mode={config.mode}, api_key_configured={config.has_api_key})")
    print("Type a support question, or 'exit' to quit.\n")
    while True:
        try:
            user_input = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break
        res = pipeline.answer_question(user_input)
        print()
        print(format_response_text(res))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
