"""Lightweight, PII-safe session observability and audit logging for CloudDesk AI."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
from typing import Any

from .pipeline import QAResponse


@dataclass(frozen=True)
class AuditEvent:
    """Single sanitized query audit record (never stores raw unredacted PII)."""

    timestamp_utc: str
    sanitized_question: str
    status: str
    confidence: float
    confidence_tier: str
    verified: bool
    citations: list[str]
    backend: str
    latency_ms: float
    warnings: list[str]


def _percentile_95(values: list[float]) -> float:
    """Return 95th percentile of a list of latencies in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


class SessionObservability:
    """Thread-safe in-memory telemetry tracker with optional JSONL audit log export."""

    def __init__(self, max_events: int = 100, log_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._events: deque[AuditEvent] = deque(maxlen=max_events)
        self._log_path = log_path
        self._total_queries = 0
        self._answered_count = 0
        self._escalate_count = 0
        self._invalid_count = 0
        self._guardrail_triggers = 0
        self._pii_redactions = 0
        self._latencies: list[float] = []
        self._confidences: list[float] = []

    def record(self, response: QAResponse) -> AuditEvent:
        """Record a sanitized QAResponse into session metrics and optional JSONL log."""
        verified = bool((response.verification or {}).get("verified", False))
        event = AuditEvent(
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            sanitized_question=response.sanitized_question or "[empty]",
            status=response.status,
            confidence=response.confidence,
            confidence_tier=response.confidence_tier,
            verified=verified,
            citations=[c.doc_id for c in response.citations],
            backend=response.backend,
            latency_ms=response.latency_ms,
            warnings=list(response.warnings),
        )

        with self._lock:
            self._events.appendleft(event)
            self._total_queries += 1
            if response.status == "answered":
                self._answered_count += 1
            elif response.status == "escalate":
                self._escalate_count += 1
            else:
                self._invalid_count += 1

            if "guardrail:" in response.backend:
                self._guardrail_triggers += 1
            if any("Redacted sensitive input" in w for w in response.warnings):
                self._pii_redactions += 1

            self._latencies.append(response.latency_ms)
            self._confidences.append(response.confidence)

        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event)) + "\n")

        return event

    def reset(self) -> None:
        """Clear all recorded session telemetry."""
        with self._lock:
            self._events.clear()
            self._total_queries = 0
            self._answered_count = 0
            self._escalate_count = 0
            self._invalid_count = 0
            self._guardrail_triggers = 0
            self._pii_redactions = 0
            self._latencies.clear()
            self._confidences.clear()

    def snapshot(self) -> dict[str, Any]:
        """Return aggregated metrics and recent sanitized audit events."""
        with self._lock:
            avg_latency = (
                round(sum(self._latencies) / len(self._latencies), 2)
                if self._latencies
                else 0.0
            )
            p95_latency = round(_percentile_95(self._latencies), 2)
            avg_conf = (
                round(sum(self._confidences) / len(self._confidences), 3)
                if self._confidences
                else 0.0
            )
            return {
                "summary": {
                    "total_queries": self._total_queries,
                    "answered_count": self._answered_count,
                    "escalate_count": self._escalate_count,
                    "invalid_count": self._invalid_count,
                    "guardrail_triggers": self._guardrail_triggers,
                    "pii_redactions": self._pii_redactions,
                    "avg_latency_ms": avg_latency,
                    "p95_latency_ms": p95_latency,
                    "avg_confidence": avg_conf,
                },
                "recent_events": [asdict(ev) for ev in self._events],
            }
