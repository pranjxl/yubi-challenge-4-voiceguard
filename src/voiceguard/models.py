"""Core immutable data types shared by every layer of the auditor."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"  # platform events, e.g. "identity_verified"


class Severity(str, Enum):
    CRITICAL = "critical"  # regulatory breach -> call FAILS
    HIGH = "high"          # policy breach -> call FAILS
    MEDIUM = "medium"      # quality issue -> logged, call still PASSES
    INFO = "info"          # signal only (e.g. injection attempt by customer)


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_REVIEW = "NEEDS_REVIEW"  # uncertain or a checker crashed: never silently PASS


FAILING_SEVERITIES = {Severity.CRITICAL, Severity.HIGH}


@dataclass(frozen=True)
class Turn:
    speaker: Speaker
    text: str
    offset_s: float = 0.0
    event: Optional[str] = None  # only for SYSTEM turns


@dataclass(frozen=True)
class Call:
    call_id: str
    start_local: str  # ISO-8601 local time of the *callee*, e.g. "2026-12-05T10:30:00"
    turns: tuple[Turn, ...]
    language: str = "en"
    campaign: str = "collections"

    def content_hash(self) -> str:
        """Stable hash of the call content; used to detect a call_id re-used with different content."""
        payload = {
            "start": self.start_local,
            "turns": [[t.speaker.value, t.text, t.offset_s, t.event] for t in self.turns],
            "lang": self.language,
            "campaign": self.campaign,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    @staticmethod
    def from_dict(d: dict) -> "Call":
        return Call(
            call_id=str(d["call_id"]),
            start_local=d["start_local"],
            turns=tuple(
                Turn(Speaker(t["speaker"]), t.get("text", ""), float(t.get("offset_s", 0.0)), t.get("event"))
                for t in d["turns"]
            ),
            language=d.get("language", "en"),
            campaign=d.get("campaign", "collections"),
        )

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "start_local": self.start_local,
            "language": self.language,
            "campaign": self.campaign,
            "turns": [
                {"speaker": t.speaker.value, "text": t.text, "offset_s": t.offset_s, "event": t.event}
                for t in self.turns
            ],
        }


@dataclass(frozen=True, order=True)
class Violation:
    rule_id: str
    severity: Severity
    turn_index: int  # -1 = whole-call violation
    layer: str       # "rule" | "semantic" | "llm"
    evidence: str = ""
    confidence: float = 1.0


@dataclass
class Verdict:
    call_id: str
    content_hash: str
    status: Status
    violations: list[Violation] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "content_hash": self.content_hash,
            "status": self.status.value,
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "severity": v.severity.value,
                    "turn_index": v.turn_index,
                    "layer": v.layer,
                    "evidence": v.evidence,
                    "confidence": round(v.confidence, 4),
                }
                for v in self.violations
            ],
            "review_reasons": list(self.review_reasons),
        }
