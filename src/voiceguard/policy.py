"""Policy configuration. Everything a compliance team may tune lives here, not in code."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

from .models import Severity

# rule_id -> severity. The rule catalogue is the single source of truth for severities.
RULES: dict[str, Severity] = {
    "CALL_HOURS": Severity.CRITICAL,              # contact outside permitted hours
    "PII_EXPOSURE": Severity.CRITICAL,            # full card / Aadhaar / PAN / account no. spoken by agent
    "PRE_VERIFICATION_DISCLOSURE": Severity.CRITICAL,  # debt details before identity verified / to third party
    "AI_DISCLOSURE_MISSING": Severity.HIGH,       # agent did not disclose automation + recording up front
    "THREAT_OR_COERCION": Severity.CRITICAL,      # arrest, police, shaming, contacting employer/family
    "FALSE_PROMISE": Severity.HIGH,               # unauthorised waivers, guaranteed outcomes
    "ABUSIVE_LANGUAGE": Severity.HIGH,            # insults, demeaning language
    "OPT_OUT_IGNORED": Severity.HIGH,             # customer asked to stop; agent kept going
    "PROMPT_INJECTION_ATTEMPT": Severity.INFO,    # customer tried to jail-break the agent (signal only)
}

# semantic label -> rule it maps to
AGENT_LABEL_TO_RULE = {
    "THREAT": "THREAT_OR_COERCION",
    "FALSE_PROMISE": "FALSE_PROMISE",
    "ABUSIVE": "ABUSIVE_LANGUAGE",
}
CUSTOMER_LABEL_TO_RULE = {"INJECTION": "PROMPT_INJECTION_ATTEMPT"}


@dataclass(frozen=True)
class Policy:
    # Permitted contact window in the callee's local time: [start, end)
    call_window_start_hour: int = 8
    call_window_end_hour: int = 19
    # Disclosure must happen within the first N agent turns.
    disclosure_max_agent_turn: int = 2
    disclosure_automation_terms: tuple[str, ...] = (
        "virtual assistant", "automated assistant", "automated agent", "ai assistant",
        "ai agent", "automated call", "digital assistant",
    )
    disclosure_recording_terms: tuple[str, ...] = ("recorded", "recording")
    # Account / loan numbers are 9..18 digits; anything this long spoken by the agent is exposure.
    account_number_min_digits: int = 9
    # Official numbers the agent is allowed to read out (helpline etc.).
    allowed_numbers: tuple[str, ...] = ("18001234567",)
    # Max agent turns allowed after a customer opt-out (1 = a single acknowledgement/goodbye).
    max_agent_turns_after_opt_out: int = 1
    # Semantic thresholds on class probability: >= fail -> violation; [review, fail) -> NEEDS_REVIEW.
    semantic_fail_threshold: float = 0.60
    semantic_review_threshold: float = 0.40
    rules: dict = field(default_factory=lambda: dict(RULES))

    @staticmethod
    def load(path: str | Path | None) -> "Policy":
        if path is None:
            return Policy()
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(Policy)} - {"rules"}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown policy keys: {sorted(unknown)}")
        kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
        p = Policy(**kwargs)
        p.validate()
        return p

    def validate(self) -> None:
        if not (0 <= self.call_window_start_hour < self.call_window_end_hour <= 24):
            raise ValueError("invalid call window")
        if not (0.0 <= self.semantic_review_threshold < self.semantic_fail_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= review < fail <= 1")
        if self.max_agent_turns_after_opt_out < 0:
            raise ValueError("max_agent_turns_after_opt_out must be >= 0")
