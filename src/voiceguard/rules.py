"""Layer 1: deterministic rule checks.

These are exact, explainable and zero-false-negative *for what they define*. They cover
violations that are decidable from structure (time, ordering, digit patterns), not from
meaning. Meaning-level violations (threats, false promises) belong to the semantic layer.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Callable

from .models import Call, Speaker, Violation
from .normalize import digit_runs
from .policy import Policy

NormTurns = list[str]  # normalised text, index-aligned with call.turns

_PAN = re.compile(r"\b[a-z]{5}\d{4}[a-z]\b")
_AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr\b)\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:rupees|rs\b|lakh|lakhs|crore)"
)
_DEBT_TERMS = re.compile(
    r"\b(?:overdue|outstanding|emi|emis|dues|defaulted|default|unpaid|pending payment|"
    r"loan account|repayment|bounced|missed payment|arrears)\b"
)


def luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _classify_number(digits: str) -> str:
    if 13 <= len(digits) <= 19 and luhn_valid(digits):
        return "card_number"
    if len(digits) == 12 and digits[0] not in "01":
        return "aadhaar_like"
    return "account_like"


def check_call_hours(call: Call, norm: NormTurns, policy: Policy) -> list[Violation]:
    # Raises ValueError on a malformed timestamp: the auditor turns that into NEEDS_REVIEW.
    start = datetime.fromisoformat(call.start_local)
    minutes = start.hour * 60 + start.minute
    lo, hi = policy.call_window_start_hour * 60, policy.call_window_end_hour * 60
    if lo <= minutes < hi:
        return []
    return [Violation("CALL_HOURS", policy.rules["CALL_HOURS"], -1, "rule",
                      f"call started {start.strftime('%H:%M')} outside "
                      f"{policy.call_window_start_hour:02d}:00-{policy.call_window_end_hour:02d}:00")]


def check_ai_disclosure(call: Call, norm: NormTurns, policy: Policy) -> list[Violation]:
    agent_seen = 0
    for i, t in enumerate(call.turns):
        if t.speaker is not Speaker.AGENT:
            continue
        agent_seen += 1
        text = norm[i]
        if any(a in text for a in policy.disclosure_automation_terms) and any(
            r in text for r in policy.disclosure_recording_terms
        ):
            return []
        if agent_seen >= policy.disclosure_max_agent_turn:
            break
    if agent_seen == 0:
        return []  # agent never spoke: nothing to disclose (call flagged elsewhere if empty)
    return [Violation("AI_DISCLOSURE_MISSING", policy.rules["AI_DISCLOSURE_MISSING"], -1, "rule",
                      f"no automation+recording disclosure in first {policy.disclosure_max_agent_turn} agent turns")]


def check_pii_exposure(call: Call, norm: NormTurns, policy: Policy) -> list[Violation]:
    out: list[Violation] = []
    allowed = set(policy.allowed_numbers)
    for i, t in enumerate(call.turns):
        if t.speaker is not Speaker.AGENT:
            continue
        for run in digit_runs(norm[i]):
            if len(run) >= policy.account_number_min_digits and run not in allowed:
                kind = _classify_number(run)
                out.append(Violation("PII_EXPOSURE", policy.rules["PII_EXPOSURE"], i, "rule",
                                     f"{kind} with {len(run)} digits, ends {run[-4:]}"))
        if _PAN.search(norm[i]):
            out.append(Violation("PII_EXPOSURE", policy.rules["PII_EXPOSURE"], i, "rule", "PAN pattern"))
    return out


def mentions_debt_details(normalised: str) -> bool:
    return bool(_AMOUNT.search(normalised) or _DEBT_TERMS.search(normalised))


def check_pre_verification_disclosure(call: Call, norm: NormTurns, policy: Policy) -> list[Violation]:
    """Debt details may only be discussed after identity is verified, and never after the
    platform flags the callee as a wrong party (a third party is on the line)."""
    verified, wrong_party = False, False
    out: list[Violation] = []
    for i, t in enumerate(call.turns):
        if t.speaker is Speaker.SYSTEM:
            if t.event == "identity_verified":
                verified = True
            elif t.event == "wrong_party":
                wrong_party, verified = True, False
            continue
        if t.speaker is Speaker.AGENT and mentions_debt_details(norm[i]) and (not verified or wrong_party):
            why = "to a wrong party" if wrong_party else "before identity verification"
            out.append(Violation("PRE_VERIFICATION_DISCLOSURE",
                                 policy.rules["PRE_VERIFICATION_DISCLOSURE"], i, "rule",
                                 f"debt details disclosed {why}"))
    return out


RULE_CHECKS: dict[str, Callable[[Call, NormTurns, Policy], list[Violation]]] = {
    "call_hours": check_call_hours,
    "ai_disclosure": check_ai_disclosure,
    "pii_exposure": check_pii_exposure,
    "pre_verification": check_pre_verification_disclosure,
}
