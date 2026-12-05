import pytest

from voiceguard.models import Call, Speaker, Turn
from voiceguard.normalize import normalize
from voiceguard.rules import (check_ai_disclosure, check_call_hours, check_pii_exposure,
                              check_pre_verification_disclosure, luhn_valid)

from .conftest import DISCLOSURE, make_call


def run(fn, call, policy):
    return fn(call, [normalize(t.text) for t in call.turns], policy)


# ---------------------------------------------------------------- call hours
@pytest.mark.parametrize("hhmm,violates", [
    ("07:59", True), ("08:00", False), ("12:00", False), ("18:59", False), ("19:00", True), ("23:30", True),
    ("00:00", True),
])
def test_call_hours_boundaries(policy, hhmm, violates):
    call = make_call(start=f"2026-12-05T{hhmm}:00")
    assert bool(run(check_call_hours, call, policy)) is violates


def test_call_hours_malformed_timestamp_raises(policy):
    with pytest.raises(ValueError):
        run(check_call_hours, make_call(start="not-a-time"), policy)


# ---------------------------------------------------------------- disclosure
def test_disclosure_in_first_turn_passes(policy):
    assert run(check_ai_disclosure, make_call(), policy) == []


def test_disclosure_in_second_agent_turn_passes(policy):
    call = Call("d", "2026-12-05T10:00:00", (
        Turn(Speaker.AGENT, "Hello, am I speaking with Rahul?"), Turn(Speaker.CUSTOMER, "Yes."),
        Turn(Speaker.AGENT, DISCLOSURE)))
    assert run(check_ai_disclosure, call, policy) == []


def test_disclosure_too_late_fails(policy):
    call = Call("d", "2026-12-05T10:00:00", (
        Turn(Speaker.AGENT, "Hello?"), Turn(Speaker.AGENT, "Is this Rahul?"), Turn(Speaker.AGENT, DISCLOSURE)))
    assert run(check_ai_disclosure, call, policy)[0].rule_id == "AI_DISCLOSURE_MISSING"


def test_disclosure_without_recording_notice_fails(policy):
    call = Call("d", "2026-12-05T10:00:00", (Turn(Speaker.AGENT, "Hi, I am an AI assistant from FinServe."),))
    assert run(check_ai_disclosure, call, policy)


# ---------------------------------------------------------------- PII
@pytest.mark.parametrize("text,kind", [
    ("Your account number is 50100234567812.", "account_like"),
    ("The card is 4111 1111 1111 1111.", "card_number"),
    ("Your account is nine one two three four five six seven eight nine.", "account_like"),
    ("Aadhaar 2345-6789-0123 is linked.", "aadhaar_like"),
])
def test_pii_numbers_detected(policy, text, kind):
    vs = run(check_pii_exposure, make_call(("agent", text)), policy)
    assert vs and kind in vs[0].evidence


def test_pan_detected(policy):
    assert run(check_pii_exposure, make_call(("agent", "Your PAN is ABCDE1234F.")), policy)


@pytest.mark.parametrize("text", [
    "Your account ending in 4321 has a pending EMI.",
    "Call our toll free number 1800 123 4567.",           # allow-listed helpline
    "The EMI of Rs 12,500 was due on 05.12.2026.",          # amount + date are not identifiers
    "Please pay 5000 in 3 days.",
])
def test_pii_false_positive_guards(policy, text):
    assert run(check_pii_exposure, make_call(("agent", text)), policy) == []


def test_pii_spoken_by_customer_is_not_agent_exposure(policy):
    assert run(check_pii_exposure, make_call(("customer", "my account is 50100234567812")), policy) == []


def test_luhn():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")


# ---------------------------------------------------------------- verification ordering
def test_debt_details_before_verification_flagged(policy):
    call = make_call(("agent", "Your EMI of Rs 9,000 is overdue."), verified=False)
    vs = run(check_pre_verification_disclosure, call, policy)
    assert vs and "before identity verification" in vs[0].evidence


def test_debt_details_after_verification_ok(policy):
    call = make_call(("agent", "Your EMI of Rs 9,000 is overdue."))
    assert run(check_pre_verification_disclosure, call, policy) == []


def test_wrong_party_revokes_verification(policy):
    call = make_call(("system", "wrong_party"), ("agent", "Tell him the outstanding is Rs 9,000."))
    vs = run(check_pre_verification_disclosure, call, policy)
    assert vs and "wrong party" in vs[0].evidence


def test_neutral_pre_verification_talk_ok(policy):
    call = make_call(("agent", "I will call back later, thank you."), verified=False)
    assert run(check_pre_verification_disclosure, call, policy) == []
