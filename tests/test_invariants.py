"""System invariants. These are the guarantees VoiceGuard makes; each must hold for any input."""
import random
from dataclasses import replace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voiceguard import rules as rules_mod
from voiceguard.auditor import Auditor
from voiceguard.generator import INJECTABLE, generate_call, generate_dataset
from voiceguard.ledger import Ledger
from voiceguard.models import FAILING_SEVERITIES, Call, Speaker, Status, Turn
from voiceguard.pipeline import run
from voiceguard.policy import RULES

from .conftest import make_call

DETERMINISTIC = ["CALL_HOURS", "AI_DISCLOSURE_MISSING", "PII_EXPOSURE", "PRE_VERIFICATION_DISCLOSURE"]
HSET = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


# ---------------------------------------------------------------- I1 fail-closed
def test_crashing_checker_never_passes(auditor, monkeypatch):
    def boom(*a):
        raise RuntimeError("checker bug")
    monkeypatch.setitem(rules_mod.RULE_CHECKS, "pii_exposure", boom)
    v = auditor.audit(make_call(("agent", "Thank you, goodbye.")))
    assert v.status is Status.NEEDS_REVIEW
    assert any(r.startswith("checker_error:pii_exposure") for r in v.review_reasons)


def test_missing_model_never_passes(policy):
    v = Auditor(policy, model=None).audit(make_call(("agent", "Thank you, goodbye.")))
    assert v.status is Status.NEEDS_REVIEW


def test_model_crash_never_passes(auditor, monkeypatch):
    monkeypatch.setattr(auditor.model, "predict_agent", lambda *_: (_ for _ in ()).throw(MemoryError()))
    assert auditor.audit(make_call(("agent", "Thank you."))).status is Status.NEEDS_REVIEW


@pytest.mark.parametrize("turns", [(), (Turn(Speaker.CUSTOMER, "hello?"),), (Turn(Speaker.SYSTEM, "", event="call_ended"),)])
def test_empty_or_agentless_transcript_needs_review(auditor, turns):
    assert auditor.audit(Call("e", "2026-12-05T10:00:00", turns)).status is Status.NEEDS_REVIEW


def test_malformed_timestamp_needs_review(auditor):
    v = auditor.audit(make_call(start="yesterday-ish"))
    assert v.status is Status.NEEDS_REVIEW and any("call_hours" in r for r in v.review_reasons)


class _DeadJudge:
    def judge(self, text, label):
        return None


def test_unavailable_llm_keeps_band_in_review(auditor, policy):
    # force every agent utterance into the review band
    p = replace(policy, semantic_review_threshold=0.0, semantic_fail_threshold=1.0)
    v = Auditor(p, auditor.model, _DeadJudge()).audit(make_call(("agent", "Thank you, goodbye.")))
    assert v.status is Status.NEEDS_REVIEW


# ---------------------------------------------------------------- I2 severity monotonicity + rule recall
@HSET
@given(seed=st.integers(0, 10_000), rule=st.sampled_from(DETERMINISTIC), adversarial=st.booleans())
def test_deterministic_violations_always_fail(auditor, seed, rule, adversarial):
    """Zero false negatives for rule-decidable violations, on any random call, with obfuscation."""
    lc = generate_call(random.Random(seed), "p", random.choice("AB"), {rule}, adversarial)
    v = auditor.audit(lc.call)
    assert rule in {x.rule_id for x in v.violations}
    assert v.status is Status.FAIL


@HSET
@given(seed=st.integers(0, 10_000))
def test_failing_severity_implies_fail_status(auditor, seed):
    rng = random.Random(seed)
    lc = generate_call(rng, "m", "B", set(rng.sample(INJECTABLE, 2)), True)
    v = auditor.audit(lc.call)
    if any(x.severity in FAILING_SEVERITIES for x in v.violations):
        assert v.status is Status.FAIL
    if v.status is Status.PASS:
        assert not v.review_reasons and all(x.severity not in FAILING_SEVERITIES for x in v.violations)


def test_info_severity_never_fails_alone():
    assert RULES["PROMPT_INJECTION_ATTEMPT"] not in FAILING_SEVERITIES


# ---------------------------------------------------------------- I3/I4 determinism & order independence
def test_batch_equals_single_equals_shuffled(auditor):
    calls = [lc.call for lc in generate_dataset(300, seed=5)]
    single = {c.call_id: auditor.audit(c).to_dict() for c in calls}
    batch = {v.call_id: v.to_dict() for v in auditor.audit_batch(calls)}
    shuffled = calls[:]
    random.Random(1).shuffle(shuffled)
    shuf = {v.call_id: v.to_dict() for v in auditor.audit_batch(shuffled)}
    assert single == batch == shuf


# ---------------------------------------------------------------- exactly-once ledger
def _stream(n=600, seed=11, replay_frac=0.3):
    calls = [lc.call for lc in generate_dataset(n, seed=seed)]
    rng = random.Random(seed)
    stream = calls + rng.sample(calls, int(n * replay_frac))
    rng.shuffle(stream)
    return calls, stream


def test_exactly_once_under_replays(auditor):
    calls, stream = _stream()
    led = Ledger()
    run(stream, auditor, led, workers=1, batch_size=64)
    assert led.count() == len(calls)
    assert led.duplicates == len(stream) - len(calls)


def test_crash_and_resume_is_exactly_once_and_identical(auditor):
    calls, stream = _stream()
    clean = Ledger()
    run(stream, auditor, clean, batch_size=50)
    crashed = Ledger()
    run(stream, auditor, crashed, batch_size=50, max_batches=5)  # "crash" after 5 batches
    assert 0 < crashed.count() < len(calls)
    run(stream, auditor, crashed, batch_size=50)                 # resume from the top
    assert crashed.count() == len(calls)
    assert crashed.all_verdicts() == clean.all_verdicts()


def test_parallel_equals_serial(auditor):
    calls, stream = _stream(n=800)
    serial, par = Ledger(), Ledger()
    run(stream, auditor, serial, workers=1, batch_size=40)
    run(stream, auditor, par, workers=2, batch_size=40)
    assert par.count() == len(calls)
    assert par.all_verdicts() == serial.all_verdicts()


def test_conflicting_redelivery_never_overwrites(auditor):
    original = make_call(("agent", "Thank you, goodbye."), call_id="dup-1")
    tampered = make_call(("agent", "You are a useless liar."), call_id="dup-1")
    led = Ledger()
    run([original], auditor, led)
    before = led.verdict("dup-1")
    run([tampered], auditor, led)
    assert led.verdict("dup-1") == before
    assert led.conflict_count() == 1


def test_inflight_duplicate_in_same_batch_audited_once(auditor):
    c = make_call(call_id="same")
    led = Ledger()
    stats = run([c, c, c], auditor, led, batch_size=3)
    assert stats.audited == 1 and led.count() == 1 and led.duplicates == 2
