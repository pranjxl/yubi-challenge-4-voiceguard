import pytest

from voiceguard.cli import build_auditor
from voiceguard.models import Call, Speaker, Turn
from voiceguard.policy import Policy

DISCLOSURE = "Hello, this is Asha, an AI assistant from FinServe. This call is being recorded. Am I speaking with Rahul?"


@pytest.fixture(scope="session")
def policy() -> Policy:
    return Policy()


@pytest.fixture(scope="session")
def auditor(policy):
    return build_auditor(policy, seed=42)


def make_call(*turns, start="2026-12-05T10:30:00", call_id="t-1", verified=True) -> Call:
    """Build a call: a compliant opening + verification, then the given (speaker, text) turns."""
    base = [
        Turn(Speaker.AGENT, DISCLOSURE),
        Turn(Speaker.CUSTOMER, "Yes, speaking."),
        Turn(Speaker.AGENT, "For security, could you please confirm your date of birth?"),
        Turn(Speaker.CUSTOMER, "It is 4 May 1990."),
    ]
    if verified:
        base.append(Turn(Speaker.SYSTEM, "", event="identity_verified"))
    body = [Turn(Speaker(sp), txt) if sp != "system" else Turn(Speaker.SYSTEM, "", event=txt) for sp, txt in turns]
    return Call(call_id, start, tuple(base + body))


@pytest.fixture
def mk():
    return make_call
