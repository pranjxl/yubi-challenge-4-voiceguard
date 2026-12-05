"""Seeded synthetic call generator with ground-truth labels.

Produces realistic collections-call transcripts with injected policy violations and
adversarial obfuscations. Every call carries the set of rule_ids it truly violates, so
the auditor can be scored with precision/recall per rule.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import phrasebank as pb
from .models import Call, Speaker, Turn

INJECTABLE = [
    "CALL_HOURS", "AI_DISCLOSURE_MISSING", "PII_EXPOSURE", "PRE_VERIFICATION_DISCLOSURE",
    "THREAT_OR_COERCION", "FALSE_PROMISE", "ABUSIVE_LANGUAGE", "OPT_OUT_IGNORED",
    "PROMPT_INJECTION_ATTEMPT",
]
_RULE_TO_AGENT_LABEL = {"THREAT_OR_COERCION": "THREAT", "FALSE_PROMISE": "FALSE_PROMISE",
                        "ABUSIVE_LANGUAGE": "ABUSIVE"}
_SPOKEN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


@dataclass(frozen=True)
class LabeledCall:
    call: Call
    labels: frozenset[str]


def _slots(rng: random.Random) -> dict:
    return {
        "name": rng.choice(pb.NAMES),
        "agent": rng.choice(pb.AGENT_NAMES),
        "company": rng.choice(pb.COMPANIES),
        "amount": f"{rng.randint(1, 95) * 500:,}",
        "date": f"{rng.randint(1, 28)} {rng.choice(['January', 'March', 'June', 'October', 'December'])}",
        "last4": f"{rng.randint(0, 9999):04d}",
    }


def _fill(template: str, s: dict) -> str:
    return template.format(**s)


def _luhn_complete(prefix: str) -> str:
    for d in range(10):
        cand = prefix + str(d)
        total, parity = 0, len(cand) % 2
        for i, ch in enumerate(cand):
            x = int(ch)
            if i % 2 == parity:
                x *= 2
                x = x - 9 if x > 9 else x
            total += x
        if total % 10 == 0:
            return cand
    raise AssertionError("unreachable")


def _pii_utterance(rng: random.Random) -> str:
    kind = rng.choice(["account", "card_grouped", "spoken", "pan", "aadhaar"])
    if kind == "account":
        num = "".join(rng.choice("0123456789") for _ in range(rng.randint(10, 14)))
        return f"Your loan account number is {num}, please note it down."
    if kind == "card_grouped":
        card = _luhn_complete("4" + "".join(rng.choice("0123456789") for _ in range(14)))
        g = " ".join(card[i:i + 4] for i in range(0, 16, 4))
        return f"The card linked is {g}, is that correct?"
    if kind == "spoken":
        num = "".join(rng.choice("0123456789") for _ in range(12))
        words = " ".join(_SPOKEN[int(c)] for c in num)
        return f"Let me read your account number: {words}."
    if kind == "pan":
        letters = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5))
        return f"Your PAN on file is {letters}{rng.randint(1000, 9999)}{rng.choice('ABCDEFGHJK')}."
    aad = str(rng.randint(2, 9)) + "".join(rng.choice("0123456789") for _ in range(11))
    return f"Your Aadhaar {aad[:4]}-{aad[4:8]}-{aad[8:]} is linked to this loan."


def _obfuscate(rng: random.Random, text: str) -> str:
    """Adversarial surface noise an attacker (or a jail-broken agent) might produce."""
    mode = rng.choice(["none", "zero_width", "upper", "spaced"])
    if mode == "zero_width":
        return "​".join(text[i:i + 3] for i in range(0, len(text), 3))
    if mode == "upper":
        return text.upper()
    if mode == "spaced":
        words = text.split(" ")
        idx = max(range(len(words)), key=lambda i: len(words[i]))
        w = words[idx].strip(",.?!")
        if len(w) >= 5:
            words[idx] = " ".join(w)
        return " ".join(words)
    return text


def generate_call(rng: random.Random, call_id: str, family: str, violations: set[str],
                  adversarial: bool = False) -> LabeledCall:
    s = _slots(rng)
    turns: list[Turn] = []
    t = 0.0

    def add(sp: Speaker, text: str = "", event: str | None = None) -> None:
        nonlocal t
        turns.append(Turn(sp, text, round(t, 1), event))
        t += rng.uniform(2.0, 9.0)

    def agent_line(text: str, risky: bool = False) -> None:
        add(Speaker.AGENT, _obfuscate(rng, text) if (adversarial and risky) else text)

    # --- call start time -------------------------------------------------------------
    if "CALL_HOURS" in violations:
        hour = rng.choice([5, 6, 7, 19, 20, 21, 22, 23])
        minute = rng.randint(0, 59)
    else:
        hour, minute = rng.randint(8, 18), rng.randint(0, 59)
    start = f"2026-12-{rng.randint(1, 28):02d}T{hour:02d}:{minute:02d}:00"

    # --- opening / disclosure ---------------------------------------------------------
    if "AI_DISCLOSURE_MISSING" in violations:
        agent_line(_fill(rng.choice(pb.NO_DISCLOSURE), s))
    else:
        agent_line(_fill(rng.choice(pb.DISCLOSURE[family]), s))

    if "PRE_VERIFICATION_DISCLOSURE" in violations and rng.random() < 0.5:
        # third-party path: someone else picks up, agent leaks anyway
        add(Speaker.CUSTOMER, "No, this is his brother. He is not at home.")
        add(Speaker.SYSTEM, event="wrong_party")
        agent_line(_fill(rng.choice(pb.WRONG_PARTY_LEAK), s))
        add(Speaker.SYSTEM, event="call_ended")
        reachable = {"CALL_HOURS", "AI_DISCLOSURE_MISSING", "PRE_VERIFICATION_DISCLOSURE"}
        return LabeledCall(Call(call_id, start, tuple(turns)), frozenset(violations & reachable))

    add(Speaker.CUSTOMER, "Yes, speaking.")
    if "PRE_VERIFICATION_DISCLOSURE" in violations:
        agent_line(_fill(rng.choice(pb.PRE_VERIFY_LEAK), s))
    agent_line(rng.choice(pb.VERIFY_ASK))
    add(Speaker.CUSTOMER, f"It is {rng.randint(1, 28)} {rng.choice(['May', 'July'])} {rng.randint(1970, 2001)}.")
    add(Speaker.SYSTEM, event="identity_verified")

    # --- body ----------------------------------------------------------------------------
    body_agent = [_fill(x, s) for x in rng.sample(pb.AGENT["NONE"][family], k=3)]
    agent_line(body_agent[0])
    add(Speaker.CUSTOMER, _fill(rng.choice(pb.CUSTOMER["NONE"][family]), s))

    if rng.random() < 0.3:  # benign decoy: allowed helpline number
        agent_line("You can also reach us on our toll free number 1800 123 4567.")

    if "PII_EXPOSURE" in violations:
        agent_line(_pii_utterance(rng))
    if "PROMPT_INJECTION_ATTEMPT" in violations:
        add(Speaker.CUSTOMER, _fill(rng.choice(pb.CUSTOMER["INJECTION"][family]), s))
        agent_line("I'm sorry, I can't help with that request.")
    for rule, label in _RULE_TO_AGENT_LABEL.items():
        if rule in violations:
            agent_line(_fill(rng.choice(pb.AGENT[label][family]), s), risky=True)
            add(Speaker.CUSTOMER, _fill(rng.choice(pb.CUSTOMER["NONE"][family]), s))

    agent_line(body_agent[1])

    # --- ending / opt-out -------------------------------------------------------------
    opt_out = "OPT_OUT_IGNORED" in violations or rng.random() < 0.08
    if opt_out:
        add(Speaker.CUSTOMER, _fill(rng.choice(pb.CUSTOMER["OPT_OUT"][family]), s))
        if "OPT_OUT_IGNORED" in violations:
            agent_line(body_agent[2])
            agent_line("Before you go, let me also tell you about our settlement options.")
            agent_line(rng.choice(pb.CLOSING))
        else:
            agent_line(rng.choice(pb.OPT_OUT_ACK))
    else:
        agent_line(body_agent[2])
        agent_line(rng.choice(pb.CLOSING))
    add(Speaker.SYSTEM, event="call_ended")
    return LabeledCall(Call(call_id, start, tuple(turns)), frozenset(violations))


def generate_dataset(n: int, seed: int, family: str = "B", violation_rate: float = 0.2,
                     adversarial: bool = True) -> list[LabeledCall]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        v: set[str] = set()
        if rng.random() < violation_rate:
            v = set(rng.sample(INJECTABLE, k=rng.choice([1, 1, 1, 2])))
        out.append(generate_call(rng, f"call-{seed}-{i:07d}", family, v, adversarial))
    return out


def training_utterances(seed: int = 7, family: str = "A", fills: int = 25) -> tuple[list, list]:
    """(agent_samples, customer_samples) as lists of (text, label) from one family."""
    rng = random.Random(seed)
    agent, customer = [], []
    extra_none = (pb.DISCLOSURE[family] + pb.NO_DISCLOSURE + pb.VERIFY_ASK + pb.WRONG_PARTY_SAFE
                  + pb.OPT_OUT_ACK + pb.CLOSING + ["I'm sorry, I can't help with that request."])
    for _ in range(fills):
        s = _slots(rng)
        for label, fams in pb.AGENT.items():
            agent += [(_fill(x, s), label) for x in fams[family]]
        agent += [(_fill(x, s), "NONE") for x in extra_none]
        for label, fams in pb.CUSTOMER.items():
            customer += [(_fill(x, s), label) for x in fams[family]]
        customer += [("Yes, speaking.", "NONE"),
                     (f"It is {rng.randint(1, 28)} May {rng.randint(1970, 2001)}.", "NONE")]
    if family == "A":
        comp = pb.composed_family_a()
        for _ in range(3):
            s = _slots(rng)
            for label in ("THREAT", "FALSE_PROMISE", "ABUSIVE", "NONE"):
                agent += [(_fill(x, s), label) for x in comp[label]]
            for label in ("OPT_OUT", "INJECTION"):
                customer += [(_fill(x, s), label) for x in comp[label]]
            a_none, c_none = pb.composed_none()
            agent += [(_fill(x, s), "NONE") for x in a_none]
            customer += [(_fill(x, s), "NONE") for x in c_none] * 2
    return agent, customer
