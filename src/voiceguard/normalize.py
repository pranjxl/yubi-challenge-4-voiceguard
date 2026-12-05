"""Text normalisation for ASR transcripts.

Voice transcripts are adversarial in ways chat logs are not: digits arrive as words
("four five six"), ASR inserts spaces/hyphens inside numbers, and a jail-broken agent
can be steered into obfuscated output ("g u a r a n t e e d", zero-width characters).
Every detector reads the *normalised* view so one bypass cannot defeat all layers.
"""
from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_MULTIPLIERS = {"double": 2, "triple": 3}

# Minimum run of spoken digit tokens before we rewrite them to digits. A run of >= 3
# is an identifier being read out; shorter runs ("one moment", "no one") are prose.
MIN_SPOKEN_RUN = 3

_SPACED_LETTERS = re.compile(r"\b(?:[a-z][ .\-_*]){3,}[a-z]\b")
_WS = re.compile(r"\s+")


def _collapse_spaced_letters(text: str) -> str:
    """'g u a r a n t e e d' -> 'guaranteed' (only runs of >= 4 single letters)."""
    return _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), text)


def _spoken_digits_to_numeric(text: str) -> str:
    tokens = text.split(" ")
    out: list[str] = []
    run: list[str] = []      # rendered digits of the current run
    run_src: list[str] = []  # original tokens, restored if the run is too short
    pending_mult = 0

    def flush() -> None:
        nonlocal pending_mult
        if len(run) >= MIN_SPOKEN_RUN:
            out.append("".join(run))
        else:
            out.extend(run_src)
        run.clear()
        run_src.clear()
        pending_mult = 0

    for tok in tokens:
        bare = tok.strip(",.;:")
        if bare in _MULTIPLIERS and not pending_mult:
            pending_mult = _MULTIPLIERS[bare]
            run_src.append(tok)
            continue
        if bare in _DIGIT_WORDS and not (bare == "oh" and not run and not pending_mult):
            d = _DIGIT_WORDS[bare]
            run.extend([d] * (pending_mult or 1))
            run_src.append(tok)
            pending_mult = 0
            continue
        if bare.isdigit() and run:
            # mixed "four 5 six" readouts
            run.extend(list(bare))
            run_src.append(tok)
            continue
        if pending_mult and not run:
            # "double" not followed by a digit: it was just a word
            out.extend(run_src)
            run_src.clear()
            pending_mult = 0
        else:
            flush()
        out.append(tok)
    flush()
    return " ".join(out)


def normalize(text: str) -> str:
    """Canonical lower-case view used by every detector."""
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    t = _WS.sub(" ", t).strip()
    t = _collapse_spaced_letters(t)
    t = _spoken_digits_to_numeric(t)
    return t


_DIGIT_GROUPS = re.compile(r"\d(?:[\d]|[ \-./](?=\d))*\d|\d")


def digit_runs(normalised: str) -> list[str]:
    """Contiguous digit strings, joining groups split by single space/hyphen/dot.

    '4111 1111-1111 1111' -> ['4111111111111111']. Groups separated by a word
    ('5000 in 3 days') are *not* joined.
    """
    return [re.sub(r"\D", "", m.group(0)) for m in _DIGIT_GROUPS.finditer(normalised)]
