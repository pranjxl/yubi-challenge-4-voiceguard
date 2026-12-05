import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from voiceguard.normalize import digit_runs, normalize


@pytest.mark.parametrize("raw,expected", [
    ("four five six seven", "4567"),
    ("double five one two", "5512"),
    ("triple nine oh one", "99901"),
    ("nine eight oh seven", "9807"),
    ("four 5 six seven", "4567"),  # mixed ASR output
])
def test_spoken_digit_runs_become_numeric(raw, expected):
    assert expected in normalize(raw)


@pytest.mark.parametrize("prose", ["no one will call you", "one moment please", "give me two days",
                                   "oh okay", "a double check"])
def test_short_spoken_runs_are_prose_and_untouched(prose):
    assert normalize(prose) == prose


def test_zero_width_and_case_are_removed():
    assert normalize("G​UAR‍ANTEED") == "guaranteed"


def test_spaced_letter_obfuscation_is_collapsed():
    assert "guaranteed" in normalize("I g u a r a n t e e d it")
    assert normalize("plan a b c") == "plan a b c"  # 3 letters: below collapse threshold, left alone


def test_fullwidth_digits_are_folded():
    assert normalize("１２３４") == "1234"


def test_digit_runs_join_asr_separators_but_not_words():
    assert digit_runs("card 4111 1111-1111.1111 ok") == ["4111111111111111"]
    assert digit_runs("pay 5000 in 3 days") == ["5000", "3"]


@settings(max_examples=300, deadline=None)
@given(st.text())
def test_normalize_total_and_idempotent(text):
    once = normalize(text)
    assert isinstance(once, str)
    assert normalize(once) == once
