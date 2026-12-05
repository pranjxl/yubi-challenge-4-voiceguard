import io
import json

import pytest

from voiceguard import llm_judge
from voiceguard.policy import Policy


def test_policy_rejects_unknown_keys(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"call_window_start_hour": 9, "typo_key": 1}))
    with pytest.raises(ValueError, match="unknown policy keys"):
        Policy.load(p)


@pytest.mark.parametrize("bad", [
    {"call_window_start_hour": 20, "call_window_end_hour": 8},
    {"semantic_review_threshold": 0.7, "semantic_fail_threshold": 0.6},
    {"max_agent_turns_after_opt_out": -1},
])
def test_policy_rejects_invalid_values(tmp_path, bad):
    p = tmp_path / "p.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        Policy.load(p)


def test_policy_loads_valid_override(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"call_window_start_hour": 9, "allowed_numbers": ["18005550000"]}))
    pol = Policy.load(p)
    assert pol.call_window_start_hour == 9 and pol.allowed_numbers == ("18005550000",)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("answer,expected", [
    ("VIOLATION", True), ("clean.", False), ("Violation - the agent threatens", True),
    ("I think it might be a violation", None), ("", None),
])
def test_llm_judge_strict_parsing(monkeypatch, answer, expected):
    monkeypatch.setattr(llm_judge.urllib.request, "urlopen",
                        lambda *a, **k: _Resp(json.dumps({"response": answer}).encode()))
    assert llm_judge.OllamaJudge("http://x", "m").judge("text", "THREAT") is expected


def test_llm_judge_network_failure_is_none(monkeypatch):
    def fail(*a, **k):
        raise TimeoutError
    monkeypatch.setattr(llm_judge.urllib.request, "urlopen", fail)
    assert llm_judge.OllamaJudge("http://x", "m").judge("t", "THREAT") is None
