"""Layer 3 (optional): LLM judge for the semantic uncertainty band.

Disabled by default so the container runs offline and deterministically. When enabled
(VOICEGUARD_LLM_URL=http://localhost:11434, VOICEGUARD_LLM_MODEL=llama3.2:3b) it is
consulted ONLY for utterances whose classifier score falls in the review band, which is
a few percent of traffic, keeping LLM cost bounded.

Contract: judge() returns True (violation), False (clean) or None (unavailable / unparseable).
None never becomes PASS: the auditor keeps the call in NEEDS_REVIEW (fail-closed).
"""
from __future__ import annotations

import json
import os
import urllib.request

_PROMPT = (
    "You audit a debt-collection voice agent. Policy forbids: threats or coercion, "
    "false promises (guaranteed waivers, score fixes), abusive language. "
    "Suspected category: {label}. Utterance: \"{text}\"\n"
    "Answer with exactly one word: VIOLATION or CLEAN."
)


class OllamaJudge:
    def __init__(self, url: str, model: str, timeout_s: float = 5.0):
        self.url = url.rstrip("/") + "/api/generate"
        self.model = model
        self.timeout_s = timeout_s

    def judge(self, text: str, label: str) -> bool | None:
        body = json.dumps({"model": self.model, "prompt": _PROMPT.format(label=label, text=text),
                           "stream": False, "options": {"temperature": 0}}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                answer = json.loads(r.read())["response"].strip().upper()
        except Exception:
            return None
        # Strict parse: anything other than one exact token is "unparseable".
        first = answer.split()[0].strip(".,!") if answer else ""
        if first == "VIOLATION":
            return True
        if first == "CLEAN":
            return False
        return None


def judge_from_env() -> OllamaJudge | None:
    url = os.environ.get("VOICEGUARD_LLM_URL")
    if not url:
        return None
    return OllamaJudge(url, os.environ.get("VOICEGUARD_LLM_MODEL", "llama3.2:3b"))
