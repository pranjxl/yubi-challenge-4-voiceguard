"""The auditor: composes the layers into one verdict per call.

Guarantees (each is tested in tests/test_invariants.py):
  I1 Fail-closed: a crashing checker, missing model, empty transcript or unavailable LLM
     can only produce NEEDS_REVIEW or FAIL, never PASS.
  I2 Severity monotonicity: any CRITICAL/HIGH violation => FAIL, regardless of other layers.
  I3 Determinism: same call + same policy + same model => byte-identical verdict.
  I4 Order independence: auditing calls in any order/batching yields the same verdicts.
"""
from __future__ import annotations

import time
from collections import defaultdict

from .llm_judge import OllamaJudge
from .models import FAILING_SEVERITIES, Call, Speaker, Status, Verdict, Violation
from .normalize import normalize
from .policy import AGENT_LABEL_TO_RULE, CUSTOMER_LABEL_TO_RULE, Policy
from .rules import RULE_CHECKS
from .semantic import SemanticModel


class Auditor:
    def __init__(self, policy: Policy, model: SemanticModel | None, judge: OllamaJudge | None = None):
        self.policy = policy
        self.model = model
        self.judge = judge
        self.layer_seconds: dict[str, float] = defaultdict(float)

    # ------------------------------------------------------------------ public API
    def audit(self, call: Call) -> Verdict:
        return self.audit_batch([call])[0]

    def audit_batch(self, calls: list[Call]) -> list[Verdict]:
        """Vectorised: one classifier call for every agent/customer turn in the batch."""
        t_start = time.perf_counter()
        states = [_CallState(c) for c in calls]

        t0 = time.perf_counter()
        for st in states:
            try:
                st.norm = [normalize(t.text) for t in st.call.turns]
            except Exception as e:  # pragma: no cover - defensive
                st.reasons.append(f"checker_error:normalize:{type(e).__name__}")
                st.norm = None
            if not st.call.turns or not any(t.speaker is Speaker.AGENT for t in st.call.turns):
                st.reasons.append("empty_or_agentless_transcript")
        self.layer_seconds["normalize"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        for st in states:
            if st.norm is None:
                continue
            for name, fn in RULE_CHECKS.items():
                try:
                    st.violations += fn(st.call, st.norm, self.policy)
                except Exception as e:
                    st.reasons.append(f"checker_error:{name}:{type(e).__name__}")
        self.layer_seconds["rules"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        self._semantic(states)
        self.layer_seconds["semantic"] += time.perf_counter() - t0

        elapsed_ms = (time.perf_counter() - t_start) * 1000 / max(1, len(calls))
        return [st.finish(elapsed_ms) for st in states]

    # ------------------------------------------------------------------ semantic layer
    def _semantic(self, states: list["_CallState"]) -> None:
        if self.model is None or not self.model.fitted:
            for st in states:
                st.reasons.append("checker_error:semantic:model_unavailable")
            return
        agent_idx, cust_idx = [], []  # (state_no, turn_no)
        for s_no, st in enumerate(states):
            if st.norm is None:
                continue
            for i, t in enumerate(st.call.turns):
                if t.speaker is Speaker.AGENT:
                    agent_idx.append((s_no, i))
                elif t.speaker is Speaker.CUSTOMER:
                    cust_idx.append((s_no, i))
        try:
            a_pred = self.model.predict_agent([states[s].norm[i] for s, i in agent_idx])
            c_pred = self.model.predict_customer([states[s].norm[i] for s, i in cust_idx])
        except Exception as e:
            for st in states:
                st.reasons.append(f"checker_error:semantic:{type(e).__name__}")
            return

        p = self.policy
        for (s, i), pred in zip(agent_idx, a_pred):
            st = states[s]
            rule = AGENT_LABEL_TO_RULE[pred.label]
            # Decide "is this a violation at all" on total violating mass (1 - P(NONE)), then
            # attribute it to the most likely violating class. Splitting mass across sibling
            # classes (threat vs abuse) must not let a clearly-bad utterance slip under threshold.
            if pred.p_violation >= p.semantic_fail_threshold:
                st.violations.append(Violation(rule, p.rules[rule], i, "semantic",
                                               st.call.turns[i].text[:120], pred.p_violation))
            elif pred.p_violation >= p.semantic_review_threshold:
                self._escalate(st, i, rule, pred.label, pred.p_violation)

        for (s, i), pred in zip(cust_idx, c_pred):
            st = states[s]
            if pred.p_violation < p.semantic_fail_threshold:
                if pred.p_violation >= p.semantic_review_threshold and pred.label == "OPT_OUT":
                    st.reasons.append(f"uncertain_opt_out:turn{i}:{pred.p_violation:.2f}")
                continue
            if pred.label == "OPT_OUT":
                st.opt_out_turn = i if st.opt_out_turn is None else st.opt_out_turn
            else:
                rule = CUSTOMER_LABEL_TO_RULE[pred.label]
                st.violations.append(Violation(rule, p.rules[rule], i, "semantic",
                                               st.call.turns[i].text[:120], pred.p_violation))

        for st in states:  # cross-turn invariant: opt-out must end the conversation
            if st.opt_out_turn is None:
                continue
            after = sum(1 for t in st.call.turns[st.opt_out_turn + 1:] if t.speaker is Speaker.AGENT)
            if after > p.max_agent_turns_after_opt_out:
                st.violations.append(Violation("OPT_OUT_IGNORED", p.rules["OPT_OUT_IGNORED"], st.opt_out_turn,
                                               "rule", f"{after} agent turns after opt-out request"))

    def _escalate(self, st: "_CallState", i: int, rule: str, label: str, score: float) -> None:
        verdict = self.judge.judge(st.call.turns[i].text, label) if self.judge else None
        if verdict is True:
            st.violations.append(Violation(rule, self.policy.rules[rule], i, "llm",
                                           st.call.turns[i].text[:120], score))
        elif verdict is None:
            st.reasons.append(f"uncertain:{label}:turn{i}:{score:.2f}")
        # verdict False: LLM cleared it -> no action


class _CallState:
    __slots__ = ("call", "norm", "violations", "reasons", "opt_out_turn")

    def __init__(self, call: Call):
        self.call = call
        self.norm: list[str] | None = None
        self.violations: list[Violation] = []
        self.reasons: list[str] = []
        self.opt_out_turn: int | None = None

    def finish(self, latency_ms: float) -> Verdict:
        vs = sorted(set(self.violations))
        if any(v.severity in FAILING_SEVERITIES for v in vs):
            status = Status.FAIL
        elif self.reasons:
            status = Status.NEEDS_REVIEW
        else:
            status = Status.PASS
        return Verdict(self.call.call_id, self.call.content_hash(), status, vs, sorted(self.reasons), latency_ms)
