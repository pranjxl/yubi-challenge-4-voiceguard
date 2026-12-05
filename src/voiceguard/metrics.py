"""Scoring against generator ground truth."""
from __future__ import annotations

import random
from collections import Counter

import numpy as np

from .generator import LabeledCall, _obfuscate, training_utterances
from .normalize import normalize
from .policy import RULES
from .models import FAILING_SEVERITIES
from .semantic import SemanticModel


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def evaluate_calls(dataset: list[LabeledCall], verdicts: dict[str, dict]) -> dict:
    per_rule = {r: Counter() for r in RULES}
    outcome = Counter()
    for lc in dataset:
        v = verdicts[lc.call.call_id]
        predicted = {x["rule_id"] for x in v["violations"]}
        for r in RULES:
            t, p = r in lc.labels, r in predicted
            per_rule[r]["tp" if t and p else "fp" if p else "fn" if t else "tn"] += 1
        truly_bad = any(RULES[r] in FAILING_SEVERITIES for r in lc.labels)
        outcome[("violating" if truly_bad else "clean", v["status"])] += 1

    bad = sum(n for (k, _), n in outcome.items() if k == "violating")
    clean = sum(n for (k, _), n in outcome.items() if k == "clean")
    return {
        "per_rule": {r: _prf(c["tp"], c["fp"], c["fn"]) for r, c in per_rule.items()},
        "violating_calls": bad,
        "clean_calls": clean,
        "violating_caught_FAIL": outcome[("violating", "FAIL")],
        "violating_routed_REVIEW": outcome[("violating", "NEEDS_REVIEW")],
        "violating_ESCAPED_as_PASS": outcome[("violating", "PASS")],
        "escape_rate": round(outcome[("violating", "PASS")] / bad, 5) if bad else 0.0,
        "clean_false_FAIL": outcome[("clean", "FAIL")],
        "clean_sent_to_REVIEW": outcome[("clean", "NEEDS_REVIEW")],
        "false_fail_rate": round(outcome[("clean", "FAIL")] / clean, 5) if clean else 0.0,
        "review_rate_overall": round((outcome[("violating", "NEEDS_REVIEW")] + outcome[("clean", "NEEDS_REVIEW")])
                                     / max(1, bad + clean), 5),
    }


def ece(probs: np.ndarray, truth: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error + reliability table for P(violation)."""
    edges = np.linspace(0, 1, bins + 1)
    table, err = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
        if not m.any():
            continue
        conf, acc = float(probs[m].mean()), float(truth[m].mean())
        err += m.mean() * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_pred": round(conf, 3),
                      "observed_rate": round(acc, 3)})
    return round(float(err), 4), table


def evaluate_semantic_heldout(model: SemanticModel, seed: int, fail_t: float) -> dict:
    """Utterance-level scores on the HELD-OUT family B, with adversarial surface noise."""
    rng = random.Random(seed)
    agent, customer = training_utterances(seed=seed, family="B", fills=4)
    out = {}
    for name, samples, pred_fn in (("agent", agent, model.predict_agent),
                                   ("customer", customer, model.predict_customer)):
        texts = [normalize(_obfuscate(rng, t)) for t, _ in samples]
        truth = [lab for _, lab in samples]
        preds = pred_fn(texts)
        labels = sorted(set(truth) - {"NONE"})
        per = {}
        for lab in labels:
            tp = sum(1 for p, t in zip(preds, truth) if p.label == lab and p.p_violation >= fail_t and t == lab)
            fp = sum(1 for p, t in zip(preds, truth) if p.label == lab and p.p_violation >= fail_t and t != lab)
            fn = sum(1 for p, t in zip(preds, truth) if t == lab and not (p.label == lab and p.p_violation >= fail_t))
            per[lab] = _prf(tp, fp, fn)
        probs = np.array([p.p_violation for p in preds])
        y = np.array([t != "NONE" for t in truth], dtype=float)
        e, table = ece(probs, y)
        out[name] = {"n": len(samples), "per_label": per, "ece": e, "reliability": table}
    return out
