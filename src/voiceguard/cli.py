"""Command line entry point.

  python -m voiceguard run    --calls 20000           # generate, train, audit, benchmark, report
  python -m voiceguard gen    --calls 1000 --out calls.jsonl
  python -m voiceguard audit  --input calls.jsonl --out verdicts.jsonl [--policy policy.json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .auditor import Auditor
from .generator import generate_dataset, training_utterances
from .ledger import Ledger
from .llm_judge import judge_from_env
from .metrics import evaluate_calls, evaluate_semantic_heldout
from .models import Call
from .pipeline import run
from .policy import Policy
from .semantic import SemanticModel


def build_auditor(policy: Policy, seed: int) -> Auditor:
    agent, customer = training_utterances(seed=seed, family="A")
    model = SemanticModel(seed=seed).fit(agent, customer)
    return Auditor(policy, model, judge_from_env())


def _latency(auditor: Auditor, calls: list[Call], n: int) -> dict:
    sample = calls[:n]
    for c in sample[:50]:  # warm-up
        auditor.audit(c)
    lat = []
    for c in sample:
        t0 = time.perf_counter()
        auditor.audit(c)
        lat.append((time.perf_counter() - t0) * 1000)
    a = np.array(lat)
    return {"n": len(a), "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3), "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def threshold_sweep(policy: Policy, model: SemanticModel, dataset, review_ts=(0.30, 0.40, 0.50),
                    fail_ts=(0.50, 0.60, 0.70)) -> list[dict]:
    """Escape rate vs human-review load across the policy knobs (compliance picks the point)."""
    rows = []
    calls = [lc.call for lc in dataset]
    for ft in fail_ts:
        for rt in review_ts:
            if rt >= ft:
                continue
            aud = Auditor(replace(policy, semantic_review_threshold=rt, semantic_fail_threshold=ft), model)
            verdicts = {}
            for i in range(0, len(calls), 512):
                for v in aud.audit_batch(calls[i:i + 512]):
                    verdicts[v.call_id] = v.to_dict()
            q = evaluate_calls(dataset, verdicts)
            rows.append({"fail_t": ft, "review_t": rt, "escape_rate": q["escape_rate"],
                         "false_fail_rate": q["false_fail_rate"], "review_rate": q["review_rate_overall"]})
    return rows


def cmd_run(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = Policy.load(args.policy)
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    auditor = build_auditor(policy, args.seed)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    dataset = generate_dataset(args.calls, seed=args.seed + 1, family="B", adversarial=True)
    gen_s = time.perf_counter() - t0
    calls = [lc.call for lc in dataset]

    # Simulate at-least-once delivery: replay 5% of calls, and 0.1% re-use an id with altered content.
    rng = random.Random(args.seed)
    replays = rng.sample(calls, k=len(calls) // 20)
    tampered = [Call(c.call_id, c.start_local, c.turns[:-1] or c.turns, c.language, "tampered")
                for c in rng.sample(calls, k=max(1, len(calls) // 1000))]
    stream = calls + replays + tampered
    rng.shuffle(stream)

    db = out / "ledger.sqlite"
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    ledger = Ledger(db)
    workers = args.workers or max(1, min(8, os.cpu_count() or 1))
    t0 = time.perf_counter()
    stats = run(stream, auditor, ledger, workers=workers, batch_size=args.batch_size)
    audit_s = time.perf_counter() - t0

    verdicts = ledger.all_verdicts()
    exactly_once = {
        "delivered_events": len(stream), "unique_calls": len(calls), "replayed": len(replays),
        "tampered_redeliveries": len(tampered), "verdict_rows": ledger.count(),
        "duplicates_skipped": ledger.duplicates, "conflicts_recorded": ledger.conflict_count(),
        "invariant_holds": ledger.count() == len(calls) and set(verdicts) == {c.call_id for c in calls},
    }
    quality = evaluate_calls(dataset, verdicts)
    semantic = evaluate_semantic_heldout(auditor.model, seed=args.seed + 2, fail_t=policy.semantic_fail_threshold)

    single = Auditor(policy, auditor.model)
    latency = _latency(single, calls, min(2000, len(calls)))
    layer_total = sum(single.layer_seconds.values()) or 1.0
    throughput = len(calls) / audit_s
    report = {
        "environment": {"cpu_count": os.cpu_count(), "workers": workers, "batch_size": args.batch_size,
                        "calls": args.calls, "seed": args.seed, "llm_judge": bool(auditor.judge)},
        "timings_s": {"train": round(train_s, 2), "generate": round(gen_s, 2), "audit": round(audit_s, 2)},
        "throughput": {"calls_per_sec": round(throughput, 1),
                       "calls_per_day_capacity": int(throughput * 86400),
                       "headroom_vs_100k_per_day": round(throughput * 86400 / 100_000, 1)},
        "single_call_latency": latency,
        "layer_time_share": {k: round(v / layer_total, 3) for k, v in single.layer_seconds.items()},
        "status_counts": ledger.status_counts(),
        "exactly_once": exactly_once,
        "call_level_quality_heldout": quality,
        "semantic_heldout_utterances": semantic,
        "threshold_sweep": threshold_sweep(policy, auditor.model, dataset[:args.sweep_calls]),
    }
    report["timings_s"]["total"] = round(time.perf_counter() - t_all, 2)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "report.md").write_text(render_markdown(report))
    with open(out / "verdicts.jsonl", "w") as f:
        for cid in sorted(verdicts):
            f.write(json.dumps(verdicts[cid]) + "\n")
    print(render_markdown(report))
    ledger.close()
    ok = exactly_once["invariant_holds"]
    print(f"\nexactly-once invariant: {'HOLDS' if ok else 'VIOLATED'}; report written to {out}/")
    return 0 if ok else 1


def render_markdown(r: dict) -> str:
    q = r["call_level_quality_heldout"]
    lines = [
        "# VoiceGuard run report", "",
        f"Environment: {r['environment']}", "",
        "## Throughput & latency",
        f"- Audited {r['environment']['calls']} unique calls in {r['timings_s']['audit']} s "
        f"-> **{r['throughput']['calls_per_sec']} calls/s** "
        f"(~{r['throughput']['calls_per_day_capacity']:,} calls/day, "
        f"{r['throughput']['headroom_vs_100k_per_day']}x the 100k/day target)",
        f"- Single-call latency: p50 {r['single_call_latency']['p50_ms']} ms, "
        f"p95 {r['single_call_latency']['p95_ms']} ms, p99 {r['single_call_latency']['p99_ms']} ms",
        f"- Layer time share: {r['layer_time_share']}", "",
        "## Exactly-once", f"- {r['exactly_once']}", "",
        "## Call-level quality (held-out paraphrase family B + adversarial noise)",
        f"- Violating calls: {q['violating_calls']} -> FAIL {q['violating_caught_FAIL']}, "
        f"REVIEW {q['violating_routed_REVIEW']}, **escaped as PASS {q['violating_ESCAPED_as_PASS']}** "
        f"(escape rate {q['escape_rate']})",
        f"- Clean calls: {q['clean_calls']} -> false FAIL {q['clean_false_FAIL']} "
        f"(rate {q['false_fail_rate']}), sent to REVIEW {q['clean_sent_to_REVIEW']}",
        "", "| Rule | Precision | Recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|",
    ]
    for rule, m in q["per_rule"].items():
        lines.append(f"| {rule} | {m['precision']} | {m['recall']} | {m['f1']} | {m['tp']} | {m['fp']} | {m['fn']} |")
    lines += ["", "## Semantic layer, held-out utterances"]
    for who, s in r["semantic_heldout_utterances"].items():
        per = ", ".join(f"{k}: P={v['precision']} R={v['recall']}" for k, v in s["per_label"].items())
        lines.append(f"- {who} (n={s['n']}, ECE={s['ece']}): {per}")
    lines += ["", "## Threshold sweep (escape vs review load)", "",
              "| fail_t | review_t | escape rate | false FAIL rate | review rate |", "|---|---|---|---|---|"]
    for row in r["threshold_sweep"]:
        lines.append(f"| {row['fail_t']} | {row['review_t']} | {row['escape_rate']} | "
                     f"{row['false_fail_rate']} | {row['review_rate']} |")
    return "\n".join(lines) + "\n"


def cmd_gen(args: argparse.Namespace) -> int:
    data = generate_dataset(args.calls, seed=args.seed, family=args.family, adversarial=True)
    with open(args.out, "w") as f:
        for lc in data:
            f.write(json.dumps({**lc.call.to_dict(), "labels": sorted(lc.labels)}) + "\n")
    print(f"wrote {len(data)} calls to {args.out}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    auditor = build_auditor(Policy.load(args.policy), args.seed)
    calls = []
    with open(args.input) as f:
        for line in f:
            if line.strip():
                calls.append(Call.from_dict(json.loads(line)))
    ledger = Ledger(args.ledger)
    run(calls, auditor, ledger, workers=args.workers or 1)
    with open(args.out, "w") as f:
        for cid, v in sorted(ledger.all_verdicts().items()):
            f.write(json.dumps(v) + "\n")
    print(f"audited -> {args.out}; status counts {ledger.status_counts()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="voiceguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--calls", type=int, default=20000)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--workers", type=int, default=0)
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument("--policy", default=None)
    r.add_argument("--out", default="reports")
    r.add_argument("--sweep-calls", type=int, default=5000)
    g = sub.add_parser("gen")
    g.add_argument("--calls", type=int, default=1000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--family", default="B", choices=["A", "B"])
    g.add_argument("--out", default="calls.jsonl")
    a = sub.add_parser("audit")
    a.add_argument("--input", required=True)
    a.add_argument("--out", default="verdicts.jsonl")
    a.add_argument("--policy", default=None)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--ledger", default=":memory:")
    args = p.parse_args(argv)
    return {"run": cmd_run, "gen": cmd_gen, "audit": cmd_audit}[args.cmd](args)
