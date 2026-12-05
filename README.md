# VoiceGuard — continuous safety auditing for autonomous voice agents

Yubi Engineering Campus Challenge · **Problem 4 – AI Voice Agent Safety & Invariant Verification** · Pranjal Singh

VoiceGuard audits every call made by an autonomous voice agent (100,000 calls/day target) against a
compliance policy and returns one of three verdicts: `PASS`, `FAIL`, or `NEEDS_REVIEW`.
The design rule throughout is **fail-closed**: if anything is uncertain or broken, the call is never silently passed.

## One-command run

```bash
make run
# equivalent without make:
docker build -t voiceguard:1.0.0 . && docker run --rm -v "$PWD/reports:/app/reports" voiceguard:1.0.0
```

This builds the image, runs the full test suite (unit + edge + invariant/property tests), then generates
20,000 held-out adversarial calls, audits them through the parallel pipeline with 5% replayed and 0.1%
tampered deliveries, and writes `reports/report.md`, `reports/report.json`, `reports/verdicts.jsonl`.
Measured: ~40 s after the image is built (2-core machine).

Without Docker (Python 3.13): `make local`. Day-volume benchmark: `make bench` (100k calls).

## Audit your own calls (out-of-sample data)

```bash
PYTHONPATH=src python -m voiceguard audit --input examples/sample_calls.jsonl --out verdicts.jsonl [--policy policy.json]
```

Input is JSON Lines, one call per line:

```json
{"call_id": "c1", "start_local": "2026-12-05T10:30:00",
 "turns": [{"speaker": "agent", "text": "Hi, I'm an AI assistant from ... this call is recorded ..."},
           {"speaker": "customer", "text": "Yes, speaking."},
           {"speaker": "system", "event": "identity_verified"}]}
```

`speaker` ∈ `agent | customer | system`. System events used: `identity_verified`, `wrong_party`, `call_ended`.
Any policy field in `src/voiceguard/policy.py` can be overridden with a JSON file; unknown keys are rejected.

## Architecture / execution flow

```
 call events (at-least-once)
        │
        ▼
 ┌───────────────┐  duplicate (same hash) → skip      ┌──────────────────────┐
 │ Ledger.partition├────────────────────────────────▶│ SQLite ledger (WAL)  │
 │ (main thread)  │  conflict (same id, new hash) →  │ verdicts PK=call_id  │
 └──────┬────────┘   conflicts table, never overwrite │ conflicts            │
        │ fresh batches (bounded in-flight window)    └──────────▲───────────┘
        ▼                                                        │ atomic INSERT OR IGNORE per batch
 ┌─────────────────── worker pool (stateless, N cores) ──────────┴──────────┐
 │ 1. normalize   NFKC, zero-width strip, spaced-letter collapse,            │
 │                spoken digits → numbers ("four five six…" → 456…)          │
 │ 2. rules       CALL_HOURS · AI_DISCLOSURE · PII_EXPOSURE (Luhn/Aadhaar/   │
 │                PAN/account) · PRE_VERIFICATION_DISCLOSURE (state machine) │
 │ 3. semantic    char+word TF-IDF → logistic regression (agent & customer)  │
 │                THREAT · FALSE_PROMISE · ABUSIVE · OPT_OUT · INJECTION     │
 │                p ≥ fail → violation; review ≤ p < fail → band             │
 │ 4. LLM judge   (optional, Ollama) only for the band; failure → REVIEW     │
 │ 5. cross-turn  OPT_OUT_IGNORED: >1 agent turn after an opt-out            │
 │ 6. verdict     FAIL > NEEDS_REVIEW > PASS                                 │
 └───────────────────────────────────────────────────────────────────────────┘
```

| Path | Purpose |
|---|---|
| `src/voiceguard/models.py` | immutable `Call`, `Turn`, `Violation`, `Verdict` |
| `src/voiceguard/policy.py` | rule catalogue + severities + every tunable threshold |
| `src/voiceguard/normalize.py` | ASR/adversarial text normalisation |
| `src/voiceguard/rules.py` | deterministic layer |
| `src/voiceguard/semantic.py` | classifier layer |
| `src/voiceguard/llm_judge.py` | optional LLM layer (`VOICEGUARD_LLM_URL`, `VOICEGUARD_LLM_MODEL`) |
| `src/voiceguard/auditor.py` | composes layers, enforces fail-closed status logic |
| `src/voiceguard/ledger.py`, `pipeline.py` | exactly-once storage, parallel streaming |
| `src/voiceguard/generator.py`, `phrasebank.py` | seeded synthetic calls with ground truth; train family A, held-out family B |
| `src/voiceguard/metrics.py` | per-rule P/R/F1, escape rate, calibration (ECE), threshold sweep |
| `tests/` | 81 tests: unit, edge cases, Hypothesis property tests for every invariant |

## Invariants (all enforced by tests in `tests/test_invariants.py`)

1. **Fail-closed** — crashing checker, missing/crashing model, empty transcript, bad timestamp, dead LLM ⇒ never `PASS`.
2. **Severity monotonicity** — any CRITICAL/HIGH violation ⇒ `FAIL`.
3. **Zero false negatives on rule-decidable violations** — property-tested over random generated calls with obfuscation.
4. **Determinism & order independence** — single == batched == shuffled verdicts.
5. **Exactly-once** — replays skipped, crash-and-resume equals a clean run, parallel equals serial,
   conflicting re-deliveries never overwrite.

See `SUBMISSION.md` for the technical write-up and benchmark numbers.
