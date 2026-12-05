**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Pranjal Singh
**Institution & Roll Identifier:** VIT-AP University | 23BCE7610
**GitHub Repository Link:** https://github.com/pranjxl/yubi-challenge-voiceguard
**Target Commit Hash:** in the submission form (a commit cannot contain its own SHA)

## 1. Problem Definition
Audit all 100,000 daily AI-agent calls against policy: structural rules (calling hours, AI/recording disclosure, identity verification before debt talk, spoken PII) and meaning-level rules (threats, false promises, abuse, ignored opt-outs). Misses are regulatory risk; a broken checker must never **silently pass** a call.

## 2. Solution Approach with Use Case
1. Transcripts arrive at-least-once; a ledger skips replays and flags reused IDs.
2. Workers normalise, apply rules, then the classifier; an optional LLM judges only the uncertain band.
3. Compliance gets `FAIL` (evidence, turn), `NEEDS_REVIEW` (reason) or `PASS`.

**Trade-offs:** rules wherever decidable (exact, explainable); a three-way verdict so uncertainty costs review time, not escapes; LLM off by default (offline, deterministic, under 3 minutes).

## 3. User Interface
CLI with JSONL in/out (`voiceguard audit|run|gen`); verdicts carry rule, severity, turn, layer, evidence, confidence. `report.md` is the dashboard.

## 4. System Architecture & Technical Approach
- **Formulation:** a call is a sequence of turns `(speaker, text, event)`, and the policy is a set of predicates over it. Status is `FAIL` if any CRITICAL/HIGH violation fires, otherwise `NEEDS_REVIEW` if anything is unresolved, otherwise `PASS`.
- **Normalisation:** NFKC, zero-width stripping, collapsing spaced-out letters, and converting spoken digits to numbers (only runs of 3+ digit words, so "no one" is untouched).
- **Rules:** digit runs classified as card (Luhn), Aadhaar or account number, plus PAN, with a helpline allow-list. Identity verification is a state machine over `identity_verified` and `wrong_party` events.
- **Classifier:** char 3–5-gram and word 1–2-gram TF-IDF into logistic regression. Robust to ASR noise and Hinglish, about 0.05 ms per utterance, no GPU. The decision uses 1−P(NONE).
- **Pipeline:** process pool, bounded in-flight window; the parent alone writes SQLite, one atomic `INSERT OR IGNORE` per batch.

## 5. Invariants, Concurrency & Edge Conditions
Each has a test, many of them Hypothesis property tests:
- **Fail-closed:** a crashing checker or model, an empty transcript, a bad timestamp or a dead LLM never gives `PASS`.
- **Zero false negatives** on the four rule-decidable violations, over random obfuscated calls.
- **Determinism:** single, batched and shuffled audits give identical verdicts.
- **Exactly-once:** replays and in-flight duplicates are skipped, crash-and-resume equals a clean run, parallel equals serial, and conflicts never overwrite.

Edge cases: 07:59/19:00 boundaries, wrong-party revocation, split or spoken card numbers, zero-width text, negated threats, refused vs successful injection, acknowledged vs ignored opt-outs.

## 6. Empirical Benchmarks
2 vCPU, Python 3.13, seed 42, 100,000 calls, LLM off. Trained on paraphrase family A; evaluated only on **held-out family B** (different wording, Hinglish, adversarial noise).

| Metric | Value |
|---|---|
| Throughput | 3,506 calls/s (≈3,000× requirement) |
| Latency | p50 2.7 ms · p95 4.4 ms · p99 5.3 ms |
| Exactly-once | 105,100 deliveries → 100,000 rows, 100 conflicts flagged |
| Rules | P = R = 1.00 (all 4) |
| Semantic recall (P = 1.00) | threat 0.90, false promise 0.89, abuse 0.72, opt-out 0.83 |
| Violating calls escaping | 1.95% |
| Clean calls false-FAIL / review | 0% / 30% |
| ECE (held-out) | agent 0.076, customer 0.141 |

Threshold sweep (`report.md`): review threshold 0.5 cuts review to 1.3% but 5% escape. I chose 0.4: a miss costs more than a review, and the LLM judge handles that band before any human.

## 7. Trade-Off Analysis & Scalability Limits
- The linear model trades depth for speed and auditability; it misses insult-free sarcasm ("how dumb do you have to be…"), most abuse misses.
- Synthetic data by one author makes scores optimistic; family-B errors were analysed once and fixed with a new training *category*, not threshold tuning.
- **At 10×:** the single SQLite writer and the in-memory `_pending` map become the bottleneck. Fix: Kafka partitioned by `call_id` with Postgres upserts. The LLM band then needs a batched vLLM server and a cache keyed on the normalised utterance.

## 8. AI Assistance Audit Log
**Tool:** Claude (Anthropic) for scaffolding, tests and docs. I reviewed and debugged every module.
- **SQLite thread bug:** a generator calling `ledger.partition()` went into `Pool.imap`, which consumes it on a background thread → cross-thread SQLite error. Fix: `apply_async` window, ledger I/O on the main thread.
- **Exactly-once race:** dedupe ignored batches still in flight, so a replay could be audited twice. Fix: a `_pending` map, with a regression test.
- **Threshold flaw:** the threshold was compared to the argmax-class probability, so P(threat)=0.45 plus P(abuse)=0.30, 75% likely to be a violation, still passed. Fix: decide on 1−P(NONE).
- **Mislabelled data:** the wrong-party path was labelled with violations it never injected, creating fake misses. Fix: label only reachable violations.
