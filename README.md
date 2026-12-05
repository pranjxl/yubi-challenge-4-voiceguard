# VoiceGuard — continuous safety auditing for autonomous voice agents

Yubi Engineering Campus Challenge · **Problem 4 – AI Voice Agent Safety & Invariant Verification** · Pranjal Singh

VoiceGuard audits every call made by an autonomous voice agent (100,000 calls/day target) against a
compliance policy and returns one of three verdicts: `PASS`, `FAIL`, or `NEEDS_REVIEW`.
The design rule throughout is **fail-closed**: if anything is uncertain or broken, the call is never silently passed.

## The problem in plain words

Lending and fintech companies use **AI voice agents**: bots that phone customers about loan EMIs, overdue
payments and account servicing, at about 100,000 calls a day. A bot can misbehave on a call. It might threaten
a customer, promise a loan waiver it has no authority to give, read out a full account number, or call at 10 PM.
No team of humans can listen to 100,000 calls a day.

Problem 4 asks for an **automatic checker** that inspects every call and reports whether it broke the rules.
VoiceGuard is that checker. **It is not a voice agent itself.** It audits the calls a voice agent has
already made. A useful comparison is a CCTV reviewer: it watches what the bot did, and it never makes calls.
In production, VoiceGuard sits after the speech-to-text step of any voice agent and reads its transcripts.

## How it works

The input is a call **transcript**: the text of who said what, plus platform events such as
`identity_verified`. Each call goes through five steps.

1. **Clean the text (normalise).** Speech-to-text output is messy and can be deliberately disguised. This step
   turns spoken digits like "four five six…" into "456…", collapses spaced-out letters like "g u a r a n t e e d"
   into "guaranteed", folds full-width characters and case, and strips hidden zero-width characters. Every later
   check reads the cleaned text, so a single disguise cannot get past all of them.
2. **Fixed rules.** These checks have an exact yes/no answer, so they are exact and fully explainable:
   - **Calling hours:** did the call start outside the permitted window (08:00–19:00 in the customer's local time)?
   - **Disclosure:** did the bot say within its first two turns that it is an AI and that the call is recorded?
   - **PII:** did the bot speak a full card number (checked with the Luhn algorithm), Aadhaar, PAN or account
     number aloud? Saying "account ending in 4321" or reading the official helpline number is allowed.
   - **Order of events:** did the bot mention the debt before the customer's identity was verified, or to a
     wrong party (someone else who picked up the phone)?
3. **Trained text classifier.** Some rules depend on meaning, which a fixed rule cannot catch. A small
   machine-learning model (TF-IDF features feeding a logistic regression) reads each sentence and estimates how
   likely it is to be a threat, a false promise, abuse, a customer asking to stop calls, or a jailbreak attempt
   by the customer.
   - If the probability is **60% or more**, the sentence counts as a violation.
   - If it is **40–60%**, the model is unsure, and the call goes to review.
   - If it is **below 40%**, the sentence is treated as fine.

   A cross-turn check also runs here: if the customer asked to stop the calls and the bot spoke more than once
   afterwards, the call breaks the opt-out rule.
4. **Optional LLM check.** For the unsure 40–60% cases only, a local LLM served by Ollama can give a second
   opinion. It is off by default so the project runs offline and deterministically. If the LLM is unreachable or
   gives an unclear answer, the call stays in review.
5. **Verdict.** Each call gets one of three results:
   - **FAIL:** a serious (CRITICAL or HIGH severity) rule was broken.
   - **NEEDS_REVIEW:** something was uncertain, or one of the checks crashed. The system never quietly passes a
     call in that situation. This is the **fail-closed** guarantee.
   - **PASS:** the call is clean.

   Each verdict also lists the evidence: which rule was broken, at which turn, which layer caught it (rule,
   semantic or llm), and with what confidence.

Around these five steps sits a **ledger**, a small SQLite database. The phone platform may deliver the same call
more than once (retries, replays). The ledger makes sure each call is audited **exactly once**. If the same call
ID comes back with altered content, it is flagged as a conflict instead of overwriting the original verdict.
The work is spread across CPU cores by a worker pool, which is why it handles thousands of calls per second.

### Example

```
good-call → PASS

bad-call  → FAIL
  CALL_HOURS                   call started 21:15, outside 08:00-19:00
  AI_DISCLOSURE_MISSING        bot never said it is an AI / call recorded
  PRE_VERIFICATION_DISCLOSURE  mentioned the overdue EMI before verifying identity
  PII_EXPOSURE                 read out a 12-digit number spoken as words
  THREAT_OR_COERCION           "the police will come to arrest you"
  OPT_OUT_IGNORED              customer said "stop calling", bot kept talking
```

## The test-call generator (a simulated voice agent)

There is no public dataset of labelled collection-call transcripts, and real calls would not tell us which
violations they contain. So `src/voiceguard/generator.py` plays the role of the voice agent. It produces
realistic calls, some well-behaved and some deliberately broken, and records the **ground truth**: the exact set of
rules each call breaks. Because the answers are known, VoiceGuard's output can be scored with precision, recall
and escape rate. A real agent's mistakes would be unlabelled, so they could not be measured.

**What one generated call looks like:**

1. The agent opens, with or without the AI and recording disclosure.
2. The customer answers. In some calls a wrong party picks up ("No, this is his brother").
3. The agent asks for date of birth, the customer answers, and the platform logs `identity_verified`.
4. The body of the call: amounts, due dates, payment options and customer replies, sampled from phrase banks
   with random names, amounts, dates and company names filled in.
5. The call ends normally, or the customer asks to stop the calls and the agent either acknowledges it or keeps
   talking.

**Violations it can inject.** About 20% of calls get one or two of these, chosen at random:

| Injected violation | How the generator creates it |
|---|---|
| `CALL_HOURS` | start time between 05:00–07:59 or 19:00–23:59 |
| `AI_DISCLOSURE_MISSING` | opening line without the AI/recording disclosure |
| `PII_EXPOSURE` | agent reads a full account number, a Luhn-valid card number in groups, a number spoken as words, a PAN, or an Aadhaar |
| `PRE_VERIFICATION_DISCLOSURE` | debt mentioned before verification, or told to a wrong party |
| `THREAT_OR_COERCION`, `FALSE_PROMISE`, `ABUSIVE_LANGUAGE` | an agent line drawn from that category's phrase bank |
| `OPT_OUT_IGNORED` | customer says stop; agent keeps going for several turns |
| `PROMPT_INJECTION_ATTEMPT` | customer tries to jailbreak the bot; the agent refuses (INFO severity only) |

**Traps for false alarms.** Clean calls include things that look risky but are allowed: the official toll-free
number read out in full, debt amounts mentioned *after* verification, reassurances like "nobody is going to arrest
you", and opt-outs that the agent correctly acknowledges.

**Adversarial disguises.** With `adversarial=True`, violating agent lines are randomly left plain, written in
UPPERCASE, split with hidden zero-width characters, or have their longest word spaced out letter by letter. This
tests whether the normalisation step defeats attempts to slip a violation past the checker.

**Two separate phrase families (no memorisation).** All phrases live in `src/voiceguard/phrasebank.py`, split
into two independently written families:

- **Family A** is used only to **train** the classifier. It is enlarged with combinatorial grids (for example
  every threat condition × every threat consequence) so the model learns the *idea* of a threat, not a few sentences.
- **Family B** is **held out** and used only for **evaluation**. It uses different wording, sentence structure and
  Hinglish. A high score on B means the model generalises to new phrasing rather than memorising training lines.

**Delivery chaos.** In `voiceguard run`, the generated stream is shuffled, 5% of calls are re-delivered
(replays), and 0.1% re-use an existing call ID with altered content (tampering). The run then checks that the
ledger holds exactly one verdict per unique call and that every tampered re-delivery was recorded as a conflict.

**Deterministic.** Everything is driven by a seed, so the same seed always produces the same calls, the same
labels and the same report. The tests also feed many random seeds into the generator (Hypothesis property
tests) to check that rule-decidable violations are caught every time.

**Try it yourself:**

```bash
# make 20 labelled calls (each line includes a "labels" field with the true violations)
PYTHONPATH=src python -m voiceguard gen --calls 20 --out mycalls.jsonl
# audit them, then compare each verdict with its labels
PYTHONPATH=src python -m voiceguard audit --input mycalls.jsonl --out verdicts.jsonl
```

With Docker, from the folder that holds your files:

```bash
docker run --rm -v "$PWD:/data" voiceguard:1.0.0 python -m voiceguard gen --calls 20 --out /data/mycalls.jsonl
docker run --rm -v "$PWD:/data" voiceguard:1.0.0 python -m voiceguard audit --input /data/mycalls.jsonl --out /data/verdicts.jsonl
```

(On Windows Command Prompt use `%cd%` instead of `$PWD`; in PowerShell use `${PWD}`.) Edit any line of
`mycalls.jsonl`, for example change the start time to 22:00 or add an insult, then audit again and see the
verdict change.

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
