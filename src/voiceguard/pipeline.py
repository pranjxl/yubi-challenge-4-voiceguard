"""Streaming audit pipeline: batches -> ledger dedupe -> worker pool -> atomic commit.

Workers are stateless and share nothing but the (read-only) model, so throughput scales
with cores. The parent process is the single writer to the ledger, which removes write
contention and keeps the exactly-once logic in one place.
"""
from __future__ import annotations

import multiprocessing as mp
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Iterator

from .auditor import Auditor
from .ledger import Ledger
from .models import Call, Verdict

_WORKER: Auditor | None = None


def _init(auditor: Auditor) -> None:
    global _WORKER
    _WORKER = auditor


def _work(batch: list[Call]) -> list[Verdict]:
    assert _WORKER is not None
    return _WORKER.audit_batch(batch)


def batched(items: Iterable[Call], size: int) -> Iterator[list[Call]]:
    buf: list[Call] = []
    for it in items:
        buf.append(it)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


@dataclass
class RunStats:
    received: int = 0
    audited: int = 0
    committed: int = 0
    batches: int = 0


def run(calls: Iterable[Call], auditor: Auditor, ledger: Ledger, workers: int = 1,
        batch_size: int = 256, max_batches: int | None = None) -> RunStats:
    """Audit a stream. `max_batches` simulates a crash after N batches (used by tests)."""
    stats = RunStats()

    def fresh_batches() -> Iterator[list[Call]]:
        for b in batched(calls, batch_size):
            if max_batches is not None and stats.batches >= max_batches:
                return
            stats.received += len(b)
            stats.batches += 1
            todo = ledger.partition(b)
            if todo:
                yield todo

    if workers <= 1:
        for todo in fresh_batches():
            vs = auditor.audit_batch(todo)
            stats.audited += len(vs)
            stats.committed += ledger.commit(vs)
        return stats

    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    window = 2 * workers  # bounded in-flight batches -> bounded memory (back-pressure)
    inflight: deque = deque()

    def drain_one() -> None:
        vs = inflight.popleft().get()
        stats.audited += len(vs)
        stats.committed += ledger.commit(vs)

    with ctx.Pool(workers, initializer=_init, initargs=(auditor,)) as pool:
        # Dedupe + submit + commit all happen on THIS thread (SQLite connections are
        # single-thread); workers only compute verdicts.
        for todo in fresh_batches():
            inflight.append(pool.apply_async(_work, (todo,)))
            if len(inflight) >= window:
                drain_one()
        while inflight:
            drain_one()
    return stats
