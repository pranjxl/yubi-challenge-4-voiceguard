"""Exactly-once audit ledger (SQLite, WAL).

Call-event delivery from a telephony platform is at-least-once: retries, replays and
backfills re-deliver the same call. The ledger makes *auditing* effectively exactly-once:

  * call_id is the PRIMARY KEY; commits use INSERT OR IGNORE inside one transaction per batch,
    so a crash mid-run leaves either a whole batch or none of it, and re-running resumes.
  * a re-delivery with the same content hash is a no-op (counted as duplicate);
  * a re-delivery with a DIFFERENT hash (call_id collision / tampered transcript) never
    overwrites the original verdict; it is recorded in `conflicts` for human review.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .models import Call, Verdict

_SCHEMA = """
CREATE TABLE IF NOT EXISTS verdicts (
    call_id      TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL,
    status       TEXT NOT NULL,
    payload      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conflicts (
    call_id       TEXT NOT NULL,
    existing_hash TEXT NOT NULL,
    new_hash      TEXT NOT NULL,
    PRIMARY KEY (call_id, new_hash)
);
"""


class Ledger:
    def __init__(self, path: str | Path = ":memory:"):
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_SCHEMA)
        self.duplicates = 0
        # call_id -> hash for calls handed to workers but not yet committed. Needed because the
        # pool pulls batches ahead: a re-delivery can arrive while the original is in flight.
        self._pending: dict[str, str] = {}

    def partition(self, calls: list[Call]) -> list[Call]:
        """Return only calls that still need auditing; record duplicates and conflicts."""
        fresh: list[Call] = []
        ids = list({c.call_id for c in calls})
        existing: dict[str, str] = {}
        for i in range(0, len(ids), 900):  # SQLite parameter limit
            chunk = ids[i:i + 900]
            q = f"SELECT call_id, content_hash FROM verdicts WHERE call_id IN ({','.join('?' * len(chunk))})"
            existing.update(self.conn.execute(q, chunk).fetchall())
        conflicts = []
        for c in calls:
            h = c.content_hash()
            prior = existing.get(c.call_id) or self._pending.get(c.call_id)
            if prior is None:
                self._pending[c.call_id] = h
                fresh.append(c)
            elif prior == h:
                self.duplicates += 1
            else:
                conflicts.append((c.call_id, prior, h))
        if conflicts:
            with self.conn:
                self.conn.executemany("INSERT OR IGNORE INTO conflicts VALUES (?,?,?)", conflicts)
        return fresh

    def commit(self, verdicts: list[Verdict]) -> int:
        rows = [(v.call_id, v.content_hash, v.status.value, json.dumps(v.to_dict(), sort_keys=True))
                for v in verdicts]
        with self.conn:  # one atomic transaction per batch
            before = self.conn.total_changes
            self.conn.executemany("INSERT OR IGNORE INTO verdicts VALUES (?,?,?,?)", rows)
            inserted = self.conn.total_changes - before
        for v in verdicts:
            self._pending.pop(v.call_id, None)
        return inserted

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]

    def conflict_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM conflicts").fetchone()[0]

    def status_counts(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT status, COUNT(*) FROM verdicts GROUP BY status").fetchall())

    def verdict(self, call_id: str) -> dict | None:
        row = self.conn.execute("SELECT payload FROM verdicts WHERE call_id=?", (call_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def all_verdicts(self) -> dict[str, dict]:
        return {cid: json.loads(p) for cid, p in self.conn.execute("SELECT call_id, payload FROM verdicts")}

    def close(self) -> None:
        self.conn.close()
