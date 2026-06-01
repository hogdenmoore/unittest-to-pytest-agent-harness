"""Per-file state + history (spec §2, §6).

Backed by a local SQLite DB for fast queries, with a JSON snapshot mirrored into
the box at /state/queue.json before every checkpoint(). On resume,
Sailbox.connect(id) brings the box back and we restore the queue from that
snapshot — so a controller crash resumes with zero rework.

custom_id == repo-relative path makes result->file mapping content-free and
re-runnable (re-applying a round is a no-op for DONE files).
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from typing import Iterable

from . import config
from .worker import Usage


@dataclass
class HistoryEntry:
    stage: str          # gate attempted
    attempt: int        # total attempt number
    tier: int
    model: str
    tokens: dict        # {"in":, "cached":, "out":}
    result: str         # "pass" | "fail"
    err_sig: str | None
    ts: float


@dataclass
class FileRecord:
    path: str
    stage: str = config.CONVERT
    attempts: int = 0
    stage_attempts: int = 0
    context_tier: int = 0
    model: str = config.SWARM_MODEL
    last_error: str | None = None
    history: list[HistoryEntry] = field(default_factory=list)
    # pre-migration test snapshot {passed: [leaf names], skipped: [...]} for the
    # node-ID gate folded into G2/G4.
    baseline_tests: dict | None = None

    @property
    def is_terminal(self) -> bool:
        return self.stage in config.TERMINAL


def err_signature(text: str | None) -> str | None:
    """Normalize a validation error into a stable signature for clustering
    (strip paths / line numbers / addresses / literals), spec §8."""
    if not text:
        return None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    cand = None
    for ln in reversed(lines):
        if ln.startswith("E "):
            cand = ln[2:].strip()
            break
    if cand is None:
        cand = lines[-1]
    cand = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", cand)
    cand = re.sub(r"(/[\w.\-]+)+", "PATH", cand)
    cand = re.sub(r"\b\d+\b", "N", cand)
    cand = re.sub(r"'[^']*'", "'X'", cand)
    cand = re.sub(r'"[^"]*"', '"X"', cand)
    return cand[:120]


class Queue:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY, stage TEXT, attempts INTEGER,
                stage_attempts INTEGER, context_tier INTEGER, model TEXT,
                last_error TEXT, baseline_tests TEXT
            );
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT, stage TEXT,
                attempt INTEGER, tier INTEGER, model TEXT,
                tok_in INTEGER, tok_cached INTEGER, tok_out INTEGER,
                result TEXT, err_sig TEXT, ts REAL
            );
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        self.conn.commit()

    # -- meta --
    def get_meta(self, key: str, default=None):
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set_meta(self, key: str, value):
        self.conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                          (key, json.dumps(value)))
        self.conn.commit()

    def incr_meta(self, key: str, by: int = 1):
        self.set_meta(key, (self.get_meta(key, 0) or 0) + by)

    # -- init / load --
    def init_files(self, paths: Iterable[str]):
        for p in paths:
            self.conn.execute(
                "INSERT OR IGNORE INTO files(path,stage,attempts,stage_attempts,context_tier,model,last_error)"
                " VALUES(?,?,?,?,?,?,?)",
                (p, config.CONVERT, 0, 0, 0, config.SWARM_MODEL, None),
            )
        self.conn.commit()

    def _row_to_record(self, row) -> FileRecord:
        hist = [
            HistoryEntry(h["stage"], h["attempt"], h["tier"], h["model"],
                         {"in": h["tok_in"], "cached": h["tok_cached"], "out": h["tok_out"]},
                         h["result"], h["err_sig"], h["ts"])
            for h in self.conn.execute(
                "SELECT * FROM history WHERE path=? ORDER BY attempt", (row["path"],))
        ]
        bt = row["baseline_tests"] if "baseline_tests" in row.keys() else None
        return FileRecord(row["path"], row["stage"], row["attempts"], row["stage_attempts"],
                          row["context_tier"], row["model"], row["last_error"], hist,
                          json.loads(bt) if bt else None)

    def set_baseline(self, path: str, baseline: dict):
        self.conn.execute("UPDATE files SET baseline_tests=? WHERE path=?",
                          (json.dumps(baseline), path))
        self.conn.commit()

    def get(self, path: str) -> FileRecord:
        row = self.conn.execute("SELECT * FROM files WHERE path=?", (path,)).fetchone()
        return self._row_to_record(row)

    def all_records(self) -> list[FileRecord]:
        return [self._row_to_record(r)
                for r in self.conn.execute("SELECT * FROM files ORDER BY path")]

    def active_records(self) -> list[FileRecord]:
        return [r for r in self.all_records() if not r.is_terminal]

    # -- the state transition (spec §3 update_state) --
    def register_attempt(self, rec: FileRecord, new_stage: str, error: str | None, usage: Usage):
        """Apply one generation's gate outcome to a file's record and append history."""
        prev_stage = rec.stage
        used_tier = rec.context_tier
        used_model = rec.model
        rec.attempts += 1

        advanced = new_stage != prev_stage
        if advanced:
            result = "pass"
            rec.stage = new_stage
            rec.stage_attempts = 0
            rec.last_error = error  # may carry the next gate's failure if it stopped there
        else:
            result = "fail"
            rec.stage_attempts += 1
            rec.last_error = error

        sig = err_signature(error) if (error and not advanced) else None

        # recompute escalation for the *next* attempt
        rec.context_tier = min(config.MAX_TIER, rec.stage_attempts // config.TIER_STEP)
        rec.model = config.ORCH_MODEL if rec.context_tier >= config.ESCALATE_MODEL_AT else config.SWARM_MODEL

        # per-file budget seatbelt
        if rec.stage not in config.TERMINAL and rec.attempts >= config.MAX_ATTEMPTS:
            rec.stage = config.STUCK

        self.conn.execute(
            "UPDATE files SET stage=?,attempts=?,stage_attempts=?,context_tier=?,model=?,last_error=? WHERE path=?",
            (rec.stage, rec.attempts, rec.stage_attempts, rec.context_tier, rec.model, rec.last_error, rec.path),
        )
        self.conn.execute(
            "INSERT INTO history(path,stage,attempt,tier,model,tok_in,tok_cached,tok_out,result,err_sig,ts)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (rec.path, prev_stage, rec.attempts, used_tier, used_model,
             usage.input, usage.cached, usage.output, result, sig, time.time()),
        )
        self.conn.commit()
        # keep the in-memory record's history in sync for callers
        rec.history.append(HistoryEntry(prev_stage, rec.attempts, used_tier, used_model,
                                        {"in": usage.input, "cached": usage.cached, "out": usage.output},
                                        result, sig, time.time()))
        return result

    # -- durable snapshot into the box --
    def to_json(self) -> str:
        data = {
            "files": [asdict(r) for r in self.all_records()],
            "meta": {row["key"]: json.loads(row["value"])
                     for row in self.conn.execute("SELECT key,value FROM meta")},
        }
        return json.dumps(data, indent=2)

    def load_json(self, blob: str):
        data = json.loads(blob)
        self.conn.execute("DELETE FROM files")
        self.conn.execute("DELETE FROM history")
        self.conn.execute("DELETE FROM meta")
        for r in data["files"]:
            bt = r.get("baseline_tests")
            self.conn.execute(
                "INSERT INTO files(path,stage,attempts,stage_attempts,context_tier,model,last_error,baseline_tests)"
                " VALUES(?,?,?,?,?,?,?,?)",
                (r["path"], r["stage"], r["attempts"], r["stage_attempts"],
                 r["context_tier"], r["model"], r["last_error"],
                 json.dumps(bt) if bt else None),
            )
            for h in r.get("history", []):
                self.conn.execute(
                    "INSERT INTO history(path,stage,attempt,tier,model,tok_in,tok_cached,tok_out,result,err_sig,ts)"
                    " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (r["path"], h["stage"], h["attempt"], h["tier"], h["model"],
                     h["tokens"]["in"], h["tokens"]["cached"], h["tokens"]["out"],
                     h["result"], h["err_sig"], h["ts"]),
                )
        for k, v in data.get("meta", {}).items():
            self.conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (k, json.dumps(v)))
        self.conn.commit()

    def snapshot_to_box(self, sb):
        sb.write(config.QUEUE_SNAPSHOT, self.to_json())

    def restore_from_box(self, sb) -> bool:
        if not sb.exists(config.QUEUE_SNAPSHOT):
            return False
        self.load_json(sb.read(config.QUEUE_SNAPSHOT))
        return True

    # -- progress summary --
    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in (config.CONVERT, config.PASS, config.LINT, config.DONE, config.STUCK)}
        for r in self.all_records():
            out[r.stage] = out.get(r.stage, 0) + 1
        return out
