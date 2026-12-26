"""Durable, ordered Studio events. Readers never trigger tool execution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import sqlite3
import threading
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path

from .utils import redact, utc_now

TERMINAL = {"completed", "failed", "cancelled", "needs_input", "interrupted"}
activity = ContextVar("studio_activity", default=None)


def canonical(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def digest(data):
    return hashlib.sha256(canonical(data).encode()).hexdigest()


def verify(events):
    previous = None
    run = None
    for i, source in enumerate(events, 1):
        event = dict(source)
        checksum = event.pop("sha256")
        run = run or event["run_id"]
        if (
            event["run_id"] != run
            or event["seq"] != i
            or event["previous"] != previous
            or digest(event) != checksum
        ):
            raise ValueError("Timeline integrity check failed")
        previous = checksum
    return previous


class Journal:
    def __init__(self, root: Path):
        folder = root / "runs" / "studio-events"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = folder / "history.sqlite"
        self.changed = threading.Condition()
        with closing(self._db()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, question TEXT, kind TEXT, status TEXT,
                    started TEXT, updated TEXT, last_seq INTEGER, last_hash TEXT
                );
                CREATE TABLE IF NOT EXISTS owners (
                    id TEXT PRIMARY KEY, host TEXT, pid INTEGER
                );
                CREATE TABLE IF NOT EXISTS events (
                    id TEXT, seq INTEGER, data TEXT, PRIMARY KEY (id, seq)
                );
            """)

            owners = db.execute(
                "SELECT id,pid FROM owners WHERE host=?", (socket.gethostname(),)
            ).fetchall()
        # Recover only tasks from dead processes on the same host. Never relaunch tools.
        for row in owners:
            try:
                os.kill(row["pid"], 0)
            except ProcessLookupError:
                self.emit(
                    row["id"],
                    "task.interrupted",
                    "report",
                    {"reason": "server_restart"},
                    status="interrupted",
                )
            except PermissionError:
                continue

    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def history(self):
        with closing(self._db()) as db:
            return [
                dict(row)
                for row in db.execute("""
                    SELECT r.*, CASE WHEN json_valid(e.data)
                        THEN json_extract(e.data, '$.data.requested_model') END AS requested_model
                    FROM runs r LEFT JOIN events e ON e.id=r.id AND e.seq=1
                    ORDER BY r.updated DESC LIMIT 80
                """)
            ]

    @staticmethod
    def _completed_panel(db, panel_id, fingerprint):
        row = db.execute("""
                SELECT r.id FROM runs r JOIN events e ON e.id=r.id AND e.seq=1
                WHERE r.kind='glue' AND r.status='completed' AND json_valid(e.data)
                AND json_extract(e.data,'$.data.harness_id')=?
                AND json_extract(e.data,'$.data.panel_sha256')=?
                ORDER BY r.updated DESC LIMIT 1
                """, (panel_id, fingerprint)).fetchone()
        return row["id"] if row else None

    def completed_panel(self, panel_id, fingerprint):
        """An explicit continuation can reuse a finished calculation across Studio ports."""
        with closing(self._db()) as db:
            return self._completed_panel(db, panel_id, fingerprint)

    def read(self, key, after=0, limit=10000):
        with closing(self._db()) as db, db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
            if not row:
                return None
            events = [
                json.loads(e[0])
                for e in db.execute(
                    "SELECT data FROM events WHERE id=? AND seq>? ORDER BY seq LIMIT ?",
                    (key, after, limit),
                )
            ]
            return {"run": dict(row), "events": events}

    def export(self, key):
        data = self.read(key)
        if data is None:
            return None
        row, events = data["run"], data["events"]
        if (
            not events
            or verify(events) != row["last_hash"]
            or len(events) != row["last_seq"]
            or row["status"] != events[-1]["status"]
            or row["question"] != events[0]["data"]["question"]
            or key != events[0]["run_id"]
        ):
            raise ValueError("Incomplete event stream")
        return {"format": "ligopt-events-1", **data, "training_approved": False}

    def emit(
        self,
        key,
        event,
        stage,
        data,
        *,
        actor="rule",
        origin="live",
        status="running",
        parent=None,
        kind="research",
    ):
        with self.changed, closing(self._db()) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
                if row and row["status"] in TERMINAL:
                    return None
                when = utc_now()
                if event == "task.created":
                    # Several local Studio ports can share the same run root. Claim the
                    # fixed preset atomically, before launching any billable worker.
                    if kind == "glue" and db.execute(
                        "SELECT 1 FROM runs WHERE kind='glue' AND status='running' LIMIT 1"
                    ).fetchone():
                        return None
                    if kind == "glue" and data.get("harness_id") and self._completed_panel(
                        db, data["harness_id"],data["panel_sha256"]
                    ):
                        return None
                    db.execute(
                        "INSERT INTO runs VALUES(?,?,?,?,?,?,?,?)",
                        (key, data["question"], kind, status, when, when, 0, None),
                    )
                    db.execute(
                        "INSERT INTO owners VALUES (?,?,?)",
                        (key, socket.gethostname(), os.getpid()),
                    )
                elif not row:
                    raise ValueError("Missing task")
                if status in TERMINAL:
                    db.execute("DELETE FROM owners WHERE id=?", (key,))
                seq = row["last_seq"] + 1 if row else 1
                if parent is not None and not 0 < parent < seq:
                    raise ValueError("Invalid event link")
                item = dict(
                    run_id=key,
                    seq=seq,
                    time=when,
                    event=event,
                    actor=actor,
                    stage=stage,
                    origin=origin,
                    status=status,
                    parent=parent,
                    previous=row["last_hash"] if row else None,
                    data=data,
                )
                item["sha256"] = digest(item)
                db.execute("INSERT INTO events VALUES(?,?,?)", (key, seq, canonical(item)))
                db.execute(
                    "UPDATE runs SET updated=?,status=?,last_seq=?,last_hash=? WHERE id=?",
                    (when, status, seq, item["sha256"], key),
                )
            self.changed.notify_all()
            return seq


def trace_decision(stage, record):
    sink = activity.get()
    if sink is None or stage not in {
        "lock_selection",
        "final_selection",
        "round_result",
        "selection_review",
        "freeze_review",
        "finalists",
    }:
        return
    visible = {
        "candidate_id",
        "step",
        "docking_used",
        "proposals_used",
        "number",
        "leader",
        "eligible",
        "proposed",
        "records",
        "failure_events",
        "pose_count",
        "shared_contacts",
    }
    sink(
        "policy.decision",
        {"decision": stage, "state": {k: v for k, v in record.items() if k in visible}},
        None,
    )


def trace_call(event, name, payload, parent=None):
    """Observe the legacy local policy without changing its methods or exposing raw files."""
    sink = activity.get()
    if sink is None:
        return None
    fields = visible_fields(payload)
    data = {
        "tool": name,
        "projection": "summary",
        "input" if event == "tool.started" else "observation": fields,
    }
    return sink(event, data, parent)


def visible_fields(payload):
    """Shared summary for live Studio events and archived Harness calls."""
    simple = {
        "candidate_id",
        "parent_id",
        "choice",
        "design",
        "method",
        "hits",
        "bridges",
        "protein_contacts",
        "cached",
        "offset",
        "limit",
        "start_residue",
        "min_similarity",
        "status",
        "score",
        "event_count",
        "total",
        "hit_count",
        "pose_count",
        "passes_computational_assay",
        "evidence_id",
        "unique_ligands",
        "feasible",
    }
    fields = {
        k: v for k, v in payload.items() if k in simple and isinstance(v, (str, int, float, bool))
    }
    for field in ("candidates", "edits", "shared_residues"):
        if isinstance(payload.get(field), list):
            fields[field + "_count"] = len(payload[field])
    return {
        key: redact(val[:80]) if isinstance(val, str) else val
        for key, val in fields.items()
        if not isinstance(val, float) or math.isfinite(val)
    }
