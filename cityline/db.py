"""Incidents and reports for Lakemont, a made-up city."""

import difflib
import re
import sqlite3
from datetime import datetime, timedelta

SCHEMA = """
CREATE TABLE IF NOT EXISTS addresses (
    id INTEGER PRIMARY KEY,
    street TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY,
    address_id INTEGER NOT NULL REFERENCES addresses(id),
    type TEXT NOT NULL CHECK (type IN ('noise', 'fireworks')),
    opened_at TEXT NOT NULL,
    last_report_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed'))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_open_incident
    ON incidents (address_id, type) WHERE status = 'open';
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY,
    incident_id INTEGER NOT NULL REFERENCES incidents(id),
    call_id TEXT NOT NULL UNIQUE,
    callback_phone TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS transcripts (
    id INTEGER PRIMARY KEY,
    call_id TEXT NOT NULL,
    heard TEXT,
    reply TEXT NOT NULL,
    route TEXT,
    outcome TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_calls (
    day TEXT PRIMARY KEY,
    calls INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS call_records (
    call_id TEXT PRIMARY KEY,
    record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS handoffs (
    id INTEGER PRIMARY KEY,
    call_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

ABBREVIATIONS = {"st": "street", "ave": "avenue", "rd": "road", "ln": "lane", "dr": "drive", "ct": "court"}
CLOSE_ENOUGH = 0.75
REPEAT_WINDOW = timedelta(hours=2)


def connect(path):
    # isolation_level=None: transactions start only where the code says BEGIN.
    conn = sqlite3.connect(path, isolation_level=None, timeout=5, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def normalize(street):
    words = re.sub(r"[^\w\s]", "", street.lower()).split()
    return " ".join(ABBREVIATIONS.get(word, word) for word in words)


def match_address(conn, spoken):
    """Return (address row, exact). The row is None when nothing is close.

    The house number must always match: guessing it could send a report next door.
    """
    number, _, name = normalize(spoken).partition(" ")
    best, best_score = None, 0
    for row in conn.execute("SELECT * FROM addresses"):
        row_number, _, row_name = normalize(row["street"]).partition(" ")
        if row_number != number:
            continue
        no_suffix = row_name.rsplit(" ", 1)[0]  # callers often leave off "Street" or "Avenue"
        score = max(difflib.SequenceMatcher(None, name, row_name).ratio(), difflib.SequenceMatcher(None, name, no_suffix).ratio())
        if score > best_score:
            best, best_score = row, score
    if best_score < CLOSE_ENOUGH:
        return None, False
    return best, normalize(spoken) == normalize(best["street"])


def is_repeat(last_report_at: datetime, now: datetime) -> bool:
    """Is a new report part of the open incident of the same kind at the same address?

    Counting from the last report, not the first, keeps an all-night party as one incident.
    """
    return now - last_report_at <= REPEAT_WINDOW


def add_report(conn, call_id, address_id, kind, now, callback_phone=None):
    """Save one report. Return (incident id, True if a new incident was created)."""
    stamp = now.isoformat()
    with conn:  # commits on success, rolls back on any error
        # Take the write lock before reading, so two callers can't both see "no open incident".
        conn.execute("BEGIN IMMEDIATE")
        saved = conn.execute("SELECT incident_id FROM reports WHERE call_id = ?", (call_id,)).fetchone()
        if saved:
            return saved["incident_id"], False

        incident = conn.execute(
            "SELECT * FROM incidents WHERE address_id = ? AND type = ? AND status = 'open'",
            (address_id, kind),
        ).fetchone()
        repeat = incident is not None and is_repeat(datetime.fromisoformat(incident["last_report_at"]), now)
        if repeat:
            incident_id = incident["id"]
            conn.execute("UPDATE incidents SET last_report_at = ? WHERE id = ?", (stamp, incident_id))
        else:
            if incident is not None:
                conn.execute("UPDATE incidents SET status = 'closed' WHERE id = ?", (incident["id"],))
            incident_id = conn.execute(
                "INSERT INTO incidents (address_id, type, opened_at, last_report_at) VALUES (?, ?, ?, ?)",
                (address_id, kind, stamp, stamp),
            ).lastrowid
        conn.execute(
            "INSERT INTO reports (incident_id, call_id, callback_phone, created_at) VALUES (?, ?, ?, ?)",
            (incident_id, call_id, callback_phone, stamp),
        )
        return incident_id, not repeat


def add_handoff(conn, call_id, reason, now):
    conn.execute(  # safe to repeat: one handoff per call
        "INSERT INTO handoffs (call_id, reason, created_at) "
        "SELECT ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM handoffs WHERE call_id = ?)",
        (call_id, reason, now.isoformat(), call_id),
    )


def add_record(conn, call_id, record_json):
    conn.execute("INSERT OR IGNORE INTO call_records (call_id, record) VALUES (?, ?)", (call_id, record_json))


def add_turn(conn, call_id, heard, reply, route, outcome, now):
    conn.execute(
        "INSERT INTO transcripts (call_id, heard, reply, route, outcome, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (call_id, heard, reply, route, outcome, now.isoformat(timespec="seconds")),
    )


def count_call(conn, day):
    """Add one to the day's calls and return the new total."""
    return conn.execute(
        "INSERT INTO daily_calls (day, calls) VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET calls = calls + 1 RETURNING calls",
        (day,),
    ).fetchone()[0]


def forget_turns(conn, before):
    """Delete transcript turns older than the retention period."""
    conn.execute("DELETE FROM transcripts WHERE created_at < ?", (before.isoformat(timespec="seconds"),))
