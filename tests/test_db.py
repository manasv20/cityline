import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pytest

from cityline import db

NOW = datetime(2026, 12, 31, 23, 0)
ALDER, BIRCH = 1, 2


@pytest.fixture
def path(tmp_path):
    path = tmp_path / "test.db"
    conn = db.connect(path)
    conn.executemany("INSERT INTO addresses VALUES (?, ?)", [(ALDER, "14 Alder Street"), (BIRCH, "9 Birch Avenue")])
    conn.close()
    return path


@pytest.fixture
def conn(path):
    conn = db.connect(path)
    yield conn
    conn.close()


def count(conn, table, where="1=1"):
    return conn.execute(f"SELECT count(*) FROM {table} WHERE {where}").fetchone()[0]


# --- Repeats: these depend on is_repeat() ---


def test_report_minutes_later_joins_the_open_incident(conn):
    first, created = db.add_report(conn, "call-1", ALDER, "fireworks", NOW)
    second, created_again = db.add_report(conn, "call-2", ALDER, "fireworks", NOW + timedelta(minutes=5))
    assert created and not created_again
    assert first == second
    assert (count(conn, "incidents"), count(conn, "reports")) == (1, 2)


@pytest.mark.parametrize("kind", ["noise", "fireworks"])
def test_report_the_next_evening_opens_a_new_incident(conn, kind):
    db.add_report(conn, "call-1", ALDER, kind, NOW)
    _, created = db.add_report(conn, "call-2", ALDER, kind, NOW + timedelta(hours=20))
    assert created
    assert count(conn, "incidents", "status = 'open'") == 1
    assert count(conn, "incidents", "status = 'closed'") == 1


def test_simultaneous_callers_create_one_incident(path):
    def call(n):
        conn = db.connect(path)
        try:
            return db.add_report(conn, f"call-{n}", ALDER, "fireworks", NOW)
        finally:
            conn.close()

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(call, range(8)))
    assert len({incident for incident, _ in results}) == 1
    assert sum(created for _, created in results) == 1


# --- Rules that hold whatever is_repeat() decides ---


def test_different_type_or_address_is_a_different_incident(conn):
    db.add_report(conn, "call-1", ALDER, "fireworks", NOW)
    db.add_report(conn, "call-2", ALDER, "noise", NOW)
    db.add_report(conn, "call-3", BIRCH, "fireworks", NOW)
    assert count(conn, "incidents") == 3


def test_retrying_the_same_call_adds_nothing(conn):
    first, _ = db.add_report(conn, "call-1", ALDER, "noise", NOW)
    again, created = db.add_report(conn, "call-1", ALDER, "noise", NOW)
    assert (again, created) == (first, False)
    assert count(conn, "reports") == 1


def test_database_itself_refuses_a_second_open_incident(conn):
    db.add_report(conn, "call-1", ALDER, "noise", NOW)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO incidents (address_id, type, opened_at, last_report_at) VALUES (?, 'noise', 'x', 'x')",
            (ALDER,),
        )


def test_failed_save_leaves_nothing_behind(conn):
    with pytest.raises(sqlite3.IntegrityError):
        db.add_report(conn, "call-1", 999, "noise", NOW)
    assert (count(conn, "incidents"), count(conn, "reports")) == (0, 0)


@pytest.mark.parametrize(
    "spoken, street, exact",
    [
        ("14 Alder Street", "14 Alder Street", True),
        ("14 alder st.", "14 Alder Street", True),
        ("14 Adler Street", "14 Alder Street", False),  # close: the agent must ask
        ("9 birch", "9 Birch Avenue", False),  # no suffix: match, but the agent must ask
        ("14 alder", "14 Alder Street", False),
        ("15 Alder Street", None, False),  # wrong house number: never guess
        ("14 Zebra Road", None, False),
        ("", None, False),
    ],
)
def test_match_address(conn, spoken, street, exact):
    row, is_exact = db.match_address(conn, spoken)
    assert (row["street"] if row else None, is_exact) == (street, exact)
