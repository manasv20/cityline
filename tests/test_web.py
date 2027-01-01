from datetime import datetime, timedelta

from cityline import db, web


def test_one_visitor_cannot_start_calls_without_limit():
    web.recent.clear()
    started = [web.allowed("1.2.3.4", now=100) for _ in range(web.CALLS_PER_MINUTE + 1)]
    assert started == [True] * web.CALLS_PER_MINUTE + [False]
    assert web.allowed("1.2.3.4", now=161)


def test_a_turn_is_saved_without_the_phone_number(tmp_path):
    path = tmp_path / "w.db"
    web.save_turn({"call_id": "c1", "heard": "call me on 555-123-4567", "reply": "Which borough is that in?"}, path)
    row = db.connect(path).execute("SELECT * FROM transcripts").fetchone()
    assert (row["heard"], row["reply"]) == ("call me on [phone]", "Which borough is that in?")


def test_access_code_and_daily_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("CITYLINE_ACCESS_CODE", "open-sesame")
    monkeypatch.setenv("CITYLINE_DAILY_CALLS", "2")
    assert web.code_ok("open-sesame") and not web.code_ok("guess") and not web.code_ok(None)
    path = tmp_path / "d.db"  # each call reopens the file, as after a restart
    assert [web.within_daily_limit("d1", path) for _ in range(3)] == [True, True, False]
    assert web.within_daily_limit("d2", path)


def test_wrong_codes_are_limited():
    web.wrong.clear()
    assert not any(web.guessing("a", failed=True, now=0) for _ in range(web.WRONG_CODES_PER_MINUTE - 1))
    assert web.guessing("a", failed=True, now=1)
    assert web.guessing("a", now=2) and not web.guessing("b", now=2)
    assert not web.guessing("a", now=70)


def test_the_staff_page_needs_its_own_code(monkeypatch):
    monkeypatch.delenv("CITYLINE_STAFF_CODE", raising=False)
    assert not web.staff_ok("") and not web.staff_ok(None) and not web.staff_ok("anything")
    monkeypatch.setenv("CITYLINE_STAFF_CODE", "made-up-test-code")
    assert web.staff_ok("made-up-test-code") and not web.staff_ok("guess")


def test_old_transcripts_are_deleted(tmp_path):
    path = tmp_path / "k.db"
    conn = db.connect(path)
    db.add_turn(conn, "old", "a", "b", None, None, datetime.now() - timedelta(days=31))
    web.save_turn({"call_id": "new", "heard": "c", "reply": "d"}, path)
    assert [row["call_id"] for row in conn.execute("SELECT * FROM transcripts")] == ["new"]


def test_a_phone_call_is_saved_without_the_callers_number():
    from cityline.agent import call_id

    assert "555" not in call_id("call-en-_+15551234567_AbC") and call_id("call-en-_+15551234567_AbC").startswith("phone-")
    assert call_id("call-hi-1234-abcd") == "call-hi-1234-abcd"
