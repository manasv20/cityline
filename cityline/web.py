"""Serves the web page and hands out short-lived passes to join one call. The audio goes through LiveKit.

uv run python -m cityline.web     # then open http://localhost:8000
Before putting it on the internet, set CITYLINE_ACCESS_CODE and share the link as https://<host>/#code=<the code>.
"""

import asyncio
import hmac
import json
import logging
import os
import time
import uuid
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from livekit import api

from cityline import db, providers
from cityline.i18n import LANGS
from cityline.records import redact

AGENT_NAME = os.environ.get("CITYLINE_AGENT_NAME", "cityline")  # which agent answers; web and agent must match
PAGE = Path(__file__).with_name("web.html")
STAFF_PAGE = Path(__file__).with_name("staff.html")
MAX_CALLS = 5
CALLS_PER_MINUTE = 6  # per visitor
WRONG_CODES_PER_MINUTE = 10  # per visitor, so the access code can't be guessed at speed
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Strict-Transport-Security": "max-age=31536000",
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; style-src 'self' 'unsafe-inline';"
    " connect-src 'self' https://*.livekit.cloud wss://*.livekit.cloud http://localhost:* ws://localhost:*;"
    " frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
}
TURNS_PER_MINUTE = 60  # per visitor, so a code holder can't fill the disk
recent = {}
wrong = {}
MAX_TURN_BYTES = 4000


def code_ok(given):
    """True if no access code is set, or the visitor has it."""
    wanted = os.environ.get("CITYLINE_ACCESS_CODE", "")
    return not wanted or hmac.compare_digest((given or "").encode(), wanted.encode())


def within_daily_limit(day=None, path=None):
    """Caps what a shared link can cost in one day. Kept in the database, so a restart doesn't reset it."""
    day = str(day or datetime.now().date())
    conn = db.connect(path or os.environ.get("CITYLINE_DB", "cityline.db"))
    try:
        return db.count_call(conn, day) <= int(os.environ.get("CITYLINE_DAILY_CALLS", "100"))
    finally:
        conn.close()


def save_turn(turn, path=None):
    """Keep one turn of a call as text, phone numbers removed. Used to review calls and build evals."""
    text = {key: redact(str(turn[key]))[:600] if turn.get(key) is not None else None for key in ("heard", "reply", "route", "outcome")}
    conn = db.connect(path or os.environ.get("CITYLINE_DB", "cityline.db"))
    try:
        db.add_turn(conn, str(turn["call_id"])[:64], text["heard"], text["reply"], text["route"], text["outcome"], datetime.now())
        db.forget_turns(conn, datetime.now() - timedelta(days=int(os.environ.get("CITYLINE_KEEP_DAYS", "30"))))
    finally:
        conn.close()


def allowed(visitor, now=None, limit=CALLS_PER_MINUTE):
    """Rate limit: has this visitor done this fewer than `limit` times in the last minute?"""
    now = time.monotonic() if now is None else now
    times = [t for t in recent.get(visitor, []) if now - t < 60]
    ok = len(times) < limit
    recent[visitor] = times + [now] if ok else times
    return ok


def guessing(visitor, failed=False, now=None):
    """True once a visitor has sent too many wrong codes in the last minute. failed=True counts one more."""
    now = time.monotonic() if now is None else now
    times = [t for t in wrong.get(visitor, []) if now - t < 60] + ([now] if failed else [])
    wrong[visitor] = times[-WRONG_CODES_PER_MINUTE:]
    return len(times) >= WRONG_CODES_PER_MINUTE


async def active_calls():
    async with api.LiveKitAPI() as livekit:
        return len((await livekit.room.list_rooms(api.ListRoomsRequest())).rooms)


def new_call(lang="en"):
    room = f"call-{lang}-{uuid.uuid4()}"
    token = (
        api.AccessToken()
        .with_identity("caller")
        .with_ttl(timedelta(minutes=10))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)], max_participants=3))
        .to_jwt()
    )
    return {"url": os.environ.get("LIVEKIT_PUBLIC_URL") or os.environ["LIVEKIT_URL"], "token": token}


def staff_ok(given):
    """True only if a staff code is set and matches. With no code there is no staff page."""
    wanted = os.environ.get("CITYLINE_STAFF_CODE", "")
    return bool(wanted) and hmac.compare_digest((given or "").encode(), wanted.encode())


async def waiting_calls():
    """Calls holding for a person, longest wait first."""
    async with api.LiveKitAPI() as livekit:
        rooms = (await livekit.room.list_rooms(api.ListRoomsRequest())).rooms
    calls = []
    for room in rooms:
        try:
            details = json.loads(room.metadata or "{}")
        except ValueError:
            continue
        if details.get("waiting"):
            calls.append(details | {"room": room.name})
    return sorted(calls, key=lambda call: call.get("since", 0))


def staff_pass(room):
    """A pass to join one waiting call."""
    token = (
        api.AccessToken()
        .with_identity(f"staff-{uuid.uuid4()}")
        .with_ttl(timedelta(minutes=10))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .to_jwt()
    )
    return {"url": os.environ.get("LIVEKIT_PUBLIC_URL") or os.environ["LIVEKIT_URL"], "token": token}


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def send(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] == "/":
            page = PAGE.read_text().replace("/*LANGS*/{}", json.dumps(LANGS, ensure_ascii=False))
            self.send(200, "text/html; charset=utf-8", page.encode())
        elif self.path == "/staff" and os.environ.get("CITYLINE_STAFF_CODE"):
            self.send(200, "text/html; charset=utf-8", STAFF_PAGE.read_bytes())
        elif self.path == "/health":
            self.send(200, "text/plain", b"ok")
        else:
            self.send(404, "text/plain", b"not found")

    def staff(self):
        visitor = self.headers.get("Fly-Client-IP") or self.client_address[0]
        if guessing(visitor):
            return self.send(429, "text/plain", b"Too many wrong codes. Wait a minute.")
        if not staff_ok(self.headers.get("X-Staff-Code")):
            guessing(visitor, failed=True)
            return self.send(403, "text/plain", b"Wrong staff code.")
        try:
            calls = asyncio.run(waiting_calls())
            if self.path == "/api/staff/queue":
                result = calls
            else:
                room = self.headers.get("X-Room")
                if room not in [call["room"] for call in calls]:  # staff join only calls that asked for a person
                    return self.send(404, "text/plain", b"That call is no longer waiting.")
                result = staff_pass(room)
        except Exception:
            logging.exception("staff request failed")
            return self.send(503, "text/plain", b"The voice service is not running.")
        self.send(200, "application/json", json.dumps(result).encode())

    def do_POST(self):
        if self.path in ("/api/staff/queue", "/api/staff/join") and self.headers.get("X-Cityline") == "1":
            return self.staff()
        # Other websites can't send this header here, so they can't start calls from a visitor's browser.
        if self.path not in ("/api/call", "/api/transcript") or self.headers.get("X-Cityline") != "1":
            return self.send(403, "text/plain", b"forbidden")
        # behind a host's proxy every connection has the proxy's address, so use the one it passes on
        visitor = self.headers.get("Fly-Client-IP") or self.client_address[0]
        if guessing(visitor):  # checked first, so a blocked visitor learns nothing from the next guess
            return self.send(429, "text/plain", b"Too many wrong codes. Wait a minute.")
        if not code_ok(self.headers.get("X-Code")):
            guessing(visitor, failed=True)
            return self.send(403, "text/plain", b"This demo needs its access link.")
        if self.path == "/api/transcript":
            if not allowed(f"turns:{visitor}", limit=TURNS_PER_MINUTE):
                return self.send(429, "text/plain", b"Too many turns. Wait a minute.")
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_TURN_BYTES:
                    raise ValueError("bad length")
                save_turn(json.loads(self.rfile.read(length)))
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.send(400, "text/plain", b"bad transcript")
            return self.send(200, "text/plain", b"saved")
        if self.headers.get("X-Consent") != "ai-voice":  # the page asks before any call can start
            return self.send(403, "text/plain", b"Please agree to talk with an AI first.")
        if not allowed(visitor):
            return self.send(429, "text/plain", b"Too many calls. Wait a minute.")
        try:
            if asyncio.run(active_calls()) >= MAX_CALLS:
                return self.send(503, "text/plain", b"All lines are busy. If anyone is in danger, call 911.")
            if not within_daily_limit():
                return self.send(429, "text/plain", b"The demo has reached today's call limit.")
            lang = self.headers.get("X-Lang")
            result = new_call(lang if lang in LANGS else "en")
        except Exception:
            logging.exception("could not start a call")
            return self.send(503, "text/plain", b"The voice service is not running. If anyone is in danger, call 911.")
        self.send(200, "application/json", json.dumps(result).encode())


def main():
    providers.load_env()
    host, port = os.environ.get("CITYLINE_HOST", "127.0.0.1"), int(os.environ.get("CITYLINE_PORT", "8000"))
    print(f"Open http://localhost:{port}  (Ctrl+C to stop)")
    try:
        ThreadingHTTPServer((host, port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
