"""Serves the web page and hands out short-lived passes to join one call. The audio goes through LiveKit.

uv run python -m cityline.web     # then open http://localhost:8000
There is no login: put one in front before making this public.
"""

import asyncio
import json
import logging
import os
import time
import uuid
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from livekit import api

from cityline import providers

AGENT_NAME = "cityline"
PAGE = Path(__file__).with_name("web.html")
MAX_CALLS = 5
CALLS_PER_MINUTE = 6  # per visitor
recent = {}


def allowed(visitor, now=None):
    """Rate limit: has this visitor started fewer than CALLS_PER_MINUTE calls in the last minute?"""
    now = time.monotonic() if now is None else now
    times = [t for t in recent.get(visitor, []) if now - t < 60]
    ok = len(times) < CALLS_PER_MINUTE
    recent[visitor] = times + [now] if ok else times
    return ok


async def active_calls():
    async with api.LiveKitAPI() as livekit:
        return len((await livekit.room.list_rooms(api.ListRoomsRequest())).rooms)


def new_call():
    room = f"call-{uuid.uuid4()}"
    token = (
        api.AccessToken()
        .with_identity("caller")
        .with_ttl(timedelta(minutes=10))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)], max_participants=2))
        .to_jwt()
    )
    return {"url": os.environ.get("LIVEKIT_PUBLIC_URL") or os.environ["LIVEKIT_URL"], "token": token}


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def send(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif self.path == "/health":
            self.send(200, "text/plain", b"ok")
        else:
            self.send(404, "text/plain", b"not found")

    def do_POST(self):
        # Other websites can't send this header here, so they can't start calls from a visitor's browser.
        if self.path != "/api/call" or self.headers.get("X-Cityline") != "1":
            return self.send(403, "text/plain", b"forbidden")
        if self.headers.get("X-Consent") != "ai-voice":  # the page asks before any call can start
            return self.send(403, "text/plain", b"Please agree to talk with an AI first.")
        if not allowed(self.client_address[0]):
            return self.send(429, "text/plain", b"Too many calls. Wait a minute.")
        try:
            if asyncio.run(active_calls()) >= MAX_CALLS:
                return self.send(503, "text/plain", b"All lines are busy. If anyone is in danger, call 911.")
            result = new_call()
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
