"""Demo from your own computer: this web page, talking to the agent deployed on LiveKit Cloud.

lk cloud auth                          # once
uv run python -m cityline.demo_cloud   # then open http://localhost:8001

Call passes come from your `lk` sign-in, so no API key is stored. For local demos only.
"""

import json
import os
import subprocess
import uuid
from http.server import ThreadingHTTPServer

from cityline import web

PORT = 8001


def lk(*args):
    return subprocess.run(["lk", *args], capture_output=True, text=True, check=True, timeout=30).stdout.strip()


def new_call(lang="en"):
    token = lk("token", "create", "--join", "--room", f"call-{lang}-{uuid.uuid4()}", "--identity", "caller",
               "--agent", web.AGENT_NAME, "--valid-for", "10m", "--token-only").splitlines()[-1]  # fmt: skip
    return {"url": os.environ["LIVEKIT_PUBLIC_URL"], "token": token}


async def no_count():
    return 0  # only this computer can reach the page; the visitor rate limit still applies


def main():
    project = next(p for p in json.loads(lk("project", "list", "--json")) if p.get("url", "").startswith("wss://"))
    os.environ.setdefault("LIVEKIT_PUBLIC_URL", project["url"])
    web.new_call, web.active_calls = new_call, no_count
    print(f"Open http://localhost:{PORT}  (agent on {project['name']}; Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), web.Handler).serve_forever()


if __name__ == "__main__":
    main()
