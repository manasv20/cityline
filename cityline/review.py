"""What the agent couldn't handle, most common first. Read it, then add approved answers to knowledge.json.

uv run python -m cityline.review                 # summary, then the latest recorded calls
uv run python -m cityline.review <call id>       # that call as an eval case: correct "expect", then add it to tests/nyc.json
"""

import collections
import json
import sys

from cityline import db


def summarize(records):
    unanswered = collections.Counter(text.lower().strip(" ?.!") for r in records for text in r.get("unanswered", []))
    reasons = collections.Counter(r["handoff_reason"].split(":")[0] for r in records if r.get("handoff_reason"))
    return unanswered.most_common(), reasons.most_common()


def as_case(call_id, turns):
    """What the agent heard, replayable as an eval. `expect` records what happened: a person must check it is right."""
    said = [turn["heard"] for turn in turns if turn["heard"] is not None]
    outcome = turns[-1]["outcome"] if turns else None
    return {"id": f"real-{call_id[:8]}", "group": "nyc", "turns": said, "expect": {"outcome": [outcome], "incidents": []}}


def main():
    conn = db.connect("cityline.db")
    if len(sys.argv) > 1:
        turns = conn.execute("SELECT * FROM transcripts WHERE call_id LIKE ? ORDER BY id", (sys.argv[1] + "%",)).fetchall()
        return print(json.dumps(as_case(sys.argv[1], turns)) if turns else "No call with that id.")
    records = [json.loads(row["record"]) for row in conn.execute("SELECT record FROM call_records")]
    unanswered, reasons = summarize(records)
    print(f"{len(records)} calls\n\nQuestions with no approved answer:")
    print("\n".join(f"  {count} x {text}" for text, count in unanswered) or "  none")
    print("\nWhy calls were handed off:")
    print("\n".join(f"  {count} x {reason}" for reason, count in reasons) or "  none")
    print("\nLatest recorded calls:")
    calls = conn.execute("SELECT call_id, min(created_at) AS at, count(*) AS turns FROM transcripts GROUP BY call_id ORDER BY max(id) DESC LIMIT 5")
    for call in calls.fetchall():
        print(f"\n  {call['call_id'][:8]}  {call['at']}")
        for turn in conn.execute("SELECT heard, reply FROM transcripts WHERE call_id = ? ORDER BY id", (call["call_id"],)):
            print((f"    heard: {turn['heard']}\n" if turn["heard"] is not None else "") + f"    agent: {turn['reply']}")


if __name__ == "__main__":
    main()
