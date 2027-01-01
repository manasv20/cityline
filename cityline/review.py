"""What the agent couldn't handle, most common first. Read it, then add approved answers to knowledge.json.

uv run python -m cityline.review [database]     # the local or Docker database; cloud records are not kept yet
"""

import collections
import json
import sys

from cityline import db


def summarize(records):
    unanswered = collections.Counter(text.lower().strip(" ?.!") for r in records for text in r.get("unanswered", []))
    reasons = collections.Counter(r["handoff_reason"].split(":")[0] for r in records if r.get("handoff_reason"))
    return unanswered.most_common(), reasons.most_common()


def main():
    conn = db.connect(sys.argv[1] if len(sys.argv) > 1 else "cityline.db")
    records = [json.loads(row["record"]) for row in conn.execute("SELECT record FROM call_records")]
    unanswered, reasons = summarize(records)
    print(f"{len(records)} calls\n\nQuestions with no approved answer:")
    print("\n".join(f"  {count} x {text}" for text, count in unanswered) or "  none")
    print("\nWhy calls were handed off:")
    print("\n".join(f"  {count} x {reason}" for reason, count in reasons) or "  none")


if __name__ == "__main__":
    main()
