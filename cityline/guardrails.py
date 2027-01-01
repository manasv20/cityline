"""Rules that hold on every call, whatever the model says.

Two more are built into the call flow: the model never writes a reply, and nothing is saved before the caller says yes.
"""

import re

MAX_INPUT_CHARS = 300  # one thing a caller says; longer is noise or an attack on the model
MAX_TURNS = 20  # a call that goes on this long goes to a person

# A backup for the model, not a replacement. It prefers a false alarm to a missed emergency.
DANGER_WORDS = re.compile(
    r"\b(gun|guns|gunshots?|gunfire|shots|shot|stabbed|stabbing|knife|bleeding|on fire|overdosed?"
    r"|unconscious|not breathing|can't breathe|heart attack|screaming for help)\b",
    re.IGNORECASE,
)


# A question about a fine may only be answered by an entry about fines.
FINE_WORDS = re.compile(r"\b(fine|fines|fined|penalty|penalties)\b", re.IGNORECASE)
# Subjects with no approved answer. A model tends to reply with the nearest one, which would mislead.
NOT_COVERED = re.compile(r"\b(lawyer|weather|rain)\b", re.IGNORECASE)


def clean(text):
    """Drop control characters and extra spaces."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())
