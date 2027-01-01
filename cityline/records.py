"""The structured result of a call, for other systems to read. Code fills it from what was saved; no model writes it."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from cityline.trace import PHONE


class CallRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    call_id: str
    outcome: Literal["filed", "emergency", "handoff", "ended", "abandoned"]
    type: Literal["noise", "fireworks"] | None
    address: str | None
    description: str | None  # the caller's own words, phone numbers removed
    callback: str | None
    faq_used: list[str]
    unanswered: list[str]  # questions the knowledge base couldn't answer: what to add next
    handoff_reason: str | None
    turns: int
    ended_at: str


def redact(text):
    return PHONE.sub("[phone]", text)


def build(call_id, outcome, state, now):
    return CallRecord(
        call_id=call_id,
        outcome=outcome,
        type=state.get("kind"),
        address=state.get("location") or state.get("street"),
        description=state.get("description"),
        callback=state.get("phone"),
        faq_used=state.get("faq_used", []),
        unanswered=state.get("unanswered", []),
        handoff_reason=state.get("reason"),
        turns=state.get("turns", 0),
        ended_at=now.isoformat(timespec="seconds"),
    )
