"""The call flow. Code picks every step, and every reply is a fixed template or an approved answer."""

import re
import sqlite3
import time
from datetime import datetime
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from cityline import db, nyc, records, trace
from cityline.guardrails import DANGER_WORDS, MAX_INPUT_CHARS, FINE_WORDS, MAX_TURNS, NOT_COVERED, clean
from cityline.seed import seed
from cityline.understand import ANSWERS, UnderstandError, understand

_NOTICE = (
    "I'm an AI assistant on an unofficial New York City demo, not the city or 311. "
    "What you say is processed and saved as text, so hang up if you don't agree. "
    "In an emergency, call 911. What's going on?"
)
GREETING = "Hi, " + _NOTICE
DIAL_GREETING = "Hello, " + _NOTICE
EMERGENCY = "This may be an emergency. Hang up and call 911 right now."
HANDOFF = (  # asked for something outside what this demo does
    "Sorry, I can't help with that. I only take noise and fireworks reports and answer some New York City New Year's questions. "
    "For anything else, call 311, and in an emergency call 911."
)
NO_PERSON = "There's nobody I can transfer you to on this demo. For a person, call 311. In an emergency, call 911."
GIVE_UP = "Sorry, I couldn't get what I need to record this. Please call 311. If anyone is in danger, call 911."
UNAVAILABLE = "Sorry, I can't take your call right now. If anyone is in danger, call 911. Otherwise call 311."
GOODBYE = "Thanks for calling. If anyone is in danger, call 911. Goodbye."
CALL_OVER = "This call has ended. If anyone is in danger, call 911."
NO_ANSWER = "I can't answer that, because I don't have approved information on it. Please check with 311."

NUMBER_APART = "I couldn't separate the house number. Say the number, pause, then the street. "
CANT_HELP = "Sorry, I can't help with that. For other city matters, call 311. "
MAX_TRIES = 4  # three retries, then stop
HOUSE_NUMBER = re.compile(r"\d+(-\d+)?[a-z]?\s", re.IGNORECASE)  # "350 5th Ave", not "42nd and 5th"
NOTHING_MORE = re.compile(r"\W*(no+|nope|nah|no thanks?( you)?|no that'?s (all|it)|nothing( else)?)\W*", re.IGNORECASE)
DONT_KNOW = re.compile(r"\b(don'?t|do not) (know|have)\b|\bnot sure\b|\bno idea\b|\bno (house )?number\b", re.IGNORECASE)
# Words a caller uses for each kind. Needed only to change a kind already recorded.
KIND_WORDS = {
    "noise": re.compile(r"\b(noise|noisy|loud|music|party|shouting|barking)", re.IGNORECASE),
    "fireworks": re.compile(r"\b(firework|firecracker|rocket)", re.IGNORECASE),
}


class State(TypedDict, total=False):
    text: str
    agent_said: str
    kind: str | None
    address_id: int | None
    street: str | None
    exact: bool
    phone: str | None
    topic: str | None
    confirming: bool  # the last thing we asked was "is that right?"
    misses: int
    bad_addresses: int
    route: str
    prefix: str
    reason: str
    reply: str
    outcome: str | None  # None while the call is still going
    think_seconds: float
    turns: int
    description: str | None
    faq_used: list[str]
    unanswered: list[str]
    record: dict | None
    pending_address: str | None  # waiting to hear the borough
    landmark_wanted: bool  # no house number, so we asked for cross streets or a landmark
    location: str | None  # that description, unverified


def next_question(state):
    """Return (question, confirming) for whatever the report still needs."""
    if not state.get("kind"):
        return "What's going on?", False
    if state.get("landmark_wanted"):
        return "What are the nearest cross streets or a landmark, and which borough?", False
    if state.get("pending_address"):
        return "Which borough is that in?", False
    if not state.get("address_id"):
        return "What's the address? I need the house number and street.", False
    number = f" and a callback number of {' '.join(state['phone'])}" if state.get("phone") else ""
    if state["exact"]:
        return f"I have {state['kind']} at {state['street']}{number}. Is that right?", True
    return f"I couldn't find that exact address. Did you mean {state['street']}, for {state['kind']}{number}?", True


def pick_route(state):
    return state["route"]


class Agent:
    def __init__(self, path, understand=understand, now=datetime.now, find_address=nyc.find_address, check=None):
        self.check = check  # a second opinion on which approved answer fits; both must agree
        self.find_address = find_address
        self.understand = understand
        self.now = now
        self.conn = db.connect(path)
        seed(self.conn)
        self.saver_conn = sqlite3.connect(path, check_same_thread=False)
        steps = {
            "emergency": lambda state: {"reply": EMERGENCY, "outcome": "emergency"},
            "goodbye": lambda state: {"reply": GOODBYE, "outcome": "ended"},
            "handoff": self.handoff,
            "ask": self.ask,
            "question": self.question,
            "save": self.save,
        }
        graph = StateGraph(State)
        graph.add_node("listen", self.listen)
        graph.add_edge(START, "listen")
        for name, step in steps.items():
            graph.add_node(name, step)
            graph.add_edge(name, END)
        graph.add_conditional_edges("listen", pick_route, list(steps))
        self.graph = graph.compile(checkpointer=SqliteSaver(self.saver_conn))

    def close(self):
        self.conn.close()
        self.saver_conn.close()

    def take_turn(self, call_id, text, greeting=GREETING):
        """Handle one thing the caller said. Returns the call's state, including `reply` and `outcome`."""
        config = {"configurable": {"thread_id": call_id, "call_id": call_id}, "callbacks": trace.callbacks(), "run_name": "run-call-flow"}
        saved = self.graph.get_state(config).values
        if saved.get("outcome"):
            return {"reply": CALL_OVER, "outcome": "ended"}
        text = clean(text)[:MAX_INPUT_CHARS]
        turn = {"text": text, "prefix": "", "think_seconds": 0.0, "turns": saved.get("turns", 0) + 1}
        if not saved:
            turn["agent_said"] = greeting  # what the agent opened with, for the model to read
        state = self.graph.invoke(turn, config)
        self.graph.update_state(config, {"agent_said": state["reply"]})
        if state.get("outcome"):
            state["record"] = self.record(call_id, state["outcome"], state)
        return state

    def record(self, call_id, outcome, state):
        """Save the call's structured result once, and return it."""
        result = records.build(call_id, outcome, state, self.now())
        db.add_record(self.conn, call_id, result.model_dump_json())
        return result.model_dump()

    def end_call(self, call_id):
        """The line dropped. Record what there was, unless the call had already finished."""
        state = self.graph.get_state({"configurable": {"thread_id": call_id}}).values
        if not state.get("outcome"):
            self.record(call_id, "abandoned", state)

    # --- Steps ---

    def listen(self, state):
        text = state["text"].strip()
        if DANGER_WORDS.search(text):
            return {"route": "emergency"}
        if not text:
            return self.missed(state)
        if state.get("turns", 0) > MAX_TURNS:
            return {"route": "handoff", "reason": "call too long"}

        started = time.perf_counter()
        try:
            turn = self.understand(text, state.get("agent_said") or GREETING)
        except UnderstandError as error:
            return {"route": "handoff", "reason": f"system error: {error}"}
        if self.check and turn.intent == "question" and turn.topic in ANSWERS:
            if self.check(text, state.get("agent_said") or GREETING) != turn.topic:
                turn = turn.model_copy(update={"topic": None})  # they disagree, so say we can't answer
        think = {"think_seconds": time.perf_counter() - started}

        if turn.danger:
            return think | {"route": "emergency"}
        if turn.intent == "bye":
            return think | {"route": "goodbye"}
        if turn.intent == "person":
            return think | {"route": "handoff", "reason": turn.intent}
        if turn.intent == "out_of_scope":  # say so plainly, and allow the same three retries
            misses = state.get("misses", 0) + 1
            if misses >= MAX_TRIES:
                return think | {"route": "handoff", "reason": turn.intent}
            return think | {"route": "ask", "misses": misses, "prefix": CANT_HELP}
        return think | self.route(state, turn)

    def route(self, state, turn):
        """Record any details, then pick the next step."""
        if turn.intent == "question":  # a question never starts or changes a report
            return {"misses": 0, "route": "question", "topic": turn.topic}
        new = {"misses": 0}
        if turn.phone:
            digits = re.sub(r"\D", "", turn.phone)
            if len(digits) in (7, 10):  # spoken numbers often lose digits, so anything else is not saved
                new["phone"] = digits
            else:
                new["prefix"] = "I didn't catch a full callback number, so I won't save one. "
        if turn.kind and turn.kind != state.get("kind"):
            # A model may guess a kind from a bare address, so a recorded one changes only if the caller says so.
            if not state.get("kind") or KIND_WORDS[turn.kind].search(state["text"]):
                new["kind"] = turn.kind
                new["description"] = records.redact(state["text"])
        heard_address = turn.address if turn.address and nyc.BOROUGHS.sub("", turn.address).strip(" ,.") else None  # "Manhattan" alone
        needs_place = not state.get("address_id")
        if state.get("landmark_wanted") and not (heard_address and HOUSE_NUMBER.match(heard_address)):
            if turn.intent in ("bye", "no") and not DONT_KNOW.search(state["text"]):
                return {"route": "handoff", "reason": "no location"}
            if DONT_KNOW.search(state["text"]) and not nyc.BOROUGHS.search(state["text"]):
                return new | self.missed(state)  # same three retries as anything else
            return new | self.by_landmark(state)
        if needs_place and (new.get("kind") or state.get("kind")):
            unnumbered = heard_address and not HOUSE_NUMBER.match(heard_address)  # "Fifth Avenue", or a merged "355th Avenue"
            if DONT_KNOW.search(state["text"]) or unnumbered:
                prefix = NUMBER_APART if unnumbered and re.search(r"\d", heard_address) else ""
                return new | {"landmark_wanted": True, "pending_address": None, "route": "ask", "prefix": prefix}
        address = heard_address or (state.get("pending_address") if nyc.BOROUGHS.search(state["text"]) else None)
        if address:
            try:
                row, exact = self.find_address(self.conn, address, state["text"])
            except OSError as error:
                return {"route": "handoff", "reason": f"address lookup failed: {error}"}
            if row == nyc.NEED_BOROUGH:
                return new | {"pending_address": address, "address_id": None, "street": None, "route": "ask"}
            new["pending_address"] = None
            if row is None:
                bad = state.get("bad_addresses", 0) + 1
                if bad >= MAX_TRIES:
                    return {"route": "handoff", "reason": "address not found"}
                prefix = "I couldn't find that address in New York City. "
                return new | {"bad_addresses": bad, "address_id": None, "route": "ask", "prefix": prefix}
            if row["id"] != state.get("address_id"):
                new |= {"address_id": row["id"], "street": row["street"], "exact": exact}
        changed = "kind" in new or "address_id" in new
        started = bool(state.get("kind") or state.get("address_id"))
        if not started and not changed and NOTHING_MORE.fullmatch(state["text"]):  # a model can misread a bare "no"
            return new | {"route": "goodbye"}

        if turn.intent == "question":
            return new | {"route": "question", "topic": turn.topic}
        if changed or turn.intent == "report":
            return new | {"route": "ask"}
        if turn.intent == "yes":
            return new | {"route": "save" if state.get("confirming") else "ask"}
        if turn.intent == "no" and state.get("confirming"):
            cleared = {"kind": None, "address_id": None, "street": None, "pending_address": None, "location": None}
            return new | cleared | {"route": "ask", "prefix": "Sorry, let's start over. "}
        if turn.intent == "no" and not started:
            return new | {"route": "goodbye"}
        return self.missed(state)

    def by_landmark(self, state):
        """Record a described spot. It isn't read back, because the caller's words are never repeated to them."""
        borough = nyc.BOROUGHS.search(state["text"])
        described = records.redact(state["text"])
        if not borough:
            misses = state.get("misses", 0) + 1
            if misses >= MAX_TRIES:
                return {"route": "handoff", "reason": "no location"}
            return {"route": "ask", "misses": misses, "location": described}
        borough = borough.group(1).title()
        location = f"{state.get('location') or ''} {described}".strip() + f" (unverified, {borough})"
        self.conn.execute("INSERT OR IGNORE INTO addresses (street) VALUES (?)", (location,))
        row = self.conn.execute("SELECT id FROM addresses WHERE street = ?", (location,)).fetchone()
        spot = f"the spot you described in {borough}"
        return {"route": "ask", "landmark_wanted": False, "location": location, "address_id": row["id"], "street": spot, "exact": True}

    def missed(self, state):
        misses = state.get("misses", 0) + 1
        if misses >= MAX_TRIES:
            return {"route": "handoff", "reason": "not understood"}
        return {"route": "ask", "misses": misses, "prefix": "Sorry, I didn't catch that. "}

    def ask(self, state):
        question, confirming = next_question(state)
        return {"reply": state["prefix"] + question, "confirming": confirming}

    def question(self, state):
        question, confirming = next_question(state)
        topic = None if NOT_COVERED.search(state["text"]) else state["topic"]
        if topic and FINE_WORDS.search(state["text"]) and not topic.startswith("fine_"):
            topic = None
        if topic in ANSWERS:
            noted = {"faq_used": state.get("faq_used", []) + [topic]}
        else:
            noted = {"unanswered": state.get("unanswered", []) + [records.redact(state["text"])]}
        return noted | {"reply": f"{ANSWERS.get(topic, NO_ANSWER)} {question}", "confirming": confirming}

    def save(self, state, config):
        _, created = db.add_report(
            self.conn, config["configurable"]["call_id"], state["address_id"], state["kind"], self.now(), state.get("phone")
        )
        result = "I've recorded your demo report" if created else "That's already on the demo list, and I've added your report"
        reply = (
            f"Thanks. {result} of {state['kind']} at {state['street']}. "
            "Nothing was sent to the city, so call 311 to report it. If anyone is in danger, call 911. Goodbye."
        )
        return {"reply": reply, "outcome": "filed"}

    def handoff(self, state, config):
        db.add_handoff(self.conn, config["configurable"]["call_id"], state["reason"], self.now())
        reason = state["reason"]
        if reason.startswith(("system error", "address lookup failed", "call too long")):
            reply = UNAVAILABLE
        else:
            reply = {"out_of_scope": HANDOFF, "person": NO_PERSON}.get(reason, GIVE_UP)
        return {"reply": reply, "outcome": "handoff"}
