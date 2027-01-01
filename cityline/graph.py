"""The call flow. Code picks every step, and every reply is a fixed template or an approved answer."""

import re
import sqlite3
import time
from datetime import datetime
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from cityline import db, records, trace
from cityline.guardrails import DANGER_WORDS, MAX_INPUT_CHARS, MAX_TURNS, NOT_COVERED, clean
from cityline.seed import seed
from cityline.understand import ANSWERS, UnderstandError, understand

GREETING = (
    "You've reached the Lakemont non-emergency demo line. If anyone is in danger, hang up and call 911. "
    "What's going on?"
)
EMERGENCY = "This may be an emergency. Hang up and call 911 right now."
HANDOFF = "I'm passing this to a person. If anyone is in danger, call 911."
GOODBYE = "Thanks for calling. If anyone is in danger, call 911. Goodbye."
DIAL_GREETING = (
    "Hello, this is the Lakemont non-emergency demo line, an automated assistant, calling you back. "
    "If anyone is in danger, hang up and call 911. What's going on?"
)
CALL_OVER = "This call has ended. If anyone is in danger, call 911."
NO_ANSWER = "I don't have an approved answer for that. You can ask for a person."

MAX_TRIES = 2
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


def next_question(state):
    """Return (question, confirming) for whatever the report still needs."""
    if not state.get("kind"):
        return "What's going on?", False
    if not state.get("address_id"):
        return "What's the address? I need the house number and street.", False
    number = f" and a callback number of {' '.join(state['phone'])}" if state.get("phone") else ""
    if state["exact"]:
        return f"I have {state['kind']} at {state['street']}{number}. Is that right?", True
    return f"I couldn't find that exact address. Did you mean {state['street']}, for {state['kind']}{number}?", True


def pick_route(state):
    return state["route"]


class Agent:
    def __init__(self, path, understand=understand, now=datetime.now):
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
        think = {"think_seconds": time.perf_counter() - started}

        if turn.danger:
            return think | {"route": "emergency"}
        if turn.intent == "bye":
            return think | {"route": "goodbye"}
        if turn.intent in ("person", "out_of_scope"):
            return think | {"route": "handoff", "reason": turn.intent}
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
        if turn.address:
            row, exact = db.match_address(self.conn, turn.address)
            if row is None:
                bad = state.get("bad_addresses", 0) + 1
                if bad >= MAX_TRIES:
                    return {"route": "handoff", "reason": "address not found"}
                prefix = "I couldn't find that address in Lakemont. "
                return new | {"bad_addresses": bad, "address_id": None, "route": "ask", "prefix": prefix}
            if row["id"] != state.get("address_id"):
                new |= {"address_id": row["id"], "street": row["street"], "exact": exact}
        changed = "kind" in new or "address_id" in new
        started = bool(state.get("kind") or state.get("address_id"))

        if turn.intent == "question":
            return new | {"route": "question", "topic": turn.topic}
        if changed or turn.intent == "report":
            return new | {"route": "ask"}
        if turn.intent == "yes":
            return new | {"route": "save" if state.get("confirming") else "ask"}
        if turn.intent == "no" and state.get("confirming"):
            return new | {"kind": None, "address_id": None, "route": "ask", "prefix": "Sorry, let's start over. "}
        if turn.intent == "no" and not started:
            return new | {"route": "goodbye"}
        return self.missed(state)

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
        if topic in ANSWERS:
            noted = {"faq_used": state.get("faq_used", []) + [topic]}
        else:
            noted = {"unanswered": state.get("unanswered", []) + [records.redact(state["text"])]}
        return noted | {"reply": f"{ANSWERS.get(topic, NO_ANSWER)} {question}", "confirming": confirming}

    def save(self, state, config):
        _, created = db.add_report(
            self.conn, config["configurable"]["call_id"], state["address_id"], state["kind"], self.now(), state.get("phone")
        )
        result = "I've filed your report" if created else "That's already on our list, and I've added your report"
        reply = f"Thanks. {result} of {state['kind']} at {state['street']}. If anyone is in danger, call 911. Goodbye."
        return {"reply": reply, "outcome": "filed"}

    def handoff(self, state, config):
        db.add_handoff(self.conn, config["configurable"]["call_id"], state["reason"], self.now())
        return {"reply": HANDOFF, "outcome": "handoff"}
