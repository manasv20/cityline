"""The call flow. Code picks every step. Replies are fixed templates or approved answers, except checked small talk."""

import re
import sqlite3
import time
from datetime import datetime
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from cityline import db, i18n, nyc, records, trace
from cityline.i18n import tr
from cityline.guardrails import DANGER_WORDS, MAX_INPUT_CHARS, FINE_WORDS, MAX_TURNS, NOT_COVERED, clean, safe_chat
from cityline.seed import seed
from cityline.understand import ANSWERS, Turn, UnderstandError, understand

_NOTICE = (
    "I'm an AI assistant on an unofficial New York City demo, not the city or 311. "
    "This call is being recorded as a written transcript, so hang up if you don't agree. "
    "In an emergency, call 911. What's going on?"
)
GREETING = "Hi, " + _NOTICE
CONSENT_QUESTION = "Do you consent to talking to an AI agent? Please say yes or no."
CONSENT_GREETING = (
    "Hello, this is an unofficial New York City demo, not the city or 311. This call is being recorded. "
    f"If anyone is in danger, call 911. {CONSENT_QUESTION}"
)
CONSENT_AGAIN = "I just need a yes or a no. Is it okay to record this call and talk with me, an AI?"
SMALL_TALK = "I'm an AI, here for noise, fireworks and New Year's questions. "
NO_CONSENT = "Understood, I'll end the call now. You can reach the city by calling 311. In an emergency, call 911."
AGREED = re.compile(rf"\W*((yes|yeah|yep|yup|sure|ok|okay|i (do|consent|agree)|that's fine|go ahead)\b(?!.*\b(not|don't)\b)|{i18n.YES}).*", re.IGNORECASE)
REFUSED = re.compile(rf"\b(no|nope|nah|not|don't|do not|stop)\b|{i18n.NO}", re.IGNORECASE)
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

# Used only when staff can join a call (transfer=True)
HOLD = "I'll get a person for you. Please stay on the line."
JOINED = "A person is on the line now. Go ahead."
NOBODY = "Sorry, nobody is free right now. Please call 311. If anyone is in danger, call 911."

NUMBER_APART = "I couldn't separate the house number. Say the number, pause, then the street. "
CANT_HELP = "Sorry, I can't help with that. For other city matters, call 311. "
MAX_TRIES = 4  # three retries, then stop
MAX_CHATS = 4  # after this much small talk, treat more as not understood
HOUSE_NUMBER = re.compile(r"\d+(-\d+)?[a-z]?\s", re.IGNORECASE)  # "350 5th Ave", not "42nd and 5th"
NOTHING_MORE = re.compile(rf"\W*(no+|nope|nah|no thanks?( you)?|no that'?s (all|it)|nothing( else)?|{i18n.NOTHING_MORE}|{i18n.NO})\W*", re.IGNORECASE)
DONT_KNOW = re.compile(rf"\b(don'?t|do not) (know|have)\b|\bnot sure\b|\bno idea\b|\bno (house )?number\b|{i18n.DONT_KNOW}", re.IGNORECASE)
# Words a caller uses for each kind. Needed only to change a kind already recorded.
KIND_WORDS = {
    "noise": re.compile(rf"\b(noise|noisy|loud|music|party|shouting|barking)|{i18n.NOISE}", re.IGNORECASE),
    "fireworks": re.compile(rf"\b(firework|firecracker|rocket)|{i18n.FIREWORKS}", re.IGNORECASE),
}


WHATS_WRONG = "What's going on?"
THANKS_WHATS_WRONG = "Thank you. What's going on?"
ASK_LANDMARK = "What are the nearest cross streets or a landmark, and which borough?"
ASK_BOROUGH = "Which borough is that in?"
ASK_ADDRESS = "What's the address? I need the house number and street."
CONFIRM = "I have {kind} at {street}. Is that right?"
CONFIRM_PHONE = "I have {kind} at {street} and a callback number of {phone}. Is that right?"
DID_YOU_MEAN = "I couldn't find that exact address. Did you mean {street}, for {kind}?"
DID_YOU_MEAN_PHONE = "I couldn't find that exact address. Did you mean {street}, for {kind} and a callback number of {phone}?"
NOT_FOUND = "I couldn't find that address in New York City. "
NO_FULL_NUMBER = "I didn't catch a full callback number, so I won't save one. "
START_OVER = "Sorry, let's start over. "
DIDNT_CATCH = "Sorry, I didn't catch that. "
SPOT = "the spot you described in {borough}"
_AFTER = " of {kind} at {street}. Nothing was sent to the city, so call 311 to report it. If anyone is in danger, call 911. Goodbye."
FILED = "Thanks. I've recorded your demo report" + _AFTER
ALREADY_FILED = "Thanks. That's already on the demo list, and I've added your report" + _AFTER
SENTENCES = [  # everything that gets translated, apart from the knowledge base
    CONSENT_GREETING, CONSENT_QUESTION, CONSENT_AGAIN, SMALL_TALK, NO_CONSENT, EMERGENCY, HANDOFF, NO_PERSON, GIVE_UP, UNAVAILABLE, GOODBYE, CALL_OVER,
    NO_ANSWER, NUMBER_APART, CANT_HELP, WHATS_WRONG, THANKS_WHATS_WRONG, ASK_LANDMARK, ASK_BOROUGH, ASK_ADDRESS, CONFIRM,
    CONFIRM_PHONE, DID_YOU_MEAN, DID_YOU_MEAN_PHONE, NOT_FOUND, NO_FULL_NUMBER, START_OVER, DIDNT_CATCH, SPOT, FILED,
    ALREADY_FILED, HOLD, JOINED, NOBODY, "noise", "fireworks",
]  # fmt: skip


class State(TypedDict, total=False):
    lang: str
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
    consented: bool
    chats: int
    chat_line: str | None  # the model-written sentence in this reply, if any
    pending_address: str | None  # waiting to hear the borough
    landmark_wanted: bool  # no house number, so we asked for cross streets or a landmark
    location: str | None  # that description, unverified


FIRST_ONE = re.compile(r"^one\b", re.IGNORECASE)  # "One Centre Street". Only "one": Ten Eyck Street is a street name
BOROUGH_FILLER = re.compile(r"\b(it'?s|that'?s|i'?m|in|the|please|en|el)\b|[ ,.!。]", re.IGNORECASE)  # "in the Bronx, please"


def next_question(state):
    """Return (question, confirming) for whatever the report still needs."""
    lang = state.get("lang", "en")
    if not state.get("kind"):
        return tr(lang, WHATS_WRONG), False
    if state.get("landmark_wanted"):
        return tr(lang, ASK_LANDMARK), False
    if state.get("pending_address"):
        return tr(lang, ASK_BOROUGH), False
    if not state.get("address_id"):
        return tr(lang, ASK_ADDRESS), False
    values = {"kind": tr(lang, state["kind"]), "street": state["street"]}
    if state.get("phone"):
        values["phone"] = " ".join(state["phone"])
        return tr(lang, CONFIRM_PHONE if state["exact"] else DID_YOU_MEAN_PHONE, **values), True
    return tr(lang, CONFIRM if state["exact"] else DID_YOU_MEAN, **values), True


def said(state, sentence, **values):
    return tr(state.get("lang", "en"), sentence, **values)


def pick_route(state):
    return state["route"]


class Agent:
    def __init__(self, path, understand=understand, now=datetime.now, find_address=nyc.find_address, check=None, ask_consent=False, transfer=False):
        self.transfer = transfer  # give-ups keep the caller on the line for a person
        self.ask_consent = ask_consent  # the voice agent asks; scripted tests start after the yes
        self.check = check  # a second opinion on which approved answer fits; both must agree
        self.find_address = find_address
        self.understand = understand
        self.now = now
        self.conn = db.connect(path)
        seed(self.conn)
        self.saver_conn = sqlite3.connect(path, check_same_thread=False)
        steps = {
            "emergency": lambda state: {"reply": said(state, EMERGENCY), "outcome": "emergency"},
            "goodbye": lambda state: {"reply": said(state, GOODBYE), "outcome": "ended"},
            "handoff": self.handoff,
            "ask": self.ask,
            "question": self.question,
            "chat": self.chat,
            "save": self.save,
            "consent": lambda state: {"reply": state["prefix"]},
            "declined": self.declined,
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

    def take_turn(self, call_id, text, greeting=GREETING, lang="en"):
        """Handle one thing the caller said. Returns the call's state, including `reply` and `outcome`."""
        config = {"configurable": {"thread_id": call_id, "call_id": call_id}, "callbacks": trace.callbacks(), "run_name": "run-call-flow"}
        saved = self.graph.get_state(config).values
        if saved.get("outcome"):
            return {"reply": tr(saved.get("lang", "en"), CALL_OVER), "outcome": "ended"}
        text = i18n.english_boroughs(clean(text))[:MAX_INPUT_CHARS]
        turn = {"text": text, "prefix": "", "chat_line": None, "think_seconds": 0.0, "turns": saved.get("turns", 0) + 1, "lang": saved.get("lang", lang)}
        if not saved:
            turn["agent_said"] = tr(lang, greeting)  # what the agent opened with, for the model to read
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
        if self.ask_consent and not state.get("consented"):  # nothing goes to the model before the yes
            return self.consent(state, text)
        if not text:
            return self.missed(state)
        if state.get("turns", 0) > MAX_TURNS:
            return {"route": "handoff", "reason": "call too long"}
        # The answer to "which borough?" needs no model, which can take a bare "Manhattan" for a question.
        if state.get("pending_address") and nyc.BOROUGHS.search(text) and not BOROUGH_FILLER.sub("", nyc.BOROUGHS.sub("", text)):
            return self.route(state, Turn(intent="report", kind=None, address=None, phone=None, topic=None, danger=False))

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
        if turn.intent == "chat" and not (turn.address or turn.phone):
            chats = state.get("chats", 0) + 1
            if chats > MAX_CHATS:
                return think | self.missed(state)
            return think | {"route": "chat", "chats": chats, "chat_line": safe_chat(turn.reply, state.get("lang", "en"))}
        if turn.intent == "out_of_scope":  # say so plainly, and allow the same three retries
            misses = state.get("misses", 0) + 1
            if misses >= MAX_TRIES:
                return think | {"route": "handoff", "reason": turn.intent}
            return think | {"route": "ask", "misses": misses, "prefix": said(state, CANT_HELP)}
        return think | self.route(state, turn)

    def consent(self, state, text):
        if AGREED.fullmatch(text):
            return {"consented": True, "misses": 0, "route": "consent", "prefix": said(state, THANKS_WHATS_WRONG)}
        misses = state.get("misses", 0) + 1
        if REFUSED.search(text) or misses >= MAX_TRIES:
            return {"route": "declined"}
        return {"route": "consent", "misses": misses, "prefix": said(state, CONSENT_AGAIN)}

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
                new["prefix"] = said(state, NO_FULL_NUMBER)
        words = [kind for kind, pattern in KIND_WORDS.items() if pattern.search(state["text"])]
        if turn.intent == "report" and len(words) == 1:  # the caller's own word beats the model's guess
            turn = turn.model_copy(update={"kind": words[0]})
        if turn.kind and turn.kind != state.get("kind"):
            # A model may guess a kind from a bare address, so a recorded one changes only if the caller says so.
            if not state.get("kind") or KIND_WORDS[turn.kind].search(state["text"]):
                new["kind"] = turn.kind
                new["description"] = records.redact(state["text"])
        heard_address = turn.address if turn.address and nyc.BOROUGHS.sub("", turn.address).strip(" ,.") else None  # "Manhattan" alone
        if heard_address:
            heard_address = FIRST_ONE.sub("1", heard_address)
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
                prefix = said(state, NUMBER_APART) if unnumbered and re.search(r"\d", heard_address) else ""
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
                prefix = said(state, NOT_FOUND)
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
            return new | cleared | {"route": "ask", "prefix": said(state, START_OVER)}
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
        spot = said(state, SPOT, borough=borough)
        return {"route": "ask", "landmark_wanted": False, "location": location, "address_id": row["id"], "street": spot, "exact": True}

    def missed(self, state):
        misses = state.get("misses", 0) + 1
        if misses >= MAX_TRIES:
            return {"route": "handoff", "reason": "not understood"}
        return {"route": "ask", "misses": misses, "prefix": said(state, DIDNT_CATCH)}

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
        return noted | {"reply": f"{said(state, ANSWERS.get(topic, NO_ANSWER))} {question}", "confirming": confirming}

    def chat(self, state):
        """Answer small talk, then come back to whatever the report still needs."""
        question, confirming = next_question(state)
        line = state.get("chat_line") or said(state, SMALL_TALK).strip()
        return {"reply": f"{line} {question}", "confirming": confirming}

    def save(self, state, config):
        _, created = db.add_report(
            self.conn, config["configurable"]["call_id"], state["address_id"], state["kind"], self.now(), state.get("phone")
        )
        reply = said(state, FILED if created else ALREADY_FILED, kind=said(state, state["kind"]), street=state["street"])
        return {"reply": reply, "outcome": "filed"}

    def declined(self, state, config):
        if self.transfer:  # someone who won't talk to an AI gets a person instead
            return self.handoff(state | {"reason": "no consent"}, config) | {"reason": "no consent"}
        return {"reply": said(state, NO_CONSENT), "outcome": "ended"}

    def handoff(self, state, config):
        db.add_handoff(self.conn, config["configurable"]["call_id"], state["reason"], self.now())
        reason = state["reason"]
        if self.transfer:
            reply = HOLD
        elif reason.startswith(("system error", "address lookup failed", "call too long")):
            reply = UNAVAILABLE
        else:
            reply = {"out_of_scope": HANDOFF, "person": NO_PERSON}.get(reason, GIVE_UP)
        return {"reply": said(state, reply), "outcome": "handoff"}
