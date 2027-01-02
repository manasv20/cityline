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
# The whole reply has to be agreement: "okay, wait, what is this?" starts with yes and is not consent.
AGREEING = (
    r"yes|yeah|yep|yup|sure|ok|okay|absolutely|of course|certainly|i do|i am|i consent|i agree|that's fine|that is fine|fine by me|"
    r"go ahead|no problem|please|thank you|ठीक है|जी हाँ|जी हां|मैं सहमत हूँ|मैं सहमत हूं|是的|我同意|конечно|আমি সম্মত|"
)
AGREED = re.compile(rf"(\W*({AGREEING}{i18n.YES}))+\W*", re.IGNORECASE)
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
# "Hindi" said in either language, or anything at all in Hindi
SAID_HINDI = re.compile(r"[\u0900-\u097f]|\b(hindi|hindhi|hinglish)\b", re.IGNORECASE)
# A report is saved only when the whole reply agrees. The model's "yes" alone isn't enough: it gave one for "I'm sorry".
CONFIRMED = re.compile(
    rf"(\W*(yes|yeah|yep|yup|sure|ok|okay|correct|right|exactly|that's (right|correct|it)|that is (right|correct)|"
    rf"it is|please do|please|go ahead|that works|absolutely|of course|thank you|thanks|सही है|सही|जी हाँ|जी हां|{i18n.YES}))+\W*",
    re.IGNORECASE,
)
# A whole reply that is only yes or no. It answers the read-back without waiting seconds for the model.
BARE_YES = re.compile(rf"(\W*(yes|yeah|yep|correct|that's (right|correct)|{i18n.YES}))+\W*", re.IGNORECASE)
BARE_NO = re.compile(rf"(\W*(no|nope|{i18n.NO}))+\W*", re.IGNORECASE)
NOTHING_MORE = re.compile(rf"\W*(no+|nope|nah|no,? thanks?( you)?|no,? that'?s (all|it)(,? thank(s| you))?|nothing( else)?(,? thank(s| you))?|(we'?re|we are|i'?m|i am) (all )?(good|set|done|fine)(,? thank(s| you))?|{i18n.NOTHING_MORE}|{i18n.NO})\W*", re.IGNORECASE)
STARTS_NO = re.compile(rf"\W*(no|nope|nah|{i18n.NO})(?=\W|$)", re.IGNORECASE)
# More than a bare "no", so it can't be an answer to anything: code ends the call, with no model to mistake it for chat.
GOODBYE_PHRASE = re.compile(rf"(\W*(no,? that'?s (all|it)|धन्यवाद|{i18n.NOTHING_MORE}))+\W*", re.IGNORECASE)
DONT_KNOW = re.compile(rf"\b(don'?t|do not) (know|have)\b|\bnot sure\b|\bno idea\b|\bno (house )?number\b|{i18n.DONT_KNOW}", re.IGNORECASE)
# Words a caller uses for each kind. Needed only to change a kind already recorded.
KIND_WORDS = {
    "noise": re.compile(rf"\b(noise|noisy|loud|music|party|shouting|barking)|{i18n.NOISE}", re.IGNORECASE),
    "fireworks": re.compile(rf"\b(firework|firecracker|rocket)|{i18n.FIREWORKS}", re.IGNORECASE),
}


WHATS_WRONG = "What's going on?"
FILLER = "Got it."  # said by the voice agent while the model is still thinking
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
ANYTHING_ELSE = "Is there anything else I can help you with?"
# Used when the caller is kept on the line after a report (follow_up=True)
_MORE = " of {kind} at {street}. Nothing was sent to the city, so call 311 to report it. " + ANYTHING_ELSE
FILED_MORE = "Thanks. I've recorded your demo report" + _MORE
ALREADY_FILED_MORE = "Thanks. That's already on the demo list, and I've added your report" + _MORE
SENTENCES = [  # everything that gets translated, apart from the knowledge base
    CONSENT_GREETING, CONSENT_QUESTION, CONSENT_AGAIN, SMALL_TALK, NO_CONSENT, EMERGENCY, HANDOFF, NO_PERSON, GIVE_UP, UNAVAILABLE, GOODBYE, CALL_OVER,
    NO_ANSWER, FILLER, NUMBER_APART, CANT_HELP, WHATS_WRONG, THANKS_WHATS_WRONG, ASK_LANDMARK, ASK_BOROUGH, ASK_ADDRESS, CONFIRM,
    CONFIRM_PHONE, DID_YOU_MEAN, DID_YOU_MEAN_PHONE, NOT_FOUND, NO_FULL_NUMBER, START_OVER, DIDNT_CATCH, SPOT, FILED,
    ALREADY_FILED, ANYTHING_ELSE, FILED_MORE, ALREADY_FILED_MORE, HOLD, JOINED, NOBODY, "noise", "fireworks",
]  # fmt: skip


# A reply that is only an address, borough included. Code reads it at once, with no wait for the model.
PLAIN_ADDRESS = re.compile(
    r"\W*(?:(?:the address is|address is|it'?s|i'?m at|at)\s+)?"
    r"(\d+(?:-\d+)?(?:st|nd|rd|th)?\s+(?:[\w' ]+?\s+)?(?:avenue|street|road|drive|place|boulevard),?\s*(?:manhattan|brooklyn|queens|bronx|staten island))\W*",
    re.IGNORECASE,
)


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
    filed: dict  # the last report saved on this call
    picking: bool  # this turn answered the language question
    reports: int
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
    def __init__(self, path, understand=understand, now=datetime.now, find_address=nyc.find_address, check=None, ask_consent=False, transfer=False, judge_consent=None, follow_up=False, detect_hindi=False):
        self.detect_hindi = detect_hindi  # a phone line: no language was chosen, so the first Hindi words choose it
        self.follow_up = follow_up  # after a report, ask if there's anything else instead of ending the call
        self.transfer = transfer  # give-ups keep the caller on the line for a person
        self.judge_consent = judge_consent  # reads an answer that is neither a plain yes nor a plain no
        self.chosen = {}  # call id -> the language picked on the keypad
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
            "goodbye": lambda state: {"reply": said(state, GOODBYE), "outcome": "filed" if state.get("filed") else "ended"},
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

    def choose_language(self, call_id, lang):
        self.chosen[call_id] = lang

    def take_turn(self, call_id, text, greeting=GREETING, lang="en"):
        """Handle one thing the caller said. Returns the call's state, including `reply` and `outcome`."""
        config = {"configurable": {"thread_id": call_id, "call_id": call_id}, "callbacks": trace.callbacks(), "run_name": "run-call-flow"}
        saved = self.graph.get_state(config).values
        if saved.get("outcome"):
            return {"reply": tr(saved.get("lang", "en"), CALL_OVER), "outcome": "ended"}
        text = i18n.english_boroughs(clean(text))[:MAX_INPUT_CHARS]
        turn = {"text": text, "prefix": "", "chat_line": None, "think_seconds": 0.0, "turns": saved.get("turns", 0) + 1, "lang": saved.get("lang", lang)}
        if not saved.get("consented"):
            turn["lang"] = self.chosen.get(call_id, turn["lang"])
        # On the phone the agent has just asked "which language?", so the first answer picks it: never a yes to consent.
        picking = self.detect_hindi and not saved and call_id not in self.chosen
        turn["picking"] = picking
        if picking:
            turn["lang"] = "hi" if SAID_HINDI.search(text) else "en"
        if not saved:
            turn["agent_said"] = tr(lang, greeting)  # what the agent opened with, for the model to read
        state = self.graph.invoke(turn, config)
        self.graph.update_state(config, {"agent_said": state["reply"]})
        if state.get("outcome"):
            state["record"] = self.record(call_id, state["outcome"], state)
        return state

    def record(self, call_id, outcome, state):
        """Save the call's structured result once, and return it."""
        if state.get("filed") and outcome in ("filed", "abandoned"):  # a report was made, whatever happened after it
            outcome, state = "filed", {**state, **state["filed"]}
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
        if state.get("filed") and not (state.get("kind") or state.get("address_id")):  # we asked "anything else?"
            if not text or NOTHING_MORE.fullmatch(text) or GOODBYE_PHRASE.fullmatch(text):
                return {"route": "goodbye"}
            if BARE_YES.fullmatch(text):
                return {"route": "ask", "misses": 0, "prefix": ""}
        if not text:
            return self.missed(state)
        if state.get("turns", 0) > MAX_TURNS:
            return {"route": "handoff", "reason": "call too long"}
        # The answer to "which borough?" needs no model, which can take a bare "Manhattan" for a question.
        if state.get("pending_address") and nyc.BOROUGHS.search(text) and not BOROUGH_FILLER.sub("", nyc.BOROUGHS.sub("", text)):
            return self.route(state, Turn(intent="report", kind=None, address=None, phone=None, topic=None, danger=False))

        bare = "yes" if BARE_YES.fullmatch(text) else "no" if BARE_NO.fullmatch(text) else None
        if state.get("confirming") and bare:
            return self.route(state, Turn(intent=bare, kind=None, address=None, phone=None, topic=None, danger=False))

        if GOODBYE_PHRASE.fullmatch(text) and not (state.get("kind") or state.get("address_id")) and text.strip(" .!।") != "धन्यवाद":
            return {"route": "goodbye"}

        plain = PLAIN_ADDRESS.fullmatch(text)
        if plain and state.get("kind") and not state.get("address_id"):
            return self.route(state, Turn(intent="report", kind=None, address=plain[1], phone=None, topic=None, danger=False))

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
        # "Anything else?" "No, we're good": with nothing new in it, a reply that starts with no is a goodbye.
        idle = state.get("filed") and not (state.get("kind") or state.get("address_id"))
        if idle and turn.intent in ("chat", "no") and not (turn.kind or turn.address) and STARTS_NO.match(text):
            return think | {"route": "goodbye"}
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
        if state.get("picking"):  # they haven't heard the notice in their language yet
            return {"route": "consent", "prefix": said(state, CONSENT_GREETING)}
        verdict = "yes" if AGREED.fullmatch(text) else "no" if BARE_NO.fullmatch(text) else None
        if verdict is None and text and self.judge_consent:
            verdict = self.judge_consent(text)
        elif verdict is None and REFUSED.search(text):
            verdict = "no"
        if verdict == "yes":
            return {"consented": True, "misses": 0, "route": "consent", "prefix": said(state, THANKS_WHATS_WRONG)}
        misses = state.get("misses", 0) + 1
        if verdict == "no" or misses >= MAX_TRIES:
            return {"route": "declined"}
        return {"route": "consent", "misses": misses, "prefix": said(state, CONSENT_AGAIN)}

    def route(self, state, turn):
        """Record any details, then pick the next step."""
        # A model can call an address a question, when the agent's last line was about something else. The caller
        # saying a house number while we still need the address settles it.
        number = turn.address and re.match(r"\d+", turn.address)  # "205th" counts: it is asked for again, not ignored
        if turn.intent == "question" and number and number[0] in state["text"] and not state.get("address_id"):
            turn = turn.model_copy(update={"intent": "report", "kind": None, "topic": None})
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
            if not state.get("confirming"):
                return new | {"route": "ask"}
            return new | ({"route": "save"} if CONFIRMED.fullmatch(state["text"]) else self.missed(state))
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
        call_id, number = config["configurable"]["call_id"], state.get("reports", 0)
        _, created = db.add_report(  # the store keeps one report per name, so a second one needs its own
            self.conn, f"{call_id}#{number + 1}" if number else call_id, state["address_id"], state["kind"], self.now(), state.get("phone")
        )
        values = {"kind": said(state, state["kind"]), "street": state["street"]}
        if not self.follow_up:
            return {"reply": said(state, FILED if created else ALREADY_FILED, **values), "outcome": "filed"}
        filed = {key: state.get(key) for key in ("kind", "street", "location", "description")}
        cleared = {"kind": None, "address_id": None, "street": None, "location": None, "description": None,
                   "pending_address": None, "confirming": False, "misses": 0}  # fmt: skip
        return cleared | {"reply": said(state, FILED_MORE if created else ALREADY_FILED_MORE, **values), "filed": filed, "reports": number + 1}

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
