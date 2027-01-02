"""The voice worker. LiveKit carries the audio; our call flow (graph.py) decides every reply.

uv run python -m cityline.agent dev     # while developing
uv run python -m cityline.agent start   # in production
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import time

from livekit import api
from livekit.agents import Agent as LiveKitAgent
from livekit.agents import AgentServer, AgentSession, JobContext, StopResponse, cli, inference, room_io
from livekit.plugins import noise_cancellation

from cityline import providers

providers.load_env()  # before the imports below, which read settings when loaded

from cityline import records, trace  # noqa: E402
from cityline.i18n import LANGS, tr  # noqa: E402
from cityline.web import save_turn  # noqa: E402
from cityline.graph import AGREED, BARE_NO, CONSENT_GREETING, FILLER, HOLD, JOINED, NOBODY, UNAVAILABLE, Agent  # noqa: E402
from cityline.understand import judge_consent, second_opinion, warm_up  # noqa: E402

AGENT_NAME = os.environ.get("CITYLINE_AGENT_NAME", "cityline")  # which agent answers; web and agent must match
DB = os.environ.get("CITYLINE_DB", "cityline.db")
MAX_CALL_SECONDS = 300
MENU = {"1": "en", "2": "hi"}  # the keypad choices on a phone call
MENU_LINES = [  # each read by its own voice
    "Which language would you like? For English, say English, or press one.",
    "हिन्दी के लिए, हिन्दी बोलिए, या दो दबाएँ।",  # "for Hindi, say Hindi or press two"
]
SILENCE_AFTER = 8  # seconds of quiet, once the agent has stopped talking, before it asks again
THINK_TIMEOUT = 25
FILLER_AFTER = 0.6  # seconds of thinking before the caller is told they were heard
TRANSFER = bool(os.environ.get("CITYLINE_STAFF_CODE"))  # with a staff page, give-ups wait for a person
WAIT_FOR_PERSON_SECONDS = int(os.environ.get("CITYLINE_WAIT_SECONDS", "60"))

server = AgentServer()


def call_id(room):
    """The name a call is saved under. A phone call's room is named after the caller's number, so that is hashed."""
    return "phone-" + hashlib.sha256(room.encode()).hexdigest()[:16] if "_" in room else room


def _words(text):
    """Split on spaces, not on letters: Hindi vowel signs aren't "letters", and would cut words into pieces."""
    return [word for word in (part.strip(".,!?;:-–—…\"'()।").lower() for part in text.split()) if word]


def is_echo(heard, saying):
    """Whether what was "heard" is just the agent's own sentence coming back down the line.

    Numbers are never treated as echo (a caller repeats an address), nor is a bare yes, no or language name.
    """
    words = _words(heard)
    if not words or re.search(r"\d", heard) or AGREED.fullmatch(heard) or BARE_NO.fullmatch(heard) or heard.strip(" .!?।").lower() in ("stop", "english", "hindi", "हिन्दी", "हिंदी"):
        return False
    played = set(_words(saying))
    return sum(word in played for word in words) >= 0.75 * len(words)  # an echo comes back a little misheard


def turn_handling(lang):
    """When the caller has finished, and when they are interrupting."""
    # Adaptive: a model on LiveKit Cloud hears the caller's audio and tells a real interruption from noise or "mm-hmm".
    # It doesn't wait for words, which would mean waiting for Whisper. If it is unavailable, any voice interrupts.
    handling = {"interruption": {"mode": "adaptive", "min_duration": 0.5, "false_interruption_timeout": 1.0}}
    if lang == "ru":  # the end-of-turn model has no Russian, so wait a full second of quiet
        return handling | {"turn_detection": "vad", "endpointing": {"min_delay": 1.0}}
    # Runs on this computer and judges from the voice whether a sentence is finished, so a pause isn't the end of it.
    return handling | {"turn_detection": inference.TurnDetector(version="v1-mini"), "endpointing": {"min_delay": 0.5, "max_delay": 1.5}}


def noise_filter():
    """LiveKit's background noise suppression, which only works when LiveKit Cloud carries the call."""
    return noise_cancellation.NC() if ".livekit.cloud" in os.environ.get("LIVEKIT_URL", "") else None


class Call:
    """One phone or web call: take what was heard, ask the call flow, say and publish the answer."""

    def __init__(self, ctx, session, brain, lang):
        self.ctx, self.session, self.brain, self.lang = ctx, session, brain, lang
        self.id = call_id(ctx.room.name)
        self.by_phone = "_" in ctx.room.name  # a phone has no web page to save the transcript
        self.lock = asyncio.Lock()  # one turn at a time, in order
        self.number, self.over, self.tasks, self.timer = 0, False, set(), None
        self.stt, self.consented, self.chose = None, False, False
        self.said = []  # (sentence, its playback) for the last few things said

    def background(self, work):
        task = asyncio.create_task(work)
        self.tasks.add(task)  # keep a reference, or Python may drop the task half-way
        task.add_done_callback(self.tasks.discard)
        return task

    def say(self, text, **options):
        speech = self.session.say(text, **options)
        self.said = self.said[-2:] + [(text, speech)]
        return speech

    async def press(self, digit):
        """A key on the caller's phone answers "which language?"."""
        if digit not in MENU or self.consented or self.over:
            return
        changed = not self.chose or MENU[digit] != self.lang
        self.lang, self.chose = MENU[digit], True
        self.brain.choose_language(self.id, self.lang)
        if self.stt:
            self.stt.lang = self.lang
        if changed:  # give the notice in the language they picked
            notice = tr(self.lang, CONSENT_GREETING)
            self.session.interrupt(force=True)
            await self.publish({"reply": notice, "report": {"needs_consent": True}})
            self.say(notice, allow_interruptions=False)

    def heard_itself(self, heard):
        """True when the words match something still being played."""
        return any(not speech.done() for _, speech in self.said) and is_echo(heard, " ".join(text for text, _ in self.said))

    def think(self, text):
        self.number += 1
        with trace.turn(self.id, self.number, text) as step:
            state = self.brain.take_turn(self.id, text, greeting=CONSENT_GREETING, lang=self.lang)
            step.update(output=state["reply"], metadata={"route": state.get("route"), "outcome": state.get("outcome")})
            return state

    async def after_silence(self):
        """Ask again only if the caller stays quiet after the agent has finished: its own long answer isn't their silence."""
        last = self.said[-1:]
        for _, speech in last:
            await speech
        await asyncio.sleep(SILENCE_AFTER)
        if self.session.user_state == "away" and self.said[-1:] == last:  # nothing new was said meanwhile
            await self.turn("")

    async def publish(self, message):
        try:
            await self.ctx.room.local_participant.publish_data(json.dumps(message), reliable=True, topic="call")
        except Exception:  # the screen is a bonus; the call must go on
            logging.exception("could not update the screen")
        if self.by_phone:
            try:
                await asyncio.to_thread(save_turn, message | {"call_id": self.id})
            except Exception:
                logging.exception("could not save the transcript")

    async def turn(self, text):
        async with self.lock:
            if self.over:
                return
            try:
                thinking = asyncio.create_task(asyncio.wait_for(asyncio.to_thread(self.think, text), THINK_TIMEOUT))
                done, _ = await asyncio.wait({thinking}, timeout=FILLER_AFTER)
                if not done:
                    self.say(tr(self.lang, FILLER))
                state = await thinking
            except Exception:
                logging.exception("turn failed")
                state = {"reply": tr(self.lang, UNAVAILABLE), "outcome": "error"}
                if TRANSFER:
                    state = {"reply": tr(self.lang, HOLD), "outcome": "handoff", "reason": "system error", "text": text}
            outcome = state.get("outcome")
            self.over = bool(outcome)
            self.consented = bool(state.get("consented"))
            self.chose = True  # whatever they said, the language is settled now
            if state.get("lang") and state["lang"] != self.lang:  # the caller spoke Hindi: listen for it from now on
                self.lang = state["lang"]
                if self.stt:
                    self.stt.lang = self.lang
            report = {key: state.get(key) for key in ("kind", "street", "phone", "confirming")}
            report["needs_consent"] = not state.get("consented")
            await self.publish(
                {"heard": text, "reply": state["reply"], "route": state.get("route"), "outcome": outcome, "report": report,
                 "record": state.get("record")}
            )
            notice = state["reply"] == tr(self.lang, CONSENT_GREETING)  # heard in full: a noise cut it short once
            speech = self.say(state["reply"], allow_interruptions=not (outcome or notice))
            if outcome == "handoff" and TRANSFER:
                self.background(self.wait_for_person(speech, state))
            elif outcome:
                self.background(self.hang_up(speech))

    async def hang_up(self, speech=None):
        if speech:
            await speech
        await self.ctx.delete_room()

    def present(self, who):
        return any(identity.startswith(who) for identity in self.ctx.room.remote_participants)

    async def mark(self, details):
        """Tell the staff page about this call. It reads the room's metadata."""
        await self.ctx.api.room.update_room_metadata(
            api.UpdateRoomMetadataRequest(room=self.ctx.room.name, metadata=json.dumps(details, ensure_ascii=False))
        )

    async def wait_for_person(self, speech, state):
        if self.timer and self.timer is not asyncio.current_task():
            self.timer.cancel()  # the time limit is for the assistant, not for a person
        await speech
        self.session.input.set_audio_enabled(False)  # from here nothing the caller says is transcribed
        details = {key: state.get(key) for key in ("reason", "kind", "street", "phone")}
        details |= {"waiting": True, "lang": self.lang, "heard": records.redact(state.get("text") or ""), "since": int(time.time())}
        try:
            await self.mark(details)
            deadline = time.monotonic() + WAIT_FOR_PERSON_SECONDS
            while time.monotonic() < deadline and self.present("caller") and not self.present("staff"):
                await asyncio.sleep(0.5)
            if self.present("staff"):
                await self.mark({"waiting": False})
                await self.publish({"reply": tr(self.lang, JOINED)})
                await self.session.say(tr(self.lang, JOINED), allow_interruptions=False)
                while self.present("caller") and self.present("staff"):
                    await asyncio.sleep(1)
                return await self.hang_up()
        except Exception:
            logging.exception("transfer failed")
        if self.present("caller"):
            await self.publish({"reply": tr(self.lang, NOBODY)})
            await self.hang_up(self.session.say(tr(self.lang, NOBODY), allow_interruptions=False))

    async def time_limit(self):
        await asyncio.sleep(MAX_CALL_SECONDS)
        if self.over:
            return
        self.over = True
        if TRANSFER:
            state = {"reason": "call too long"}
            return await self.wait_for_person(self.session.say(tr(self.lang, HOLD)), state)
        await self.hang_up(self.session.say(tr(self.lang, UNAVAILABLE)))


class Listener(LiveKitAgent):
    def __init__(self, call):
        super().__init__(instructions="")  # no model writes replies here
        self.call = call

    async def on_user_turn_completed(self, turn_ctx, new_message):
        if new_message.text_content:
            await self.call.turn(new_message.text_content)
        raise StopResponse()


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext):
    await ctx.connect()
    brain = Agent(DB, ask_consent=True, follow_up=True, detect_hindi="_" in ctx.room.name and os.environ.get("CITYLINE_STT") == "whisper", judge_consent=judge_consent if os.environ.get("CITYLINE_CONSENT_MODEL") else None, transfer=TRANSFER, check=second_opinion if os.environ.get("CITYLINE_CHECK_MODEL") else None)
    vad = providers.make_vad()
    parts = ctx.room.name.split("-")  # rooms are named call-<language>-<id>
    lang = parts[1] if len(parts) > 2 and parts[1] in LANGS else "en"
    stt = providers.make_stt(vad, lang, ignore=lambda heard: call.heard_itself(heard))
    session = AgentSession(
        # `call` exists by the time anyone speaks. Dropping its own words lets LiveKit carry on with the sentence.
        stt=stt,
        tts=providers.make_tts(lang),
        vad=vad,
        turn_handling=turn_handling(lang),
        user_away_timeout=10,
        # LiveKit otherwise throws away what the caller says in the agent's first 3 seconds of speech, to guard against echo.
        aec_warmup_duration=None,
    )
    call = Call(ctx, session, brain, lang)
    call.stt = stt
    if brain.detect_hindi:
        stt.detect = lambda: not (call.consented or call.chose) and call.lang == "en"
    call.background(asyncio.to_thread(warm_up))  # runs while the greeting plays

    async def cleanup():
        try:
            brain.end_call(call.id)
        finally:
            brain.close()
        trace.flush()

    ctx.add_shutdown_callback(cleanup)

    # Why a reply broke up or stopped: no words are logged, only what happened and when.
    session.on("agent_false_interruption", lambda event: logging.info("false interruption, resumed=%s", event.resumed))
    session.on("agent_state_changed", lambda event: logging.info("agent %s -> %s", event.old_state, event.new_state))

    @session.on("user_state_changed")
    def silence(event):
        if event.new_state == "away":
            call.background(call.after_silence())

    @ctx.room.on("sip_dtmf_received")
    def keypad(event):
        call.background(call.press(event.digit))

    @ctx.room.on("data_received")
    def typed(packet):
        if packet.topic == "typed":
            session.interrupt(force=not call.over)  # a tap on the consent button cuts the notice
            call.background(call.turn(packet.data.decode(errors="replace")[:300]))

    await session.start(agent=Listener(call), room=ctx.room, room_options=room_io.RoomOptions(text_input=False, audio_input=room_io.AudioInputOptions(noise_cancellation=noise_filter())),
                        record=False)  # keep LiveKit from storing audio and transcripts, which the phone mask never sees
    await ctx.wait_for_participant()
    lines = MENU_LINES if brain.detect_hindi else [tr(lang, CONSENT_GREETING)]  # a phone is asked its language first
    await call.publish({"reply": " ".join(lines), "report": {"needs_consent": True}})
    # The consent notice is heard in full: a noise on the line cut it short. Everything after it can be interrupted.
    for line in lines:
        call.say(line, allow_interruptions=False)
    call.timer = call.background(call.time_limit())


if __name__ == "__main__":
    warm_up()  # before the first call, so nobody waits for a model to load
    cli.run_app(server)
