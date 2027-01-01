"""The voice worker. LiveKit carries the audio; our call flow (graph.py) decides every reply.

uv run python -m cityline.agent dev     # while developing
uv run python -m cityline.agent start   # in production
"""

import asyncio
import hashlib
import json
import logging
import os
import time

from livekit import api
from livekit.agents import Agent as LiveKitAgent
from livekit.agents import AgentServer, AgentSession, JobContext, StopResponse, cli, room_io

from cityline import providers

providers.load_env()  # before the imports below, which read settings when loaded

from cityline import records, trace  # noqa: E402
from cityline.i18n import LANGS, tr  # noqa: E402
from cityline.web import save_turn  # noqa: E402
from cityline.graph import CONSENT_GREETING, HOLD, JOINED, NOBODY, UNAVAILABLE, Agent  # noqa: E402
from cityline.understand import second_opinion, warm_up  # noqa: E402

AGENT_NAME = os.environ.get("CITYLINE_AGENT_NAME", "cityline")  # which agent answers; web and agent must match
DB = os.environ.get("CITYLINE_DB", "cityline.db")
MAX_CALL_SECONDS = 300
THINK_TIMEOUT = 25
TRANSFER = bool(os.environ.get("CITYLINE_STAFF_CODE"))  # with a staff page, give-ups wait for a person
WAIT_FOR_PERSON_SECONDS = int(os.environ.get("CITYLINE_WAIT_SECONDS", "60"))

server = AgentServer()


def call_id(room):
    """The name a call is saved under. A phone call's room is named after the caller's number, so that is hashed."""
    return "phone-" + hashlib.sha256(room.encode()).hexdigest()[:16] if "_" in room else room


class Call:
    """One phone or web call: take what was heard, ask the call flow, say and publish the answer."""

    def __init__(self, ctx, session, brain, lang):
        self.ctx, self.session, self.brain, self.lang = ctx, session, brain, lang
        self.id = call_id(ctx.room.name)
        self.by_phone = "_" in ctx.room.name  # a phone has no web page to save the transcript
        self.lock = asyncio.Lock()  # one turn at a time, in order
        self.number, self.over, self.tasks, self.timer = 0, False, set(), None

    def background(self, work):
        task = asyncio.create_task(work)
        self.tasks.add(task)  # keep a reference, or Python may drop the task half-way
        task.add_done_callback(self.tasks.discard)
        return task

    def think(self, text):
        self.number += 1
        with trace.turn(self.id, self.number, text) as step:
            state = self.brain.take_turn(self.id, text, greeting=CONSENT_GREETING, lang=self.lang)
            step.update(output=state["reply"], metadata={"route": state.get("route"), "outcome": state.get("outcome")})
            return state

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
                state = await asyncio.wait_for(asyncio.to_thread(self.think, text), THINK_TIMEOUT)
            except Exception:
                logging.exception("turn failed")
                state = {"reply": tr(self.lang, UNAVAILABLE), "outcome": "error"}
                if TRANSFER:
                    state = {"reply": tr(self.lang, HOLD), "outcome": "handoff", "reason": "system error", "text": text}
            outcome = state.get("outcome")
            self.over = bool(outcome)
            report = {key: state.get(key) for key in ("kind", "street", "phone", "confirming")}
            report["needs_consent"] = not state.get("consented")
            await self.publish(
                {"heard": text, "reply": state["reply"], "route": state.get("route"), "outcome": outcome, "report": report,
                 "record": state.get("record")}
            )
            speech = self.session.say(state["reply"], allow_interruptions=not outcome)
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
    brain = Agent(DB, ask_consent=True, transfer=TRANSFER, check=second_opinion if os.environ.get("CITYLINE_CHECK_MODEL") else None)
    vad = providers.make_vad()
    parts = ctx.room.name.split("-")  # rooms are named call-<language>-<id>
    lang = parts[1] if len(parts) > 2 and parts[1] in LANGS else "en"
    session = AgentSession(
        stt=providers.make_stt(vad, lang),
        tts=providers.make_tts(lang),
        vad=vad,
        # Wait a full second of quiet, so a caller who pauses to think isn't cut off.
        turn_handling={"turn_detection": "vad", "endpointing": {"min_delay": 1.0}, "interruption": {"mode": "vad", "min_words": 2}},
        user_away_timeout=10,
    )
    call = Call(ctx, session, brain, lang)
    call.background(asyncio.to_thread(warm_up))  # runs while the greeting plays

    async def cleanup():
        try:
            brain.end_call(call.id)
        finally:
            brain.close()
        trace.flush()

    ctx.add_shutdown_callback(cleanup)

    @session.on("user_state_changed")
    def silence(event):
        if event.new_state == "away":
            call.background(call.turn(""))

    @ctx.room.on("data_received")
    def typed(packet):
        if packet.topic == "typed":
            session.interrupt()
            call.background(call.turn(packet.data.decode(errors="replace")[:300]))

    await session.start(agent=Listener(call), room=ctx.room, room_options=room_io.RoomOptions(text_input=False),
                        record=False)  # keep LiveKit from storing audio and transcripts, which the phone mask never sees
    await ctx.wait_for_participant()
    greeting = tr(lang, CONSENT_GREETING)
    await call.publish({"reply": greeting, "report": {"needs_consent": True}})
    session.say(greeting)
    call.timer = call.background(call.time_limit())


if __name__ == "__main__":
    warm_up()  # before the first call, so nobody waits for a model to load
    cli.run_app(server)
