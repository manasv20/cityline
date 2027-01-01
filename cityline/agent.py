"""The voice worker. LiveKit carries the audio; our call flow (graph.py) decides every reply.

uv run python -m cityline.agent dev     # while developing
uv run python -m cityline.agent start   # in production
"""

import asyncio
import json
import logging
import os

from livekit.agents import Agent as LiveKitAgent
from livekit.agents import AgentServer, AgentSession, JobContext, StopResponse, cli, room_io

from cityline import providers

providers.load_env()  # before the imports below, which read settings when loaded

from cityline import trace  # noqa: E402
from cityline.graph import DIAL_GREETING, Agent  # noqa: E402
from cityline.understand import second_opinion  # noqa: E402

AGENT_NAME = "cityline"
DB = os.environ.get("CITYLINE_DB", "cityline.db")
MAX_CALL_SECONDS = 300
THINK_TIMEOUT = 25
SORRY = "Something went wrong on our side. If anyone is in danger, call 911. Please call again."

server = AgentServer()


class Call:
    """One phone or web call: take what was heard, ask the call flow, say and publish the answer."""

    def __init__(self, ctx, session, brain):
        self.ctx, self.session, self.brain = ctx, session, brain
        self.lock = asyncio.Lock()  # one turn at a time, in order
        self.number, self.over, self.tasks = 0, False, set()

    def background(self, work):
        task = asyncio.create_task(work)
        self.tasks.add(task)  # keep a reference, or Python may drop the task half-way
        task.add_done_callback(self.tasks.discard)

    def think(self, text):
        self.number += 1
        with trace.turn(self.ctx.room.name, self.number, text) as step:
            state = self.brain.take_turn(self.ctx.room.name, text, greeting=DIAL_GREETING)
            step.update(output=state["reply"], metadata={"route": state.get("route"), "outcome": state.get("outcome")})
            return state

    async def publish(self, message):
        try:
            await self.ctx.room.local_participant.publish_data(json.dumps(message), reliable=True, topic="call")
        except Exception:  # the screen is a bonus; the call must go on
            logging.exception("could not update the screen")

    async def turn(self, text):
        async with self.lock:
            if self.over:
                return
            try:
                state = await asyncio.wait_for(asyncio.to_thread(self.think, text), THINK_TIMEOUT)
            except Exception:
                logging.exception("turn failed")
                state = {"reply": SORRY, "outcome": "error"}
            outcome = state.get("outcome")
            self.over = bool(outcome)
            report = {key: state.get(key) for key in ("kind", "street", "phone", "confirming")}
            await self.publish(
                {"heard": text, "reply": state["reply"], "route": state.get("route"), "outcome": outcome, "report": report,
                 "record": state.get("record")}
            )
            speech = self.session.say(state["reply"], allow_interruptions=not outcome)
            if outcome:
                self.background(self.hang_up(speech))

    async def hang_up(self, speech=None):
        if speech:
            await speech
        await self.ctx.delete_room()

    async def time_limit(self):
        await asyncio.sleep(MAX_CALL_SECONDS)
        self.over = True
        await self.hang_up(self.session.say("This call has reached its time limit. If anyone is in danger, call 911."))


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
    brain = Agent(DB, check=second_opinion if os.environ.get("CITYLINE_CHECK_MODEL") else None)
    vad = providers.make_vad()
    session = AgentSession(
        stt=providers.make_stt(vad),
        tts=providers.make_tts(),
        vad=vad,
        # Wait a full second of quiet, so a caller who pauses to think isn't cut off.
        turn_handling={"turn_detection": "vad", "endpointing": {"min_delay": 1.0}, "interruption": {"mode": "vad", "min_words": 2}},
        user_away_timeout=10,
    )
    call = Call(ctx, session, brain)

    async def cleanup():
        try:
            brain.end_call(ctx.room.name)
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
    await call.publish({"reply": DIAL_GREETING})
    session.say(DIAL_GREETING)
    call.background(call.time_limit())


if __name__ == "__main__":
    cli.run_app(server)
