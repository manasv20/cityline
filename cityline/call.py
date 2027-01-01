"""Make a voice call to the agent, or have the agent call you.

uv run python -m cityline.call                              # you call the agent: it answers, you talk into the mic
uv run python -m cityline.call --dial                       # the agent calls you: it rings, then speaks first
uv run python -m cityline.call --mode cloud --approve-cost  # Deepgram instead of the local models
Say what you want, then stop talking: it replies when you pause. One person speaks at a time (no interrupting yet).
This plays through this computer's speakers. It does not place a real phone call.
"""

import argparse
import uuid

import numpy as np
import sounddevice as sd

from cityline import trace
from cityline.graph import DIAL_GREETING, GREETING, Agent
from cityline.understand import SPEND_LIMIT, spent, understand
from cityline.voice import SpeechError, Voice

RATE = 16000
BLOCK = RATE // 10  # 0.1 second


def record(max_seconds=12, wait_seconds=8):
    """Record until the caller stops talking. Returns None if nobody spoke."""
    frames, previous, started, quiet, waited = [], None, False, 0, 0.0
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=BLOCK) as stream:
        room = float(np.sqrt(np.mean(stream.read(BLOCK * 3)[0] ** 2)))  # 0.3 seconds of room noise
        threshold = max(0.01, room * 3)
        while len(frames) < max_seconds * 10 and (started or waited < wait_seconds):
            block = stream.read(BLOCK)[0]
            loud = float(np.sqrt(np.mean(block**2))) > threshold
            if loud and not started:
                started = True
                frames += [previous] if previous is not None else []
            if started:
                frames.append(block)
                quiet = 0 if loud else quiet + 1
                if quiet >= 9:  # 0.9 seconds of silence
                    break
            else:
                waited += 0.1
                previous = block
    return np.concatenate(frames)[:, 0] if frames else None


def play(audio, rate):
    sd.play(audio, rate)
    sd.wait()


def ring():
    t = np.linspace(0, 2, 2 * 24000, endpoint=False)
    tone = (0.15 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t))).astype("float32")
    for _ in range(2):
        play(np.concatenate([tone, np.zeros(24000, dtype="float32")]), 24000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "cloud"], default="local")
    parser.add_argument("--dial", action="store_true", help="the agent calls you")
    parser.add_argument("--approve-cost", action="store_true", help="needed for cloud mode")
    parser.add_argument("--db", default="cityline.db")
    args = parser.parse_args()
    if args.mode == "cloud" and not args.approve_cost:
        print(f"Cloud mode costs money: about $0.01 per call for speech plus the model. Spent so far: ${spent():.2f} of ${SPEND_LIMIT:.0f}.")
        print("Add --approve-cost to go ahead.")
        return

    print(f"Langfuse tracing: {'on' if trace.ON else 'off (no keys in .env)'}")
    print("Loading speech models...")
    voice = Voice(args.mode)
    agent = Agent(args.db, understand=understand)
    call_id, opener = str(uuid.uuid4()), (DIAL_GREETING if args.dial else GREETING)

    def say(text):
        with trace.span("synthesize-speech", as_type="generation", model=voice.tts_model, input=text) as step:
            audio, rate, seconds = voice.speak(text)
            step.update(metadata={"seconds": round(seconds, 2)})
        print(f"Agent:  {text}   [spoke after {seconds:.2f}s]")
        play(audio, rate)

    try:
        if args.dial:
            print("Calling you...")
            ring()
        with trace.turn(call_id, 0, "(agent opens)") as step:
            step.update(output=opener)
            say(opener)
        outcome, number = None, 0
        while not outcome:
            audio = record()
            number += 1
            with trace.turn(call_id, number) as step:
                with trace.span("transcribe-speech", as_type="generation", model=voice.stt_model) as listen:
                    heard, hear = ("", 0.0) if audio is None else voice.hear_audio(audio, RATE)
                    listen.update(output=heard, metadata={"seconds": round(hear, 2)})
                step.update(input=heard)
                print(f"Caller: {heard or '(silence)'}   [heard in {hear:.2f}s]")
                state = agent.take_turn(call_id, heard, greeting=opener)
                outcome = state.get("outcome")
                step.update(output=state["reply"], metadata={"route": state.get("route"), "outcome": outcome})
                say(state["reply"])
    except (KeyboardInterrupt, SpeechError) as error:
        print(f"\n(call ended: {error or 'hung up'})")
    finally:
        agent.close()
        trace.flush()


if __name__ == "__main__":
    main()
