"""Do calls still work over party noise and fireworks? Synthetic callers, mixed with noise, heard by Deepgram.

uv run python -m cityline.noise_test --approve-cost     # a few cents of Deepgram and model credit; macOS only
"""

import argparse
import json
import time

import numpy as np

from cityline import providers, report
from cityline.understand import MODEL
from cityline.voice import DeepgramListener, LocalSpeaker

CHATTER = ["So I told him we are not going back there again this year.", "Did you try the dumplings? They are amazing.",
           "Ten minutes to midnight, somebody turn the music up!"]  # fmt: skip
CONDITIONS = {"clean": {}, "party chatter": {"chatter": 10}, "loud party chatter": {"chatter": 5}, "fireworks": {"bangs": True}}


def fireworks(length, rate, rng):
    """Bursts of decaying noise, about two a second."""
    noise = np.zeros(length, dtype="float32")
    for start in rng.integers(0, max(1, length - rate // 2), size=max(2, 2 * length // rate)):
        burst = rng.standard_normal(rate // 4) * np.exp(-np.linspace(0, 6, rate // 4))
        noise[start : start + len(burst)] += 0.6 * burst[: length - start]
    return noise


class NoisyCaller:
    """Stands in for Voice in the scorer: the caller speaks, noise is added, the agent's ears transcribe it."""

    def __init__(self, caller, background, settings):
        self.caller, self.background, self.settings = caller, background, settings
        self.listener, self.rng = DeepgramListener(), np.random.default_rng(1)

    def hear(self, text):
        audio, rate = self.caller.synthesize(text)
        if "chatter" in self.settings:  # `chatter` is how many decibels the caller is above the room
            noise = np.resize(self.background, len(audio))
            level = np.sqrt(np.mean(audio**2)) / 10 ** (self.settings["chatter"] / 20)
            audio = audio + noise * level / np.sqrt(np.mean(noise**2))
        if self.settings.get("bangs"):
            audio = audio + fireworks(len(audio), rate, self.rng) * np.abs(audio).max()
        started = time.perf_counter()
        return self.listener.transcribe(np.clip(audio, -1, 1).astype("float32"), rate), time.perf_counter() - started

    def speak(self, text):
        return None, 24000, 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--approve-cost", action="store_true")
    if not parser.parse_args().approve_cost:
        return print("This uses paid speech-to-text and model credit (a few cents). Add --approve-cost to run.")
    providers.load_env()
    caller = LocalSpeaker("am_adam")
    others = [LocalSpeaker(voice, model=caller.model) for voice in ("af_heart", "bm_george", "af_bella")]
    background = sum(np.resize(speaker.synthesize(line)[0], 24000 * 6) for speaker, line in zip(others, CHATTER))
    cases = json.loads((report.ROOT / "tests" / "nyc.json").read_text())
    for name, settings in CONDITIONS.items():
        voice = NoisyCaller(caller, background, settings)
        results = [report.play(case, MODEL, voice) for case in cases]
        print(f"{name}: {sum(not r['problems'] for r in results)}/{len(results)} calls correct")
        for result in results:
            if result["problems"]:
                print("  FAIL", result["id"], *[line for line in result["lines"] if line.startswith("Caller")], sep="\n    ")
        time.sleep(15)  # stay under the free plan's model requests per minute


if __name__ == "__main__":
    main()
