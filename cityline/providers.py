"""Which speech services a call uses. Change them with settings, not code.

CITYLINE_STT and CITYLINE_TTS are comma-separated names, tried in order; the next one takes over if one fails.
To add a service, add one line to STT or TTS below.
"""

import logging
import os
from pathlib import Path

from livekit.agents import inference, stt, tts
from livekit.plugins import deepgram, elevenlabs, openai, silero

# name -> (the key it needs, how to build it)
STT = {
    "deepgram": ("DEEPGRAM_API_KEY", lambda: deepgram.STT(model="nova-3", numerals=True)),  # house numbers as digits
    "openai": ("OPENAI_API_KEY", lambda: openai.STT()),
}
# English place words that callers mix into other languages. Naming them stops "Manhattan" being heard as something else.
PLACES = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "Centre Street"]
TTS = {
    "elevenlabs": ("ELEVEN_API_KEY", lambda: elevenlabs.TTS()),
    "deepgram": ("DEEPGRAM_API_KEY", lambda: deepgram.TTS(model="aura-2-thalia-en")),
    # No OpenAI voice: its exact-reading models are being retired, and the realtime one may reword our replies.
}


def load_env(path=Path(__file__).parent.parent / ".env"):
    """Read .env without overriding settings already in the environment."""
    if path.exists():
        for line in path.read_text().splitlines():
            name, found, value = line.partition("=")
            if found and not name.strip().startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def chosen(table, setting):
    """The configured providers that have a key, in order. With no setting, every one that has a key."""
    names = [name.strip() for name in os.environ.get(setting, "").split(",") if name.strip()] or list(table)
    unknown = [name for name in names if name not in table]
    if unknown:
        raise ValueError(f"{setting}: unknown provider {unknown[0]!r}. Choose from {', '.join(table)}.")
    usable = [name for name in names if os.environ.get(table[name][0])]
    if not usable:
        raise ValueError(f"{setting}: add one of these keys to .env: {', '.join(table[name][0] for name in names)}")
    return usable


def build(table, setting):
    """Build each chosen provider. One that can't be set up is skipped, so a broken backup can't stop calls."""
    built = []
    for name in chosen(table, setting):
        try:
            built.append(table[name][1]())
        except Exception:
            logging.exception("could not set up %s for %s", name, setting)
    if not built:
        raise ValueError(f"{setting}: no provider could be set up")
    return built


def make_stt(vad, lang="en", ignore=None):
    if os.environ.get("CITYLINE_STT") == "whisper":  # on this Mac, for every language
        from cityline.whisper_stt import WhisperSTT

        return WhisperSTT(lang, ignore)  # AgentSession cuts the audio into utterances with the voice detector
    if lang != "en":  # one provider each for the other languages, both tested with them
        return deepgram.STT(model="nova-3", language=lang, numerals=True, keyterm=PLACES)
    built = build(STT, "CITYLINE_STT")
    return built[0] if len(built) == 1 else stt.FallbackAdapter(built, vad=vad, attempt_timeout=5.0)


def make_tts(lang="en"):
    if os.environ.get("CITYLINE_TTS") == "say":  # this Mac's voices, for every language
        from cityline.say_tts import SayTTS

        return SayTTS(lang)
    if lang != "en":
        return inference.TTS("cartesia/sonic-3", language=lang)  # billed to the LiveKit plan
    built = build(TTS, "CITYLINE_TTS")
    return built[0] if len(built) == 1 else tts.FallbackAdapter(built)


def make_vad():
    return silero.VAD.load()
