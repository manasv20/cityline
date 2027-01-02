"""The Mac's own voices (the `say` command), so speech is made on this computer. Set CITYLINE_TTS=say. macOS only."""

import asyncio
import re
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, tts

RATE = 24000
# The downloaded voices sound far more natural, but not every Mac has them (System Settings, Accessibility, Spoken Content).
BETTER = {"en": "Ava (Premium)", "hi": "Kiyara (Premium)"}


def _voices():
    try:
        installed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):  # not a Mac
        installed = ""
    basic = {"en": "Samantha", "es": "Paulina", "zh": "Tingting", "ru": "Milena", "hi": "Lekha"}
    return basic | {lang: voice for lang, voice in BETTER.items() if voice in installed}


VOICES = _voices()


def voice_for(text, voice):
    """An English voice can't read Hindi, so the words choose."""
    return VOICES["hi"] if re.search(r"[\u0900-\u097f]", text) else voice


def spoken(text, voice="Samantha"):
    """311 and 911 as digits, the way New Yorkers say them, not "three hundred eleven"."""
    as_words = voice in ("Samantha", BETTER["en"])  # "3 1 1" sounded like a machine; the other voices read digits in their own language
    return re.sub(r"\b[39]11\b", lambda n: ("three" if n[0][0] == "3" else "nine") + " one one" if as_words else " ".join(n[0]), text)


def speak(text, voice):
    """16-bit mono audio of `text`. The text goes in on stdin, so it can never be read as an option."""
    voice = voice_for(text, voice)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "say.wav"
        command = ["say", "-v", voice, "-o", str(path), f"--data-format=LEI16@{RATE}", "-f", "-"]
        words = spoken(text, voice).encode()
        try:
            subprocess.run(command, input=words, check=True, timeout=10)
        except subprocess.TimeoutExpired:  # `say` has hung for a minute before; a caller won't wait that long
            subprocess.run(command, input=words, check=True, timeout=10)
        with wave.open(str(path)) as audio:
            return audio.readframes(audio.getnframes())


class SayTTS(tts.TTS):
    def __init__(self, lang="en"):
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False), sample_rate=RATE, num_channels=1)
        self.voice = VOICES.get(lang, VOICES["en"])

    def synthesize(self, text, *, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        return _Speech(tts=self, input_text=text, conn_options=conn_options)


class _Speech(tts.ChunkedStream):
    async def _run(self, output_emitter):
        output_emitter.initialize(request_id=uuid.uuid4().hex, sample_rate=RATE, num_channels=1, mime_type="audio/pcm")
        output_emitter.push(await asyncio.to_thread(speak, self.input_text, self._tts.voice))
