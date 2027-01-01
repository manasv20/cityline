"""The Mac's own voices (the `say` command), so speech is made on this computer. Set CITYLINE_TTS=say. macOS only."""

import asyncio
import subprocess
import tempfile
import uuid
import wave
from pathlib import Path

from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, tts

RATE = 24000
VOICES = {"en": "Samantha", "es": "Paulina", "zh": "Tingting", "ru": "Milena", "hi": "Lekha"}


def speak(text, voice):
    """16-bit mono audio of `text`. The text goes in on stdin, so it can never be read as an option."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "say.wav"
        subprocess.run(["say", "-v", voice, "-o", str(path), f"--data-format=LEI16@{RATE}", "-f", "-"],
                       input=text.encode(), check=True, timeout=60)  # fmt: skip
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
