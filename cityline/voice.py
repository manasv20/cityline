"""Speech in and out. Each side is one small class, so the call flow never knows which engine runs."""

import io
import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from cityline.understand import UnderstandError, add_spend, check_spend

STT_MODEL = os.environ.get("CITYLINE_STT", "mlx-community/parakeet-tdt-0.6b-v3")
TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
AGENT_VOICE = os.environ.get("CITYLINE_VOICE", "af_heart")
ENV_FILE = Path(__file__).parent.parent / ".env"
# Deepgram pay-as-you-go list prices, rounded up. A guess until checked on deepgram.com/pricing.
STT_USD_PER_MINUTE = 0.0077
TTS_USD_PER_1K_CHARS = 0.030


class SpeechError(Exception):
    """A speech engine failed, or the spending limit was reached."""


def _guard():
    try:
        check_spend()
    except UnderstandError as error:
        raise SpeechError(str(error)) from error


# --- Local: runs on this Mac, free ---


class LocalListener:
    def __init__(self, repo=STT_MODEL):
        from mlx_audio.stt.utils import load_model

        self.model = load_model(repo)
        self.transcribe(np.zeros(16000, dtype="float32"), 16000)  # warm up

    def transcribe(self, audio, rate):
        with tempfile.NamedTemporaryFile(suffix=".wav") as file:
            sf.write(file.name, audio, rate)
            return self.model.generate(file.name).text.strip()


class LocalSpeaker:
    rate = 24000

    def __init__(self, voice=AGENT_VOICE, model=None):
        from mlx_audio.tts.utils import load_model

        self.model = model or load_model(TTS_MODEL)
        self.voice, self.lang = voice, ("b" if voice.startswith("b") else "a")
        if model is None:
            self.synthesize("Hello.")  # warm up

    def synthesize(self, text):
        parts = [np.array(r.audio) for r in self.model.generate(text=text, voice=self.voice, speed=1.0, lang_code=self.lang)]
        return np.concatenate(parts).astype("float32"), self.rate


# --- Cloud: Deepgram, paid ---


def _key():
    key = os.environ.get("DEEPGRAM_API_KEY", "")
    if not key and ENV_FILE.exists():
        pairs = (line.split("=", 1) for line in ENV_FILE.read_text().splitlines() if "=" in line)
        key = dict(pairs).get("DEEPGRAM_API_KEY", "")
    key = key.strip().strip("'\"")
    if not key:
        raise SpeechError("DEEPGRAM_API_KEY is not set in .env")
    return key


def _deepgram(path, data, content_type):
    request = urllib.request.Request(
        "https://api.deepgram.com" + path, data, {"Authorization": f"Token {_key()}", "Content-Type": content_type}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.read()
    except urllib.error.URLError as error:
        raise SpeechError(f"Deepgram request failed: {error}") from None


class DeepgramListener:
    def transcribe(self, audio, rate):
        _guard()
        buffer = io.BytesIO()
        sf.write(buffer, audio, rate, format="WAV")
        reply = json.loads(_deepgram("/v1/listen?model=nova-3&punctuate=true&numerals=true", buffer.getvalue(), "audio/wav"))
        add_spend(len(audio) / rate / 60 * STT_USD_PER_MINUTE)
        return reply["results"]["channels"][0]["alternatives"][0]["transcript"].strip()


class DeepgramSpeaker:
    rate = 24000

    def synthesize(self, text):
        _guard()
        path = "/v1/speak?model=aura-2-thalia-en&encoding=linear16&sample_rate=24000&container=wav"
        data = _deepgram(path, json.dumps({"text": text}).encode(), "application/json")
        add_spend(len(text) / 1000 * TTS_USD_PER_1K_CHARS)
        audio, rate = sf.read(io.BytesIO(data), dtype="float32")
        return audio, rate


# --- Both together ---


class Voice:
    """The agent's ears and mouth, plus a Kokoro 'caller' so scripted calls can be spoken out loud."""

    def __init__(self, mode="local", caller_voice="am_adam"):
        if mode == "cloud":
            self.listener, self.speaker = DeepgramListener(), DeepgramSpeaker()
            self.caller = LocalSpeaker(caller_voice)
            self.stt_model, self.tts_model = "deepgram/nova-3", "deepgram/aura-2-thalia-en"
        else:
            self.listener, self.speaker = LocalListener(), LocalSpeaker()
            self.caller = LocalSpeaker(caller_voice, model=self.speaker.model)
            self.stt_model, self.tts_model = STT_MODEL, TTS_MODEL

    def hear(self, text):
        """The caller says `text` out loud. Returns (what the agent heard, seconds spent hearing it)."""
        audio, rate = self.caller.synthesize(text) if text else (np.zeros(24000, dtype="float32"), 24000)
        started = time.perf_counter()
        return self.listener.transcribe(audio, rate), time.perf_counter() - started

    def hear_audio(self, audio, rate):
        """Transcribe real audio, such as from a microphone. Returns (text, seconds spent hearing it)."""
        started = time.perf_counter()
        return self.listener.transcribe(audio, rate), time.perf_counter() - started

    def speak(self, text):
        """Make the agent's audio. Returns (audio, rate, seconds spent making it)."""
        started = time.perf_counter()
        audio, rate = self.speaker.synthesize(text)
        return audio, rate, time.perf_counter() - started
