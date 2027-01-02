"""Speech-to-text on this computer (Whisper on Apple silicon). Set CITYLINE_STT=whisper. macOS only."""

import asyncio
import functools
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from livekit import rtc
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, stt

MODEL = "mlx-community/whisper-large-v3-turbo"
RATE = 16000
QUIET = 0.005  # Whisper makes up words from silence, so audio this faint is not transcribed
HINT = "Manhattan, Brooklyn, Queens, Bronx, Staten Island."  # no street or number, so it can't invent an address
HINTS = {"hi": "मैनहट्टन, ब्रुकलिन, क्वीन्स, ब्रॉन्क्स, स्टेटन आइलैंड।"}  # Hindi garbles borough names given in English
# Whisper also writes this for line noise. On its own it tells the call nothing, so it is never worth answering.
ONLY_THANKS = re.compile(r"(\W*thank(s| you))+\W*", re.IGNORECASE)
worker = ThreadPoolExecutor(max_workers=1)  # the model must be loaded and used on one thread


@functools.cache
def _model():
    from mlx_audio.stt.utils import load_model

    return load_model(MODEL)


def transcribe(audio, lang):
    """Words in `audio` (16 kHz mono floats), or "" for silence."""
    if not len(audio) or float(np.sqrt(np.mean(audio**2))) < QUIET:
        return ""
    def run(language):  # no hint while the language is open: an English one would pull it towards English
        hint = {} if language is None else {"initial_prompt": HINTS.get(language, HINT)}
        return _model().generate(audio, language=language, condition_on_previous_text=False, temperature=0.0, **hint)

    result = run(lang)
    if lang is None and result.language not in ("en", "hi"):  # only these two are offered on the phone
        result = run("en")
    text = result.text.strip()
    return "" if ONLY_THANKS.fullmatch(text) else text


class WhisperSTT(stt.STT):
    def __init__(self, lang="en", ignore=None):
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self.lang, self.ignore = lang, ignore
        self.detect = lambda: False  # a phone call sets this until the caller's language is known
        worker.submit(_model)  # load before the caller first speaks

    async def _recognize_impl(self, buffer, *, language=None, conn_options=DEFAULT_API_CONNECT_OPTIONS):
        frame = rtc.combine_audio_frames(buffer)
        samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels).mean(axis=1) / 32768.0
        if frame.sample_rate != RATE:
            wanted = int(len(samples) * RATE / frame.sample_rate)
            samples = np.interp(np.linspace(0, len(samples), wanted, endpoint=False), np.arange(len(samples)), samples)
        listening_for = None if self.detect() else self.lang
        text = await asyncio.get_running_loop().run_in_executor(worker, transcribe, samples.astype(np.float32), listening_for)
        if self.ignore and self.ignore(text):
            text = ""
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[stt.SpeechData(language=self.lang, text=text)])
