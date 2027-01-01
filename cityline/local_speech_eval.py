"""Spoken calls with every AI step on this Mac: `say` callers, Whisper, Ollama. Free; macOS only.

uv run python -m cityline.local_speech_eval
"""

import json
import os
import time

# set before the imports below read them; empty keys keep cloud services and tracing off
os.environ.update(CITYLINE_MODEL="gemma3:12b", CITYLINE_TRANSLATE_MODEL="gemma3:12b", CITYLINE_CHECK_MODEL="", CITYLINE_FALLBACK_MODEL="",
                  OPENAI_API_KEY="", DEEPGRAM_API_KEY="", LANGFUSE_PUBLIC_KEY="", LANGFUSE_SECRET_KEY="", HF_HUB_OFFLINE="1")  # fmt: skip

import numpy as np

from cityline import report, say_tts, whisper_stt


class MacCaller:
    """Stands in for Voice in the scorer."""

    def __init__(self, lang):
        self.lang, self.voice = lang, say_tts.VOICES[lang]

    def hear(self, text):
        pcm = np.frombuffer(say_tts.speak(text, self.voice), dtype=np.int16).astype("float32") / 32768
        wanted = len(pcm) * whisper_stt.RATE // say_tts.RATE
        audio = np.interp(np.linspace(0, len(pcm), wanted, endpoint=False), np.arange(len(pcm)), pcm).astype("float32")
        started = time.perf_counter()
        heard = whisper_stt.worker.submit(whisper_stt.transcribe, audio, self.lang).result()
        return heard, time.perf_counter() - started

    def speak(self, text):
        started = time.perf_counter()
        say_tts.speak(text, self.voice)
        return None, say_tts.RATE, time.perf_counter() - started


def main():
    tests = report.ROOT / "tests"
    cases = json.loads((tests / "nyc.json").read_text())  # English
    cases += [case for case in json.loads((tests / "languages.json").read_text()) if case["lang"] != "bn"]  # bn is switched off
    whisper_stt.worker.submit(whisper_stt._model).result()  # loading is not part of a reply's time
    summaries, results = {}, []
    for lang in say_tts.VOICES:
        group = [report.play(case, "gemma3:12b", MacCaller(lang)) for case in cases if case.get("lang", "en") == lang]
        summaries[lang] = report.summarize("gemma3:12b", group, 0.0)
        results += group
        for result in group:
            print("PASS" if not result["problems"] else "FAIL", result["id"], *result["problems"], sep="  ", flush=True)
            if result["problems"]:
                print("   ", "\n    ".join(result["lines"]), flush=True)
    summaries["all"] = report.summarize("gemma3:12b", results, 0.0)
    print(json.dumps(summaries, indent=1))
    (report.ROOT / "results" / "local-speech-gemma3-12b.json").write_text(json.dumps({"summary": summaries, "calls": results}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
