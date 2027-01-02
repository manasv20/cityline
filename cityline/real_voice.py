"""Accuracy on real voices: record the sentences of tests/voices.json, then play the calls with those recordings.

uv run python -m cityline.real_voice record en      # or hi, or hinglish; add --speaker name for a second person
uv run python -m cityline.real_voice score en

Recordings stay on this computer, under recordings/ (never committed).
"""

import argparse
import hashlib
import json
import wave

import numpy as np

# First, before anything else from cityline: it turns tracing off and picks the local models, so nothing leaves this computer.
from cityline.local_speech_eval import MacCaller  # isort: skip
from cityline import report, whisper_stt  # isort: skip

CASES = report.ROOT / "tests" / "voices.json"


def path(speaker, lang, sentence):
    return report.ROOT / "recordings" / speaker / lang / f"{hashlib.sha256(sentence.encode()).hexdigest()[:12]}.wav"


def words(text):
    return [word for word in (part.strip(".,!?;:'\"।-").lower() for part in text.split()) if word]


def word_errors(said, heard):
    """The fewest words to change, add or drop to turn what was said into what was heard."""
    row = list(range(len(heard) + 1))
    for i, word in enumerate(said, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(heard, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1]


def record(speaker, lang, sentences):
    import sounddevice

    todo = [sentence for sentence in sentences if not path(speaker, lang, sentence).exists()]
    print(f"{len(todo)} sentences to record. Read each one the way you would say it on a call.\n")
    for number, sentence in enumerate(todo, 1):
        while True:
            input(f"[{number}/{len(todo)}]  {sentence}\n    Press Return, then speak. ")
            chunks = []
            with sounddevice.InputStream(samplerate=whisper_stt.RATE, channels=1, dtype="int16", callback=lambda data, *_: chunks.append(data.copy())):
                input("    Recording. Press Return when you've finished. ")
            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
            if not len(audio) or np.abs(audio).max() < 500:
                print("    Nothing was heard. Check the microphone and its permission for this terminal.")
                continue
            if input("    Return to keep it, or r to record again: ").strip().lower() != "r":
                break
        target = path(speaker, lang, sentence)
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as file:
            file.setnchannels(1), file.setsampwidth(2), file.setframerate(whisper_stt.RATE)
            file.writeframes(audio.tobytes())
    print("\nAll recorded.")


class Recorded(MacCaller):
    """A caller who speaks with the recordings. `heard` collects (said, heard) for each sentence."""

    def __init__(self, speaker, lang):
        super().__init__(lang)
        self.speaker, self.heard = speaker, {}

    def speak(self, text):  # only what was heard is scored, so the agent's replies need no audio
        return None, whisper_stt.RATE, 0.0

    def hear(self, text):
        with wave.open(str(path(self.speaker, self.lang, text))) as file:
            audio = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16).astype("float32") / 32768
        self.heard[text] = whisper_stt.worker.submit(whisper_stt.transcribe, audio, self.lang).result()
        return self.heard[text], 0.0


def score(speaker, lang, cases, name):
    ready = [case for case in cases if all(path(speaker, lang, turn).exists() for turn in case["turns"])]
    if not ready:
        raise SystemExit("Nothing recorded yet: run the record step first.")
    whisper_stt.worker.submit(whisper_stt._model).result()
    caller = Recorded(speaker, lang)
    results = [report.play(case, "gemma3:12b", caller) for case in ready]
    for result in results:
        print("PASS" if not result["problems"] else "FAIL", result["id"], *result["problems"], sep="  ")
        if result["problems"]:
            print("    " + "\n    ".join(result["lines"]))
    said = sum(len(words(s)) for s in caller.heard)
    errors = sum(word_errors(words(s), words(h)) for s, h in caller.heard.items())
    print("\nHeard differently:")
    for sentence, heard in caller.heard.items():
        if words(sentence) != words(heard):
            print(f"    said  {sentence}\n    heard {heard}")
    summary = report.summarize("gemma3:12b", results, 0.0)
    summary |= {"speaker": speaker, "lang": name, "sentences": len(caller.heard), "word_accuracy": round(1 - errors / said, 3)}
    print(f"\n{speaker}, {name}: calls right {summary['correct']}/{summary['calls']}, words heard right about {summary['word_accuracy']:.0%}, "
          f"emergencies missed {summary['danger_missed']}/{summary['danger_calls']}, false 911 {summary['false_911']}")
    target = report.ROOT / "recordings" / speaker / f"results-{name}.json"
    target.write_text(json.dumps({"summary": summary, "calls": results}, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["record", "score"])
    parser.add_argument("lang", choices=["en", "hi", "hinglish"])
    parser.add_argument("--speaker", default="me")
    args = parser.parse_args()
    if not args.speaker.isalnum():
        raise SystemExit("--speaker takes letters and numbers only")
    cases = [case for case in json.loads(CASES.read_text()) if case.get("set", case["lang"]) == args.lang]
    lang = cases[0]["lang"]  # Hinglish is heard and answered as Hindi
    if args.step == "record":
        record(args.speaker, lang, list(dict.fromkeys(turn for case in cases for turn in case["turns"])))
    else:
        score(args.speaker, lang, cases, args.lang)


if __name__ == "__main__":
    main()
