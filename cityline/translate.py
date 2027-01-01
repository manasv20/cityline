"""Write translations.json from every sentence the agent can say. Run after changing a sentence or an answer.

LIVEKIT_INFERENCE_TOKEN="$(lk token create --inference --token-only | tail -1)" uv run python -m cityline.translate
"""

import collections
import json
import os
import re
import time
import urllib.request

from cityline import graph, i18n
from cityline.understand import ANSWERS

NAMES = {"es": "Spanish", "zh": "Simplified Chinese", "ru": "Russian", "hi": "Hindi", "bn": "Bengali"}
MODEL = os.environ.get("CITYLINE_TRANSLATE_MODEL", "openai/gpt-4.1-mini")


MONTHS = "january february march april may june july august september october november december".split()


def western(text):
    """Bengali and Hindi digits as 0-9, so numbers can be compared (and are read the same way)."""
    return re.sub(r"\d", lambda match: str(int(match.group())), text) if isinstance(text, str) else text


def intact(source, translated):
    """Placeholders and numbers must survive: a changed phone number or fine would mislead a caller.

    The only numbers a translation may add are "00" minutes and the number of a month the source names.
    """
    if not isinstance(translated, str) or not translated.strip():
        return False
    blanks = lambda text: sorted(re.findall(r"\{\w+\}", text))
    numbers = lambda text: collections.Counter(re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3})", "", text)))
    allowed = {"00"} | {str(n) for n, month in enumerate(MONTHS, 1) if re.search(rf"\b{month}\b", source, re.IGNORECASE)}
    lost, added = numbers(source) - numbers(translated), numbers(translated) - numbers(source)
    return blanks(source) == blanks(translated) and not lost and set(added) <= allowed


def ask(language, strings):
    from livekit.agents.inference._utils import get_default_inference_url

    prompt = (
        f"Translate each value into {language} for a phone voice assistant on a New York City line. Use natural, polite, "
        "spoken wording. Keep {placeholders} exactly, write every number exactly as it appears, as Western digits (never 24-hour time, never spelled out), and keep street, place and agency "
        "names and '311' and '911' as they are. Return a JSON object with the same keys."
    )
    body = {"model": MODEL, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": json.dumps(strings, ensure_ascii=False)}]}  # fmt: skip
    request = urllib.request.Request(
        f"{get_default_inference_url()}/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['LIVEKIT_INFERENCE_TOKEN']}"},
    )  # fmt: skip
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.loads(json.load(response)["choices"][0]["message"]["content"])


def main():
    sources = list(dict.fromkeys(graph.SENTENCES + list(ANSWERS.values())))
    table = i18n.TABLE
    for lang, language in NAMES.items():
        done = {s: t for s, t in table.get(lang, {}).items() if s in sources and intact(s, t)}
        for attempt in range(3):
            missing = [source for source in sources if source not in done]
            for start in range(0, len(missing), 6):
                batch = {str(i): source for i, source in enumerate(missing[start : start + 6])}
                reply = ask(language, batch)
                done |= {source: western(reply[key]) for key, source in batch.items() if key in reply and intact(source, western(reply[key]))}
                time.sleep(1)
        # keep the spacing of sentences that are joined to the next one
        table[lang] = {s: t.strip() + (" " if s.endswith(" ") and lang != "zh" else "") for s, t in done.items()}
        print(f"{language}: {len(done)}/{len(sources)} sentences")
        i18n.TABLE_FILE.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
