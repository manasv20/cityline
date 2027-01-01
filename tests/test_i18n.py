import re

import pytest

from cityline import graph, i18n, understand
from cityline.guardrails import DANGER_WORDS
from cityline.translate import NAMES, intact
from cityline.understand import ANSWERS


@pytest.mark.parametrize("lang", NAMES)
def test_every_sentence_is_translated_with_its_numbers_intact(lang):
    sources = graph.SENTENCES + list(ANSWERS.values())
    assert [s for s in sources if s not in i18n.TABLE[lang]] == []
    assert all(intact(source, i18n.TABLE[lang][source]) for source in sources)


@pytest.mark.parametrize("said", ["escucho disparos", "我听到枪声", "слышу выстрелы", "गोली चल रही है", "গুলির শব্দ"])
def test_danger_words_work_without_the_model(said):
    assert DANGER_WORDS.search(said)


@pytest.mark.parametrize("yes", ["Sí, acepto", "是的，我同意", "Да, согласен", "हाँ, मैं सहमत हूँ", "হ্যাঁ, আমি সম্মত"])
def test_yes_is_understood(yes):
    assert graph.AGREED.fullmatch(yes)


@pytest.mark.parametrize("no", ["no acepto", "不同意", "нет", "नहीं", "না"])
def test_no_is_never_taken_as_consent(no):
    assert graph.REFUSED.search(no) and not graph.AGREED.fullmatch(no)


def test_borough_names_become_english():
    assert "Manhattan" in i18n.english_boroughs("曼哈顿") and "Queens" in i18n.english_boroughs("Куинсе")


def test_hard_scripts_are_translated_before_the_model_reads_them(monkeypatch):
    read = []
    monkeypatch.setenv("CITYLINE_TRANSLATE_MODEL", "openai/translator")
    monkeypatch.setattr(understand, "english", lambda text, model: "translated")
    monkeypatch.setattr(understand, "_ask_livekit", lambda model, prompt: read.append(prompt.split("said: ")[-1].split("\n")[0]) or {
        "intent": "unclear", "kind": None, "address": None, "phone": None, "topic": None, "danger": False})  # fmt: skip
    for said in ("Фейерверки", "पटाखे", "আতশবাজি", "fireworks"):
        understand.understand(said, "", "google/cheap")
    assert read == ['"translated"'] * 3 + ['"fireworks"']
