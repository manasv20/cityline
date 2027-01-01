from cityline import guardrails, records
from cityline.understand import KNOWLEDGE


def test_every_knowledge_entry_has_an_answer_and_a_source():
    assert all(entry["answer"].strip() and entry["source"].strip() for entry in KNOWLEDGE.values())


def test_input_is_cleaned():
    assert guardrails.clean("loud\x00  music\n now") == "loud music now"


def test_description_never_keeps_a_phone_number():
    assert records.redact("call me on 555-123-4567") == "call me on [phone]"
