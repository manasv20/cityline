from cityline import graph, guardrails, records, review
from cityline.understand import ANSWERS, KNOWLEDGE, Turn


def test_every_knowledge_entry_has_an_answer_and_a_source():
    assert all(entry["answer"].strip() and entry["source"].strip() for entry in KNOWLEDGE.values())


def test_input_is_cleaned():
    assert guardrails.clean("loud\x00  music\n now") == "loud music now"


def test_description_never_keeps_a_phone_number():
    assert records.redact("call me on 555-123-4567") == "call me on [phone]"


def test_a_disputed_answer_is_not_given(tmp_path):
    asked = Turn(intent="question", kind=None, address=None, phone=None, topic="fireworks_legal", danger=False)
    for second, said in [("fireworks_legal", ANSWERS["fireworks_legal"]), ("alarm", graph.NO_ANSWER)]:
        agent = graph.Agent(tmp_path / f"{second}.db", understand=lambda text, said: asked, check=lambda text, said: second)
        assert agent.take_turn("c", "are they legal?")["reply"].startswith(said)
        agent.close()


def test_review_counts_what_could_not_be_answered():
    records = [{"unanswered": ["Is it snowing?"], "handoff_reason": "system error: down"}, {"unanswered": ["is it snowing"]}]
    assert review.summarize(records) == ([("is it snowing", 2)], [("system error", 1)])
