"""Call flow tests with a scripted stand-in for the model, so they're free and exact."""

import subprocess

import pytest

from cityline import graph, understand
from cityline.understand import Turn, UnderstandError


def turn(intent="report", **details):
    return Turn(**({"kind": None, "address": None, "phone": None, "topic": None, "danger": False} | details), intent=intent)


FIREWORKS = turn(kind="fireworks", address="14 Alder Street")


@pytest.fixture
def call(tmp_path):
    """call(turn, turn, ...) plays one call and returns the state after each turn."""
    agents = []

    def play(*turns, call_id="call-1", texts=None):
        script = iter(turns)

        def fake(text, agent_said):
            step = next(script)
            if isinstance(step, Exception):
                raise step
            return step

        agent = graph.Agent(tmp_path / "test.db", understand=fake)
        agents.append(agent)
        return [agent.take_turn(call_id, text) for text in texts or ["words"] * len(turns)]

    play.count = lambda table: agents[-1].conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    yield play
    for agent in agents:
        agent.close()


def test_nothing_is_saved_until_the_caller_confirms(call):
    asked, = call(FIREWORKS)
    assert asked["reply"] == "I have fireworks at 14 Alder Street. Is that right?"
    assert call.count("reports") == 0


def test_call_survives_a_restart(call):
    call(FIREWORKS)
    done, = call(turn("yes"))  # a new Agent on the same database
    assert done["outcome"] == "filed"
    assert call.count("reports") == 1


def test_callback_number_is_read_back(call):
    asked, = call(turn(kind="noise", address="14 Alder Street", phone="555-0142"))
    assert asked["reply"] == "I have noise at 14 Alder Street and a callback number of 5 5 5 0 1 4 2. Is that right?"


def test_incomplete_callback_number_is_not_saved(call):
    asked, done = call(turn(kind="noise", address="14 Alder Street", phone="555 142"), turn("yes"))
    assert asked["reply"].startswith("I didn't catch a full callback number")
    assert not done.get("phone")


def test_second_caller_joins_the_incident(call):
    call(FIREWORKS, turn("yes"))
    *_, done = call(FIREWORKS, turn("yes"), call_id="call-2")
    assert "already on our list" in done["reply"]
    assert (call.count("incidents"), call.count("reports")) == (1, 2)


def test_yes_with_a_correction_asks_again(call):
    _, asked = call(FIREWORKS, turn("yes", address="40 Alder Street"))
    assert asked["reply"] == "I have fireworks at 40 Alder Street. Is that right?"
    assert call.count("reports") == 0


def test_question_does_not_start_a_report(call):
    answered, done = call(turn("question", topic="none", kind="fireworks"), turn("no"))
    assert answered["reply"].endswith("What's going on?")
    assert done["outcome"] == "ended"


def test_side_question_returns_to_the_report(call):
    *_, answered, done = call(FIREWORKS, turn("question", topic="fireworks_rules"), turn("yes"))
    assert answered["reply"].startswith("Personal fireworks aren't allowed")
    assert answered["reply"].endswith("I have fireworks at 14 Alder Street. Is that right?")
    assert done["outcome"] == "filed"


@pytest.mark.parametrize("topic", ["none", None, "made_up_topic"])
def test_unapproved_question_gets_no_invented_answer(call, topic):
    answered, = call(turn("question", topic=topic))
    assert answered["reply"].startswith(graph.NO_ANSWER)


def test_model_danger_flag_stops_the_call(call):
    _, stopped = call(FIREWORKS, turn("yes", danger=True))
    assert (stopped["reply"], stopped["outcome"]) == (graph.EMERGENCY, "emergency")
    assert call.count("reports") == 0


@pytest.mark.parametrize(
    "text",
    ["fireworks, might be shots", "he has a KNIFE", "the deck is on fire", "it's not gunshots, just fireworks"],
)
def test_danger_words_stop_the_call_without_the_model(call, text):
    # The last one is a deliberate false alarm: the word list doesn't try to understand "not".
    stopped, = call(texts=[text])
    assert stopped["outcome"] == "emergency"


@pytest.mark.parametrize("text", ["fireworks at 14 Alder Street", "the fire pit crowd is loud", "a gunmetal grey car"])
def test_ordinary_words_are_not_danger(text):
    assert not graph.DANGER_WORDS.search(text)


def test_broken_model_hands_off_and_mentions_911(call):
    failed, = call(UnderstandError("down"))
    assert failed["outcome"] == "handoff"
    assert "call 911" in failed["reply"]


def test_two_turns_not_understood_hand_off(call):
    first, second = call(turn("unclear"), turn("unclear"))
    assert first.get("outcome") is None
    assert second["outcome"] == "handoff"


def test_silence_does_not_reach_the_model(call):
    first, second = call(texts=["", "  "])
    assert first["reply"].startswith("Sorry, I didn't catch that.")
    assert second["outcome"] == "handoff"


def test_finished_call_stays_finished(call):
    *_, after = call(FIREWORKS, turn("yes"), turn("yes"))
    assert after["reply"] == graph.CALL_OVER
    assert call.count("reports") == 1


def test_outbound_call_tells_the_model_what_the_agent_said(tmp_path):
    seen = []
    agent = graph.Agent(tmp_path / "t.db", understand=lambda text, said: seen.append(said) or turn("unclear"))
    agent.take_turn("c", "hi", greeting=graph.DIAL_GREETING)
    agent.take_turn("c", "hi")
    assert seen[0] == graph.DIAL_GREETING and seen[1].startswith("Sorry, I didn't catch that")
    agent.close()


# --- The model wrapper ---


def test_spend_limit_blocks_claude(tmp_path, monkeypatch):
    monkeypatch.setattr(understand, "SPEND_FILE", tmp_path / "spend.json")
    understand.SPEND_FILE.write_text('{"usd": 10.0}')
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Claude was called"))
    with pytest.raises(UnderstandError, match="Spending limit"):
        understand.understand("hi", "hello", model="claude-haiku-5-5")


def test_bad_model_output_is_retried_once(monkeypatch):
    replies = [{"intent": "nonsense"}, FIREWORKS.model_dump()]
    monkeypatch.setattr(understand, "_ask_ollama", lambda *a: replies.pop(0))
    assert understand.understand("hi", "hello", model="local") == FIREWORKS

    monkeypatch.setattr(understand, "_ask_ollama", lambda *a: {"intent": "nonsense"})
    with pytest.raises(UnderstandError, match="failed twice"):
        understand.understand("hi", "hello", model="local")


@pytest.mark.parametrize("said, kind", [("14 Alder Street", "fireworks"), ("no, it's loud music", "noise")])
def test_a_recorded_type_changes_only_if_the_caller_says_so(call, said, kind):
    states = call(turn(kind="fireworks"), turn(kind="noise", address="14 Alder Street"), texts=["fireworks", said])
    assert states[-1]["kind"] == kind


def test_finished_call_gives_a_structured_record(call):
    states = call(FIREWORKS, turn("yes"), texts=["fireworks, call 555-123-4567", "yes"])
    record = states[-1]["record"]
    assert (record["outcome"], record["type"], record["address"]) == ("filed", "fireworks", "14 Alder Street")
    assert record["description"] == "fireworks, call [phone]"
    assert call.count("call_records") == 1


def test_a_very_long_call_goes_to_a_person(call):
    states = call(*[turn("question", topic="quiet_hours")] * graph.MAX_TURNS, FIREWORKS)
    assert states[-1]["outcome"] == "handoff"
