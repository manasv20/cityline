"""Call flow tests with a scripted stand-in for the model, so they're free and exact."""

import subprocess

import pytest

from cityline import db, graph, i18n, nyc, understand
from cityline.guardrails import safe_chat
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

        agent = graph.Agent(tmp_path / "test.db", understand=fake, find_address=lambda conn, spoken, said: db.match_address(conn, spoken))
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
    assert "already on the demo list" in done["reply"]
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
    *_, answered, done = call(FIREWORKS, turn("question", topic="fireworks_legal"), turn("yes"))
    assert answered["reply"].startswith(understand.ANSWERS["fireworks_legal"])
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


def test_caller_gets_three_retries_before_handoff(call):
    *asked, last = call(*[turn("unclear")] * 4)
    assert [state.get("outcome") for state in asked] == [None, None, None]
    assert last["outcome"] == "handoff"


def test_silence_does_not_reach_the_model(call):
    first, *_, last = call(texts=["", "  ", "", ""])
    assert first["reply"].startswith("Sorry, I didn't catch that.")
    assert last["outcome"] == "handoff"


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
    states = call(*[turn("question", topic="fireworks_legal")] * graph.MAX_TURNS, FIREWORKS)
    assert states[-1]["outcome"] == "handoff"


def test_asks_which_borough_before_confirming(tmp_path):
    def finder(conn, spoken, said):
        return db.match_address(conn, "14 Alder Street") if "queens" in said.lower() else (graph.nyc.NEED_BOROUGH, False)

    script = iter([FIREWORKS, turn("unclear")])
    agent = graph.Agent(tmp_path / "b.db", understand=lambda text, said: next(script), find_address=finder)
    assert agent.take_turn("c", "fireworks")["reply"] == "Which borough is that in?"
    assert agent.take_turn("c", "Queens")["reply"].endswith("Is that right?")
    agent.close()


def test_unknown_address_asks_for_a_landmark_and_still_records(tmp_path):
    script = iter([turn(kind="noise"), turn("unclear"), turn("unclear"), turn("yes")])
    agent = graph.Agent(tmp_path / "l.db", understand=lambda text, said: next(script))
    agent.take_turn("c", "loud party")
    assert "cross streets or a landmark" in agent.take_turn("c", "I don't know the address")["reply"]
    asked = agent.take_turn("c", "Fifth Avenue and 42nd Street in Manhattan")
    assert asked["reply"] == "I have noise at the spot you described in Manhattan. Is that right?"
    done = agent.take_turn("c", "yes")
    assert done["outcome"] == "filed" and "Fifth Avenue and 42nd" in done["record"]["address"]
    agent.close()


def test_not_knowing_the_address_still_gets_three_retries(tmp_path):
    script = iter([turn(kind="noise")] + [turn("unclear")] * 5)
    agent = graph.Agent(tmp_path / "r.db", understand=lambda text, said: next(script))
    agent.take_turn("c", "loud party")
    states = [agent.take_turn("c", "I don't know the address") for _ in range(5)]
    assert [state.get("outcome") for state in states] == [None, None, None, None, "handoff"]
    agent.close()


@pytest.mark.parametrize("line", ["Police are on the way.", "I sent it.", "Call 555.", "It's legal, enjoy.", "पुलिस आ रही है।", "x" * 300, "", None])
def test_small_talk_that_claims_anything_is_dropped(line):
    assert safe_chat(line, "hi" if line and "प" in line else "en") is None


def test_small_talk_must_be_in_the_callers_language():
    assert safe_chat("मज़े करो भाई!", "hi") and safe_chat("Enjoy your night!", "en")
    assert safe_chat("Enjoy your night!", "hi") is None


def test_small_talk_answers_and_returns_to_the_report(tmp_path):
    replies = iter(["Ha, enjoy your night!", "Police are coming."])
    agent = graph.Agent(tmp_path / "c.db", understand=lambda text, said: turn("chat", reply=next(replies)))
    assert agent.take_turn("a", "what's up buddy")["reply"] == f"Ha, enjoy your night! {graph.WHATS_WRONG}"
    assert agent.take_turn("a", "you there?")["reply"] == f"{graph.SMALL_TALK.strip()} {graph.WHATS_WRONG}"
    agent.close()


def test_with_staff_available_a_give_up_holds_the_caller_for_a_person(tmp_path):
    agent = graph.Agent(tmp_path / "c.db", understand=lambda text, said: turn("person"), transfer=True)
    state = agent.take_turn("a", "give me a human")
    assert (state["reply"], state["outcome"], state["reason"]) == (graph.HOLD, "handoff", "person")
    agent.close()


def test_refusing_the_ai_gets_a_person_when_staff_are_available(tmp_path):
    agent = graph.Agent(tmp_path / "c.db", ask_consent=True, transfer=True)
    state = agent.take_turn("a", "no")
    assert (state["reply"], state["outcome"]) == (graph.HOLD, "handoff")
    agent.close()


def test_a_bare_borough_answers_which_borough_without_the_model(tmp_path):
    def model(text, agent_said):
        assert text != "Manhattan.", "the model was asked about a bare borough"
        return turn(kind="fireworks", address="350 Fifth Avenue")

    def find(conn, spoken, said):
        return (db.match_address(conn, "14 Alder Street")[0], True) if "Manhattan" in said else (nyc.NEED_BOROUGH, False)

    agent = graph.Agent(tmp_path / "test.db", understand=model, find_address=find)
    assert agent.take_turn("call-1", "fireworks at 350 Fifth Avenue")["reply"] == graph.ASK_BOROUGH
    assert agent.take_turn("call-1", "Manhattan.")["confirming"]
    agent.close()


def test_spanish_small_talk_is_not_said_to_an_english_caller():
    assert safe_chat("¡Qué divertido!", "en") is None
    assert safe_chat("¡Qué divertido!", "es")


def test_a_house_number_said_as_a_word_is_looked_up_as_a_digit(tmp_path):
    asked = []

    def find(conn, spoken, said):
        asked.append(spoken)
        return None, False

    agent = graph.Agent(tmp_path / "test.db", understand=lambda text, said: turn(kind="noise", address="One Centre Street"), find_address=find)
    agent.take_turn("call-1", "noise at one Centre Street")
    assert asked == ["1 Centre Street"]
    agent.close()


def test_chinese_house_number_one_is_restored_without_touching_east():
    assert i18n.english_boroughs("曼哈頓E Center Street") == "Manhattan 1 Center Street"
    assert i18n.english_boroughs("曼哈頓一Broadway") == "Manhattan 1 Broadway"
    assert i18n.english_boroughs("曼哈頓East Broadway") == "Manhattan East Broadway"


def test_babble_the_model_calls_small_talk_counts_as_unclear(monkeypatch):
    monkeypatch.setattr(understand, "_ask_ollama", lambda model, prompt: turn("chat", reply="Ha!").model_dump())
    monkeypatch.setattr(understand, "_ask_plain", lambda instructions, text, model: "Noise" if "blorp" in text else "speech")
    monkeypatch.delenv("CITYLINE_TRANSLATE_MODEL", raising=False)
    assert understand.understand("zzz blorp", "", "local:1b").intent == "unclear"
    assert understand.understand("nice voice", "", "local:1b").intent == "chat"


def test_a_caller_ringing_back_is_read_without_the_preamble(monkeypatch):
    prompts = []
    monkeypatch.setattr(understand, "_ask_ollama", lambda model, prompt: prompts.append(prompt) or turn().model_dump())
    understand.understand("we got cut off, did my report go through? fireworks at 22 cedar lane", "", "local:1b")
    understand.understand("did my report go through?", "", "local:1b")
    assert '"fireworks at 22 cedar lane"' in prompts[0]
    assert "did my report go through" in prompts[1]  # nothing else was said, so it stays a question


@pytest.mark.parametrize("answer", ["The Bronx.", "in Brooklyn", "Queens, please", "It's in Manhattan", "En el Bronx"])
def test_a_borough_with_small_words_around_it_is_still_just_a_borough(answer):
    assert not graph.BOROUGH_FILLER.sub("", nyc.BOROUGHS.sub("", answer))


def test_only_a_leading_one_becomes_a_house_number():
    assert graph.FIRST_ONE.sub("1", "One Centre Street") == "1 Centre Street"
    assert graph.FIRST_ONE.sub("1", "Ten Eyck Street") == "Ten Eyck Street"
