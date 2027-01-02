"""How the voice worker handles a turn and listens, with the call flow and LiveKit stood in for."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from cityline import agent


def speak_one_turn(monkeypatch, think_seconds):
    said = []

    async def publish_data(*_, **__):
        pass

    def take_turn(*_, **__):
        time.sleep(think_seconds)
        return {"reply": "What's the address?", "outcome": None}

    monkeypatch.setattr(agent, "FILLER_AFTER", 0.1)
    ctx = SimpleNamespace(room=SimpleNamespace(name="call-en-1", local_participant=SimpleNamespace(publish_data=publish_data)))
    session = SimpleNamespace(say=lambda text, **_: said.append(text))

    async def run():
        await agent.Call(ctx, session, SimpleNamespace(take_turn=take_turn), "en").turn("fireworks on my street")

    asyncio.run(run())
    return said


def test_a_slow_answer_gets_a_short_filler_first(monkeypatch):
    assert speak_one_turn(monkeypatch, 0.3) == ["Got it.", "What's the address?"]


def test_a_quick_answer_gets_no_filler(monkeypatch):
    assert speak_one_turn(monkeypatch, 0) == ["What's the address?"]


@pytest.mark.parametrize("lang", ["en", "es", "zh", "hi"])
def test_the_end_of_turn_model_decides_when_the_caller_has_finished(lang):
    handling = agent.turn_handling(lang)
    assert handling["turn_detection"] != "vad" and handling["endpointing"] == {"min_delay": 0.5, "max_delay": 1.5}


def test_russian_keeps_waiting_for_silence_because_the_model_lacks_it():
    handling = agent.turn_handling("ru")
    assert handling["turn_detection"] == "vad" and handling["endpointing"] == {"min_delay": 1.0}


def test_noise_suppression_only_on_livekit_cloud(monkeypatch):
    monkeypatch.setenv("LIVEKIT_URL", "ws://localhost:7880")
    assert agent.noise_filter() is None
    monkeypatch.setenv("LIVEKIT_URL", "wss://demo.livekit.cloud")
    assert agent.noise_filter() is not None


GREETING = "Hello, this call is being recorded. Do you consent to talking to an AI agent? Please say yes or no."


@pytest.mark.parametrize("heard, echo", [("Hello.", True), ("this call is being", True), ("Please say yes or no.", True), ("Yes.", False),
                                         ("No.", False), ("I consent", False), ("fireworks on my street", False), ("", False)])  # fmt: skip
def test_the_agents_own_words_coming_back_are_not_the_caller(heard, echo):
    assert agent.is_echo(heard, GREETING) is echo


def test_an_address_the_agent_just_read_out_can_be_repeated_back():
    assert not agent.is_echo("200 5th Avenue", "Did you mean 200 5th Avenue, Manhattan?")


@pytest.mark.parametrize("heard", ["The demo, not the", "Got it. I just need-"])
def test_a_slightly_misheard_echo_is_still_caught(heard):
    said = "Got it. I just need a yes or a no. Hello, this is an unofficial New York City demo, not the city or 311."
    assert agent.is_echo(heard, said)


@pytest.mark.parametrize("heard", ["हाँ, मैं सहमत हूँ", "हाँ", "नहीं"])
def test_a_hindi_answer_is_not_taken_for_echo(heard):
    from cityline.graph import CONSENT_GREETING
    from cityline.i18n import tr

    assert not agent.is_echo(heard, tr("hi", CONSENT_GREETING))


@pytest.mark.parametrize("caller, prompts", [("away", [""]), ("speaking", [])])
def test_silence_is_counted_only_after_the_agent_has_finished(monkeypatch, caller, prompts):
    monkeypatch.setattr(agent, "SILENCE_AFTER", 0.05)
    asked = []

    async def run():
        playing = asyncio.get_running_loop().create_future()
        ctx = SimpleNamespace(room=SimpleNamespace(name="call-en-1"))
        call = agent.Call(ctx, SimpleNamespace(user_state=caller), None, "en")
        call.said = [("a long answer", playing)]

        async def turn(text):
            asked.append(text)

        call.turn = turn
        waiting = asyncio.create_task(call.after_silence())
        await asyncio.sleep(0.1)
        assert not asked  # still talking
        playing.set_result(None)
        await waiting

    asyncio.run(run())
    assert asked == prompts


@pytest.mark.parametrize("digit, lang, notices", [("1", "en", 1), ("2", "hi", 1), ("7", "en", 0)])
def test_the_phone_menu_chooses_the_language(digit, lang, notices):
    said, chosen = [], []

    async def publish_data(*_, **__):
        pass

    ctx = SimpleNamespace(room=SimpleNamespace(name="call-_x", local_participant=SimpleNamespace(publish_data=publish_data)))
    session = SimpleNamespace(say=lambda text, **_: said.append(text), interrupt=lambda **_: None)
    call = agent.Call(ctx, session, SimpleNamespace(choose_language=lambda call_id, lang: chosen.append(lang)), "en")
    call.by_phone = False  # don't write a transcript from a test

    asyncio.run(call.press(digit))
    assert call.lang == lang and len(said) == notices and call.chose == (digit in "12")


@pytest.mark.parametrize("answer", ["English.", "Hindi.", "हिन्दी।"])
def test_a_language_named_in_answer_to_the_question_is_not_taken_for_echo(answer):
    assert not agent.is_echo(answer, " ".join(agent.MENU_LINES))
