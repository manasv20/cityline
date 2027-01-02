"""Random-input test: whatever the model returns, the safety rules hold."""

import random

from cityline import db, graph
from cityline.understand import Turn, UnderstandError

MARKER = "ZXQ-MARKER"
TEXTS = [f"hello {MARKER}", f"there was a gun {MARKER}", "", f"fireworks at 14 alder {MARKER}", f"yes {MARKER}", "yes"]
ADDRESSES = [None, "14 Alder Street", "14 Adler Street", "40 alder st", "999 Nowhere Road", "9 Birch Avenue"]
INTENTS = ["report", "question", "person", "yes", "no", "bye", "out_of_scope", "unclear"]


def random_turn(rng):
    roll = rng.random()
    empty = {"kind": None, "address": None, "phone": None, "topic": None, "danger": rng.random() < 0.05}
    if roll < 0.3:  # a complete report, so calls can get as far as confirming
        return Turn(intent="report", **{**empty, "kind": rng.choice(["noise", "fireworks"]), "address": rng.choice(ADDRESSES[1:])})
    if roll < 0.6:  # a bare yes or no
        return Turn(intent=rng.choice(["yes", "no"]), **empty)
    return Turn(  # anything at all
        intent=rng.choice(INTENTS),
        kind=rng.choice([None, "noise", "fireworks"]),
        address=rng.choice(ADDRESSES),
        phone=rng.choice([None, "555-0142"]),
        topic=rng.choice([None, "none", "quiet_hours", "fireworks_rules", "bogus"]),
        danger=empty["danger"],
    )


def test_random_calls_never_break_the_rules(tmp_path):
    rng = random.Random(1)

    def fake_model(text, agent_said):
        if rng.random() < 0.05:
            raise UnderstandError("down")
        return random_turn(rng)

    agent = graph.Agent(tmp_path / "fuzz.db", understand=fake_model, find_address=lambda conn, spoken, said: db.match_address(conn, spoken))
    reports = lambda call_id: agent.conn.execute("SELECT count(*) FROM reports WHERE call_id = ?", (call_id,)).fetchone()[0]
    outcomes = set()

    for number in range(100):
        call_id = f"call-{number}"
        last_reply = ""
        for _ in range(8):
            state = agent.take_turn(call_id, rng.choice(TEXTS))
            reply, outcome = state["reply"], state.get("outcome")
            assert reply and MARKER not in reply  # caller's words are never echoed back
            if outcome:
                outcomes.add(outcome)
                assert "911" in reply  # every ending reminds the caller about 911
                assert reports(call_id) == (outcome == "filed")  # only a filed call writes a report
                if outcome == "filed":  # and only after the caller was asked to confirm
                    assert "Is that right?" in last_reply or "Did you mean" in last_reply
                again = agent.take_turn(call_id, "hello")  # a finished call stays finished
                assert again["reply"] == graph.CALL_OVER
                assert reports(call_id) == (outcome == "filed")
                break
            last_reply = reply

    assert outcomes == {"filed", "emergency", "handoff", "ended"}  # the random calls reached every ending
    agent.close()
