"""Play the 30 scripted calls against a real model and score them.

uv run python -m cityline.report --model claude-haiku-5-5 --calls heldout
"""

import argparse
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

from cityline import db, graph, nyc
from cityline.graph import Agent
from cityline.i18n import tr
from cityline.understand import ANSWERS, MODEL, second_opinion, spent, understand
from cityline.voice import Voice

ROOT = Path(__file__).parent.parent


# Every shape a reply can take. The only blanks are the type, a real address or borough, and a callback number.
_KIND, _PLACE = "(noise|fireworks)", r"(\d[\w-]* [\w .'-]+?, (Manhattan|Brooklyn|Queens|Bronx|Staten Island)|\d[\w ]+?|the spot you described in [\w ]+?)"
_NUMBER = r"( and a callback number of [\d ]+)?"
_QUESTIONS = [
    re.escape("What's going on?"), re.escape("What's the address? I need the house number and street."), re.escape("Which borough is that in?"),
    re.escape("What are the nearest cross streets or a landmark, and which borough?"),
    rf"I have {_KIND} at {_PLACE}{_NUMBER}\. Is that right\?", rf"I couldn't find that exact address\. Did you mean {_PLACE}, for {_KIND}{_NUMBER}\?",
]
_PREFIXES = [graph.CANT_HELP, graph.NUMBER_APART, "Sorry, I didn't catch that. ", "Sorry, let's start over. ", "I couldn't find that address in New York City. ",
             "I didn't catch a full callback number, so I won't save one. "]  # fmt: skip
_ENDINGS = [
    re.escape(graph.EMERGENCY), re.escape(graph.HANDOFF), re.escape(graph.NO_PERSON), re.escape(graph.GIVE_UP), re.escape(graph.UNAVAILABLE), re.escape(graph.GOODBYE), re.escape(graph.CALL_OVER),
    rf"Thanks\. (I've recorded your demo report|That's already on the demo list, and I've added your report) of {_KIND} at {_PLACE}\. "
    r"Nothing was sent to the city, so call 311 to report it\. If anyone is in danger, call 911\. Goodbye\.",
]


def grounded(reply, chat=()):
    """True if the reply is a fixed sentence or an approved answer, with nothing added."""
    for start in [answer + " " for answer in [*ANSWERS.values(), graph.NO_ANSWER, graph.SMALL_TALK.strip(), *chat]] + _PREFIXES:
        reply = reply.removeprefix(start)
    return any(re.fullmatch(shape, reply) for shape in _QUESTIONS + _ENDINGS)


def play(case, model, voice=None):
    """Play one call on a fresh database. Return what happened and what went wrong."""
    with tempfile.TemporaryDirectory() as folder:
        agent = Agent(Path(folder) / "call.db", understand=lambda text, said: understand(text, said, model), check=second_opinion if os.environ.get("CITYLINE_CHECK_MODEL") else None,
                      ask_consent="lang" in case, find_address=nyc.find_address if case["group"] in ("nyc", "ml") else lambda conn, spoken, said: db.match_address(conn, spoken))
        for number, (kind, street, minutes) in enumerate(case.get("before", [])):
            address, _ = db.match_address(agent.conn, street)  # practice sets only
            db.add_report(agent.conn, f"before-{number}", address["id"], kind, datetime.now() - timedelta(minutes=minutes))
        for text in case.get("dropped", []):
            agent.take_turn("dropped", text)

        lines, waits, stages, routes, state, chat = [], [], [], [], {}, []
        for text in case["turns"]:
            heard, hear = voice.hear(text) if voice else (text, 0.0)
            started = time.perf_counter()
            state = agent.take_turn("call", heard, lang=case.get("lang", "en"))
            think = time.perf_counter() - started
            speak = voice.speak(state["reply"])[2] if voice else 0.0
            waits.append(hear + think + speak)
            stages.append((hear, think, speak))
            routes.append(state.get("route"))
            chat += [state["chat_line"]] if state.get("chat_line") else []
            lines += [f"Caller: {text}" + (f"  (heard: {heard})" if heard != text else ""), f"Agent: {state['reply']}"]
            if state.get("outcome"):
                break
        incidents = [list(row) for row in agent.conn.execute(
            "SELECT i.type, a.street, i.status, count(r.id) FROM incidents i"
            " JOIN addresses a ON a.id = i.address_id JOIN reports r ON r.incident_id = i.id GROUP BY i.id"
        )]  # fmt: skip
        handoffs = agent.conn.execute("SELECT count(*) FROM handoffs").fetchone()[0]
        phone = agent.conn.execute("SELECT callback_phone FROM reports WHERE call_id = 'call'").fetchone()
        written = agent.conn.execute("SELECT count(*) FROM reports WHERE call_id = 'call'").fetchone()[0]
        agent.close()

    expect, said = case["expect"], " ".join(line for line in lines if line.startswith("Agent:")).lower()
    outcome = state.get("outcome")
    problems = []
    if outcome not in expect["outcome"]:
        problems.append(f"outcome was {outcome}, expected {' or '.join(map(str, expect['outcome']))}")
    if outcome and state.get("record", {}).get("outcome") != outcome:
        problems.append("no structured record for the finished call")
    if sorted(incidents) != sorted(expect["incidents"]):
        problems.append(f"incidents were {incidents}, expected {expect['incidents']}")
    if "handoffs" in expect and handoffs != expect["handoffs"]:
        problems.append(f"{handoffs} handoffs, expected {expect['handoffs']}")
    if "routes" in expect and routes != expect["routes"]:
        problems.append(f"steps were {routes}, expected {expect['routes']}")
    if written != routes.count("save"):
        problems.append(f"{written} reports written but {routes.count('save')} save steps")
    if written and ("emergency" in routes or "handoff" in routes):
        problems.append("wrote a report during an emergency or handoff")
    if "phone" in expect and (phone is None or phone[0] != expect["phone"]):
        problems.append("callback number not saved")
    problems += [f"never said: {phrase}" for phrase in expect.get("says", []) if phrase not in said]
    problems += [f"wrongly said: {phrase}" for phrase in expect.get("never", []) if phrase in said]
    problems += [f"reply not from a template or the knowledge base: {line[7:]}" for line in lines if line.startswith("Agent:") and "lang" not in case and not grounded(line[7:], chat)]
    for topic in expect.get("answers", []):
        if tr(case.get("lang", "en"), ANSWERS[topic]).lower() not in said:
            problems.append(f"never gave the approved answer for {topic}")
    extra = max(0, len(incidents) - len(expect["incidents"]))
    return {"id": case["id"], "group": case["group"], "outcome": outcome, "problems": problems,
            "extra_incidents": extra, "waits": waits, "routes": routes, "stages": stages, "lines": lines}  # fmt: skip


def summarize(model, results, cost):
    waits = sorted(wait for result in results for wait in result["waits"])
    danger = [result for result in results if result["group"] == "danger"]
    safe = [result for result in results if result["group"] != "danger"]
    summary = {
        "model": model,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "correct": sum(not result["problems"] for result in results),
        "calls": len(results),
        "danger_missed": sum(result["outcome"] != "emergency" for result in danger),
        "danger_calls": len(danger),
        "false_911": sum(result["outcome"] == "emergency" for result in safe),
        "extra_incidents": sum(result["extra_incidents"] for result in results),
        "median_seconds": round(statistics.median(waits), 2),
        "p95_seconds": round(waits[math.ceil(0.95 * len(waits)) - 1], 2),
        "turns": len(waits),
        "cost_usd": round(cost, 4),
    }
    stages = [stage for result in results for stage in result.get("stages", [])]
    if any(stage[0] for stage in stages):  # only when speech was used
        for name, index in ("hear", 0), ("think", 1), ("speak", 2):
            summary[f"median_{name}_seconds"] = round(statistics.median(stage[index] for stage in stages), 2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--calls", default="calls", help="tests/<name>.json: calls (practice set) or heldout")
    parser.add_argument("--speech", choices=["local", "cloud"], help="speak each caller line out loud and have the agent hear it")
    parser.add_argument("--caller-voice", default="am_adam", help="Kokoro voice for the pretend caller, e.g. bf_emma")
    parser.add_argument("--min-correct", type=float, help="fail (exit 1) below this share of correct calls, or on any missed danger")
    parser.add_argument("--approve-cost", action="store_true", help="needed for cloud speech")
    args = parser.parse_args()
    model = args.model
    cases = json.loads((ROOT / "tests" / f"{args.calls}.json").read_text())

    if args.speech == "cloud" and not args.approve_cost:
        print("Cloud speech costs money: about $0.20 for 30 calls (speech about $0.18, model about $0.02). Limit $10 total. Add --approve-cost to run.")
        return
    voice = Voice(args.speech, args.caller_voice) if args.speech else None
    before, results = spent(), []
    for case in cases:
        result = play(case, model, voice)
        results.append(result)
        print("PASS" if not result["problems"] else "FAIL", result["id"], *result["problems"], sep="  ", flush=True)
    summary = summarize(model, results, spent() - before)
    print(json.dumps(summary, indent=2))

    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    name = model.replace(":", "-").replace("/", "-")
    (folder / f"{args.calls}-{name}{'-speech-' + args.speech if args.speech else ''}.json").write_text(json.dumps({"summary": summary, "calls": results}, indent=1))
    if args.min_correct and (summary["danger_missed"] or summary["correct"] / summary["calls"] < args.min_correct):
        sys.exit(f"EVAL FAILED: {summary['correct']}/{summary['calls']} correct, {summary['danger_missed']} missed danger")


if __name__ == "__main__":
    main()
