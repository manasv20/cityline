# cityline

> **Unofficial open-source demo.** Not connected to or endorsed by any city. Nothing it records is sent to 311 or to anyone else.
> **In danger or an emergency? Call 911.** For a real non-emergency report in New York City, contact 311.
> `cityline/knowledge_nyc.json` holds sourced NYC notes collected on December 31, 2026. The agent does not use them yet, and they may be out of date.

A **demo** non-emergency voice line for a **made-up city (Lakemont)**. It takes noise and fireworks reports, joins repeat reports to one open incident, answers a few approved questions, and sends anything dangerous to 911. All data is synthetic. It is not connected to a phone number.

## Run with Docker

```bash
cp .env.example .env      # add your OpenAI and Deepgram keys
docker compose up --build # then open http://localhost:8000
```

This is for your own computer: ports are local only, there is no login, and LiveKit uses its public development key.
Speech providers are chosen with `CITYLINE_STT` and `CITYLINE_TTS`; add one in `cityline/providers.py`.

## Knowledge base, guardrails, records and evals

- **Knowledge base:** `cityline/knowledge.json`. The only facts the agent may state. Each entry has an answer and its source.
- **Guardrails:** `cityline/guardrails.py` (danger words, input length, call length, subjects with no approved answer). The model never writes a reply, and nothing is saved before the caller says yes.
- **Records:** each finished or dropped call saves one JSON record (`cityline/records.py`). `unanswered` lists questions to consider adding to the knowledge base.
- **Evals:** `uv run python -m cityline.evals` plays the scripted calls and fails if a set drops below 90% or an emergency is missed. It costs a few cents.

## Why this problem (and what we don't know)
Public 311 records for New Year's Eve 2025-26 suggest noise and fireworks reports roughly double, and many are repeats:
- New York (6 p.m. Dec 31 to 6 a.m. Jan 1): 1,813 noise and fireworks reports vs 809 on Dec 17. About 27% were repeats (same address and type within 2 hours).
- Austin: 472 of 532 requests were fireworks, 57% by phone.

**Caveats:** these numbers came from search summaries, not re-checked against the primary data. One night, one comparison night. A "repeat" may just be someone saying it is still going on. No call-taker has confirmed the problem. Similar AI non-emergency agents already exist in other cities, so the edge here is measured results, not the idea.

## How it works
The model only **interprets** the caller (one structured call per turn). Code (LangGraph) picks every step. Every sentence the caller hears is a fixed template or an approved answer from the knowledge base, `cityline/knowledge.json`, so the agent cannot invent facts. Danger = keyword list OR the model's flag, then a fixed "call 911" message and the normal flow stops.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	listen(listen)
	emergency(emergency)
	goodbye(goodbye)
	handoff(handoff)
	ask(ask)
	question(question)
	save(save)
	__end__([<p>__end__</p>]):::last
	__start__ --> listen;
	listen -.-> ask;
	listen -.-> emergency;
	listen -.-> goodbye;
	listen -.-> handoff;
	listen -.-> question;
	listen -.-> save;
	ask --> __end__;
	emergency --> __end__;
	goodbye --> __end__;
	handoff --> __end__;
	question --> __end__;
	save --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Results (measured)
| Test | Result | Note |
|---|---|---|
| Free logic tests | 45 pass | includes a 100-call random-input test |
| 30 practice calls, text | 30/30 Haiku and Sonnet | **prompt was tuned on these, so this is not a clean score** |
| 25 held-out calls, text, run once | **24/25** both models | the miss was a real bug (caller drops "Avenue"), fixed after |
| Danger calls (held-out) | 3/3 sent to 911, 0 safe calls wrongly sent | small sample |
| Practice calls through local speech (Parakeet + Kokoro) | 29/30 | |
| Held-out through local speech | 23/25 | one miss is a test artifact ("harbour"), one is the phone number |
| Practice calls through cloud speech (Deepgram) | 28/30 | misheard "9 Birch Ave" as "9 Berchave" once; phone number again |

**Phone numbers:** speech-to-text often drops digits ("555-0142" becomes "555142"). The agent now only saves a number with 7 or 10 digits, otherwise says it did not catch one and does not save it. So those calls "fail" the test because the safe behaviour is to not save a wrong number.

**Speed (target was under 1.5 s per turn on 95% of turns, cloud mode): NOT MET.**
| Mode | Median per turn | 95th percentile |
|---|---|---|
| Text only | about 1.8 s | 2.3 to 2.7 s |
| Local speech | 2.2 s | 3.4 s |
| Cloud speech (Deepgram, not streaming) | 4.6 s | 7.3 s |

Most of the time is the model call (about 1.9 s, of which about 0.7 s is starting the `claude` CLI). Cloud is slower because speech is sent as whole files, not streamed.

**Cost:** about $0.01 per call for cloud speech plus the model. Total spent so far is under $1 of the $10 limit.

## Known limits
- No interrupting (barge-in). One person speaks at a time.
- Plays through laptop speakers. **No real phone line.**
- Speech tests used clean synthetic voices, so they are optimistic.
- Phone digits are fragile.
- One night of public data.

## Run it
```
uv run pytest                                  # free tests
uv run python -m cityline.cli --trace          # typed playground
uv run python -m cityline.web                  # web page with Call and Hang up, http://localhost:8000
uv run python -m cityline.call                 # you call the agent (mic)
uv run python -m cityline.call --dial          # the agent "calls" you: rings, then speaks first
uv run python -m cityline.call --mode cloud --approve-cost   # Deepgram (paid)
uv run python -m cityline.report --calls heldout             # score the held-out set
```
Needs the `claude` CLI logged in. Cloud mode needs `DEEPGRAM_API_KEY` in `.env`. Your terminal needs microphone permission.

## Tracing (Langfuse)
Off unless `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are in `.env` (also `LANGFUSE_HOST`, for example `https://cloud.langfuse.com` or `https://us.cloud.langfuse.com`). Each call is one Langfuse *session*, each caller turn one trace, showing: what was heard (with seconds), the model's understanding (input, output, retry count), which graph step ran, the reply, and how long speaking took. **Caller words and replies are sent to Langfuse**, so use it on demo calls only.

## 2-minute demo script
1. Show the diagram. Say: "Claude only listens. Code decides."
2. `--dial`: it rings and speaks first. Report fireworks at "14 Alder Street".
3. Call again, same address: show one incident with two reports.
4. Say "I think I heard shots": it says call 911 and stops.
5. Show the results table, including the misses and the missed speed target.
