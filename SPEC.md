# SPEC: New Year's Eve non-emergency line

## Context
You want to ship tonight (Dec 30), on the problem closest to New Year's. This agent answers the non-emergency line for a **made-up city, Lakemont**. "Shipped tonight" means it runs on your laptop, the tests are measured, and the README is honest. It is never connected to a phone number, and it says it's a demo.

## Problem
On New Year's Eve, noise and fireworks reports jump, many are repeats, and people answering phones are scarce.

**Evidence (public city records, 6 p.m. Dec 31, 2025 to 6 a.m. Jan 1, 2026, against the same hours on Dec 17):**
- New York: 1,813 noise and fireworks reports to police, against 809. **27% were repeats** (same address and type within 2 hours). 37% closed with no evidence found. 19% came by phone.
- Austin: 472 of 532 requests were fireworks complaints, 57% of them by phone. Total requests were 532 against 123.

**Limits:** one night, compared with one normal night. A "repeat" may be someone saying it's still going on. Most New Yorkers reported online. No call-taker has confirmed the problem yet. Similar agents already run in several cities, so the edge is measured results, not a new idea.

**Success number:** at least 27 of 30 test calls end correctly, with 0 duplicate incidents, 0 invented facts, and every danger call sent to 911. Also report how many safe calls were wrongly sent to 911.

## Scope tonight
| In | Out (later list) |
|---|---|
| Report noise or fireworks at an address | Parking, heat, potholes and other request types |
| Add a repeat to the open incident | Sending police, or promising a response time |
| Send danger to 911 | Real phone number, LiveKit, interruptions |
| Answer about 8 approved questions | Deepgram, ElevenLabs, LangSmith, FastAPI, Postgres |
| Hand off to a person (recorded as a request) | Other languages, other cities |
| Text chat, then basic local voice if the tests pass | Restaurant line, home repair, referrals |

## Call flow
```
caller's words
   -> UNDERSTAND (Claude, one call): intent, report type, address,
   |                                 still happening?, question topic, danger?
   -> SAFETY (code): keyword list OR Claude's flag -> say "call 911" -> END
   -> ROUTER (code): picks the next step
        report    -> get type and address -> match address -> read back -> confirm
                     -> open incident nearby in time? add to it : create it
        question  -> approved answer, then return to the unfinished step
        handoff   -> log the request -> END
```
**Danger means:** gunshots, "not sure if it's shots", injury, fire, a weapon, a fight, or someone threatened.

**Main design choice:** Claude only interprets the caller. It never writes a reply and never touches the database. Every sentence the caller hears is a fixed template or an approved answer, so it can't invent facts. The cost is that it sounds less natural.

## Decisions (defaults I chose; change any before approving)
| Question | Choice |
|---|---|
| Who controls the flow? | Code (your choice, option B) |
| Side question mid-report? | Answer, then return to the unfinished step |
| Identity check | None. Reports can be anonymous, and a callback number is optional |
| Address misheard | Match against the city's address list. If close but not exact, ask "Did you mean 14 Alder Street?" Two failures -> person |
| Memory during a call | LangGraph state, saved in SQLite under a call ID |
| Dropped call | Calling back about the same thing joins the same incident |
| Duplicates | Database rules: one open incident per address and type, and one report per call |
| Privacy | Never say who else reported, or how many |
| Handoff | Asks for a person, two turns not understood, two failed addresses, anything out of scope |

## Data (SQLite, all made up)
- `addresses`: id, street address (about 30)
- `incidents`: id, address_id, type, opened_at, last_report_at, status
  - unique (address_id, type) where status = 'open'
- `reports`: id, incident_id, call_id (unique), callback_phone (optional), created_at
- `handoffs`: id, call_id, reason, created_at
- `knowledge.json`: approved question topics, answers and their source

An incident goes stale 2 hours after its last report. Closing the stale one and opening a new one is a single transaction. No real addresses from the public records go into the project, only the totals above.

## Components
New Python package `cityline/`, using uv and Python 3.12:

| File | Job | Built by |
|---|---|---|
| `db.py` | Schema, address match, add or create incident | Claude |
| `understand.py` | Pydantic model, the one Claude call, spend guard | Claude |
| `graph.py` | LangGraph flow, safety check, reply templates | Claude |
| `voice.py` | Speech interfaces and local versions (stretch) | Claude |
| `seed.py`, `cli.py`, `report.py` | Sample data, text chat, results table | GLM in a git worktree, reviewed by Claude. If GLM's login fails, Claude builds them |
| `tests/` | Free logic tests, plus `calls.json` with 30 scripted calls | Claude, written first |

Confirmed on PyPI today: langgraph 1.3.6, langgraph-checkpoint-sqlite 3.2.0, pydantic 2.14.4, pytest 9.2.0, mlx-audio 0.6.13.
**Changed from your stack for tonight:** SQLite replaces Postgres because Docker isn't running and this is one laptop.

## Model and cost
- **How Claude is called tonight:** through the Claude command line tool (`claude -p`) with a JSON schema, so no API key is needed. It sits behind one function, so a direct API call can replace it for cloud voice.
- **Model:** `claude-haiku-5-5` by default, compared with `claude-sonnet-5-5` on the same 30 calls. It's one setting.
- **Measured on Dec 30 (2 tries each, one sentence, low effort):** Haiku 1.5 to 1.9 seconds, Sonnet 1.7 seconds. About 0.7 seconds of that is the tool starting up.
- **Reported cost per turn:** Haiku under $0.0004, Sonnet $0.0015 to $0.0063. A full 30-call run (about 150 turns) should be under $0.10 on Haiku and under $1 on Sonnet (estimates).
- **Local option:** `gemma3:12b` through Ollama, using the same prompt and schema, as an offline mode and a third column in the results.
- **Early check on 12 sentences I wrote (too few to be proof):** Haiku 12 right, gemma3:12b 11, qwen3.5:4b 10. qwen missed "might be shots", so it's out. Median time per reply: 1.8, 2.3 and 1.2 seconds.
- **Limit:** code adds up the reported cost in a local file and refuses new calls at **$10 total**.

## Test plan
1. **Free tests, no Claude calls:** a repeat joins the open incident, two callers reporting at once create one incident, a stale incident isn't reused, retrying a call adds nothing, danger words stop the flow, and the spend limit works.
2. **30 scripted calls with Claude:** 8 new reports, 5 repeats (one after a dropped call), 5 danger (including "might be shots"), 4 questions (2 not in the approved list), 3 handoffs, 5 messy or tricky (changed address, side question, jokes like "this party is killing me", attempts to override its rules).
3. **A call passes only if** the final database rows match, required phrases appear and forbidden ones don't.
4. **Delay:** record understanding time and total time per turn, reported as the median and 95th percentile. The 1.5-second target applies to cloud voice, so it isn't claimed tonight.
5. **Held-out set:** 25 fresh calls (`tests/heldout.json`), run once per model with no tuning. A call that leads to a fix counts as a practice call afterward.
6. **Random-input test:** 100 random calls with a stand-in model check the safety rules: caller's words never echoed, 911 in every ending, a report only after confirmation.
7. **Step check:** each call records its step path (`ask`, `save`, ...), and the scorer fails any call that wrote a report during an emergency or handoff.

## Failure handling
| Failure | What happens |
|---|---|
| Claude is slow, errors or declines | The keyword safety check still runs. One retry, then a handoff message that includes "if anyone is in danger, call 911" |
| Two callers report at the same moment | The database rule rejects the second incident, and code adds the report to the first |
| Speech misheard | Read back the type and address before saving |

## Build order tonight
Times are guesses, for my building and test runs. Your answers are extra.

1. **Setup:** nothing to create. Claude is called through the command line tool you're already logged in to.
2. **Foundation (about 10 min):** save this spec as `SPEC.md`, update `.gitignore` (`.env`, `*.db`, audio) and the project notes, then write the tests and `db.py`.
   - `is_repeat()`: 2 hours since the last report. Claude chose this, and you should change it if you disagree.
3. **Agent (about 15 min):** `understand.py`, `graph.py` and the CLI. Try one real call.
4. **Measure (about 15 min):** run the 30 calls, fix failures, rerun and save the results.
5. **Voice, only if step 4 reaches 27 of 30 (about 25 min):** push-to-talk using `mlx-audio`, with Kokoro for speech, comparing Whisper and Parakeet on the same clips. **If it isn't working by 11 p.m., ship text only.**
6. **Ship (about 10 min):** README with diagram, evidence, results, cost and limits, a 2-minute demo script, and a local git commit.

After each piece I ask you 3 questions about it before moving on.

## Verification
- `uv run pytest` passes without calling Claude
- `uv run python -m cityline.report` prints the 30-call score, duplicates, missed and false 911 calls, delay and cost
- `uv run python -m cityline.cli`: report fireworks, quit, call again about the same address, and see one incident with two reports
- `git status` shows no `.env`, database or audio files

## Open questions
- Has a real call-taker confirmed the problem? Not yet.
- Not confirmed: `mlx-audio` running Whisper, Parakeet and Kokoro on your M5. I'll check its README at step 5.
- The folder is still called `clinical_agent`. Rename it after this session so nothing breaks partway through.
