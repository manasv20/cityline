# cityline

> **Unofficial open-source demo.** Not connected to or endorsed by New York City or NYC311. Nothing it records is sent to anyone.
> **In danger or an emergency? Call 911.** For a real non-emergency report, contact 311.

A voice agent for a New York City non-emergency line over New Year's. It takes noise and fireworks reports, answers New Year's questions from sourced notes, says so when it can't help, and sends anything dangerous to 911.

It speaks English, Spanish, Chinese, Russian and Hindi. Haitian Creole and Bengali are not offered, because voice tests failed; the page says to call 311. A phone call offers English or Hindi. In Chinese, spoken questions work but a spoken report lost the house number in testing.

## How it works

The model only **interprets** the caller. Code picks every step, and every sentence the caller hears is a fixed template or an approved answer, so the model cannot write new wording. It can still misunderstand, which is why a report is read back before it is saved.

```
browser or phone -> LiveKit -> speech-to-text -> model (what did they mean?) -> code (what happens) -> voice
```

- **Knowledge base:** `cityline/knowledge.json`. The only facts the agent may state, each with its source. The notes were collected on December 31, 2026 and may be out of date. Holiday entries expire.
- **Guardrails:** danger words, input and call length limits, a second model must agree before an answer is given, and nothing is saved before the caller says yes. Three retries before a call ends.
- **Consent:** the page requires it before a call. On the phone the agent first asks which language you want. The greeting says the call is recorded and asks the caller to agree to talk to an AI agent.
- **Languages:** fixed sentences are translated ahead of time (`cityline/translations.json`). For Russian, Hindi and Chinese, the caller's words are translated to English before the model reads them.
- **Addresses:** the NYC Planning [GeoSearch](https://geosearch.planninglabs.nyc/) service. The house number is never guessed, and the borough is always confirmed.
- **Transcripts:** the web page saves each turn as text (no audio) in the local database, phone numbers masked. The greeting and consent box say so.
- **Records:** each call saves one JSON record. `uv run python -m cityline.review` lists the questions it couldn't answer.

## Hand a call to a person

Set `CITYLINE_STAFF_CODE` for both the agent and the web page, then open `/staff` and enter the code. When the assistant gives up, the caller asks for a person, the caller refuses the AI, or the model fails, the caller holds and the call appears there. "Take call" joins by voice; the assistant stops listening, and the human conversation is not transcribed. If nobody answers in `CITYLINE_WAIT_SECONDS` (default 60), the caller is told to call 311. Emergencies are never queued. This has been built for browser calls only, not phone calls.

## Run on local models (macOS)

**Setting up your own copy? Follow [SETUP.md](SETUP.md).**

Speech-to-text (Whisper), the AI model and the voices run on your computer. Run a LiveKit dev server, then the agent and web page with `CITYLINE_MODEL=gemma3:12b CITYLINE_TRANSLATE_MODEL=gemma3:12b CITYLINE_STT=whisper CITYLINE_TTS=say` and Ollama running. Address lookup still goes to NYC GeoSearch. Replies take several seconds; see the spoken results below.

## Public link, models on your Mac

LiveKit Cloud carries the audio while a Mac does the speech and thinking, so no model credit is used. Run `lk app env -w -e livekit.env.example`, then start the agent with the local settings above plus the `LIVEKIT_*` values from `.env.local` and `CITYLINE_AGENT_NAME=cityline-mac`. Give the web page the same `CITYLINE_AGENT_NAME`. The Mac must stay awake.

## A phone number

LiveKit Cloud gives each project a free US number (`lk number search`, `lk number purchase`). Route it with a dispatch rule that uses individual rooms with the prefix `call-en-` and names your agent. A phone call starts by asking for English or Hindi: say the language, or press 1 or 2. Transcripts are saved by the agent under a hash, not the caller's number.

## Run with Docker

```bash
cp .env.example .env      # add your OpenAI and Deepgram keys
docker compose up --build # then open http://localhost:8000
```

For your own computer only: ports are local, there is no login, and LiveKit uses its public development key.

## Run on LiveKit Cloud

```bash
lk cloud auth
lk agent create --region us-east --secrets-file <your secrets file> .
uv run python -m cityline.demo_cloud   # the web page on your computer, http://localhost:8001
```

Secrets: `DEEPGRAM_API_KEY`, `CITYLINE_MODEL=google/gemini-2.5-flash-lite`, and `CITYLINE_FALLBACK_MODEL`, `CITYLINE_CHECK_MODEL` and `CITYLINE_TRANSLATE_MODEL`, all `openai/gpt-4.1-mini`. Model names with a `/` go through LiveKit Inference and need no model key. The free plan limits model requests per minute.

## Put the web page on Fly.io

The agent stays on LiveKit Cloud; `fly.toml` runs only the page.

```bash
fly apps create <name>            # then set that name in fly.toml
fly volumes create cityline_data --size 1 --region iad
fly secrets import --stage        # LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, CITYLINE_ACCESS_CODE
fly deploy --ha=false
```

Share `https://<name>.fly.dev/#code=<access code>`. Set the access code whenever the LiveKit key is set, or anyone who finds the page can use your credit.

Speech providers are chosen with `CITYLINE_STT` and `CITYLINE_TTS`; add one in `cityline/providers.py`.

## Measured results

Gemini 2.5 Flash Lite, checked by GPT-4.1 mini, typed text, December 31, 2026:

| Set | Correct |
|---|---|
| Practice calls (tuned on) | 30/30 |
| Held-out calls (expectations updated for the New York change) | 25/25 |
| New York addresses (tuned on) | 5/5 |
| Questions (tuned on) | 13/13 |
| Swearing, jokes, injected instructions (tuned on) | 16/16 |
| Spanish, Chinese, Russian, Hindi (tuned on) | 12/12 |

No emergency was missed in these sets. Practice and held-out calls use made-up street addresses so they run the same every time.

Local models only (Gemma 3 12B through Ollama, January 1, 2027):

| Set | Correct |
|---|---|
| Typed: practice, addresses, questions, abuse and languages, including Bengali (tuned on) | 79/79 |
| Typed: held-out | 24/25 (22/25 on its first run, before fixes) |
| Typed: Hindi (tuned on) | 16/16 |
| **Real voice, English** (one speaker) | 10/10 calls, about 96% of words heard right |
| **Real voice, Hindi** (one speaker) | 9/9 calls, about 70% of words heard right |

No emergency was missed and no call was wrongly sent to 911. These sets are small, and many fixes were written for their failures, so full marks show no known failures, not accuracy on new callers.

**Real voice** means one person reading set sentences into a laptop microphone. The recordings go to speech-to-text and then the call flow, with the language already chosen, so this does not test phone audio, interruptions or the language question. The word count is strict: a spelling or script difference, such as an English word written in Devanagari, counts as a miss. Record your own with `uv run python -m cityline.real_voice record en` (or `hi`), then `score en`.

An earlier run with computer voices scored 17/17 (13/17 before fixes), with a median reply of 7.5 s on the Mac. It has not been rerun since the latest changes: `uv run python -m cityline.local_speech_eval`.

```bash
uv run pytest                                          # free logic tests
uv run python -m cityline.evals                        # model evals (uses model credit)
uv run python -m cityline.noise_test --approve-cost    # noisy speech (macOS, Deepgram)
```

## Known limits

- The translations and the other languages' word lists (yes, no, danger) were written by AI and **not checked by a native speaker**. Spanish, Chinese, Russian and Bengali have only three typed test calls each.
- Real human speech has been tested only in English and Hindi, from one speaker. Mixed Hindi and English is not yet tested on real speech. Bengali is translated but switched off.
- The consent notice is long and can't be interrupted, so a "yes" said while it plays is ignored.
- Reports reach no one. This must not replace city staff.
- Transcript text is deleted after `CITYLINE_KEEP_DAYS` (30), when the next turn is saved. Reports and call records are kept.
- No login, no shared database, and cloud records are lost when the agent restarts.
- On one Mac with Gemma 3 12B, replies queue: about four callers at once is the limit. In a load test, some of six or more simultaneous replies took longer than the agent's 25-second cutoff.
- The phone line offers English and Hindi only. Outbound AI calls need the called person's consent.
- Optional Langfuse tracing sends caller words to Langfuse, with phone numbers masked.

## License

MIT
