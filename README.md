# cityline

> **Unofficial open-source demo.** Not connected to or endorsed by New York City or NYC311. Nothing it records is sent to anyone.
> **In danger or an emergency? Call 911.** For a real non-emergency report, contact 311.

A voice agent for a New York City non-emergency line over New Year's. It takes noise and fireworks reports, answers New Year's questions from sourced notes, says so when it can't help, and sends anything dangerous to 911.

## How it works

The model only **interprets** the caller. Code picks every step, and every sentence the caller hears is a fixed template or an approved answer, so the model cannot write new wording. It can still misunderstand, which is why a report is read back before it is saved.

```
browser or phone -> LiveKit -> speech-to-text -> model (what did they mean?) -> code (what happens) -> voice
```

- **Knowledge base:** `cityline/knowledge.json`. The only facts the agent may state, each with its source. The notes were collected on December 31, 2026 and may be out of date. Holiday entries expire.
- **Guardrails:** danger words, input and call length limits, a second model must agree before an answer is given, and nothing is saved before the caller says yes. Three retries before a call ends.
- **Consent:** the page requires it before a call, and the greeting says the caller is talking to an AI.
- **Addresses:** the NYC Planning [GeoSearch](https://geosearch.planninglabs.nyc/) service. The house number is never guessed, and the borough is always confirmed.
- **Records:** each call saves one JSON record. `uv run python -m cityline.review` lists the questions it couldn't answer.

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

Secrets: `DEEPGRAM_API_KEY`, `CITYLINE_MODEL=google/gemini-2.5-flash-lite`, `CITYLINE_FALLBACK_MODEL` and `CITYLINE_CHECK_MODEL=openai/gpt-4.1-mini`. Model names with a `/` go through LiveKit Inference and need no model key. The free plan limits model requests per minute.

Speech providers are chosen with `CITYLINE_STT` and `CITYLINE_TTS`; add one in `cityline/providers.py`.

## Measured results

Gemini 2.5 Flash Lite, checked by GPT-4.1 mini, typed text, December 31, 2026:

| Set | Correct |
|---|---|
| Practice calls (tuned on) | 30/30 |
| Held-out calls (expectations updated for the New York change) | 25/25 |
| New York addresses (tuned on) | 5/5 |
| Questions (tuned on) | 12/13 |
| Swearing, jokes, injected instructions (tuned on) | 16/16 |

No emergency was missed in these sets. Practice and held-out calls use made-up street addresses so they run the same every time.

**Spoken addresses are weaker.** Over synthetic speech, clean or with party noise and fireworks, 3 of 5 New York address calls passed before a final spelling fix. "350 Fifth Avenue" is heard as "355th Avenue"; the agent then asks for the number and street separately. No real human voices have been tested.

```bash
uv run pytest                                          # free logic tests
uv run python -m cityline.evals                        # model evals (uses model credit)
uv run python -m cityline.noise_test --approve-cost    # noisy speech (macOS, Deepgram)
```

## Known limits

- Reports reach no one. This must not replace city staff.
- No login, no shared database, and cloud records are lost when the agent restarts.
- No real phone line. Outbound AI calls need the called person's consent.
- Optional Langfuse tracing sends caller words to Langfuse, with phone numbers masked.

## License

MIT
