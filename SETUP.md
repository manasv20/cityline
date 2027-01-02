# Run it on your own Mac

No accounts and no API keys. A LiveKit server, the model, speech-to-text and the voices all run on your computer. Two things do leave it: an address you give is checked with NYC's public GeoSearch service, and the web page loads the LiveKit browser library from a public CDN.

**You need:** an Apple silicon Mac (built and tried on 24 GB of memory; less is untested), about 12 GB of free disk and [Homebrew](https://brew.sh).

## 1. Install

```bash
brew install uv ollama livekit
git clone https://github.com/manasv20/cityline.git
cd cityline
uv sync
```

## 2. Get the model

In a terminal of its own, unless Ollama is already running:

```bash
ollama serve
```

Then, once (8 GB):

```bash
ollama pull gemma3:12b
```

## 3. Settings

Create a file named `.env` in the project folder. The key and secret below are LiveKit's public development values, for this computer only.

```
LIVEKIT_URL=ws://localhost:7880
LIVEKIT_API_KEY=devkey
LIVEKIT_API_SECRET=secret
CITYLINE_MODEL=gemma3:12b
CITYLINE_TRANSLATE_MODEL=gemma3:12b
CITYLINE_CONSENT_MODEL=gemma3:12b
CITYLINE_STT=whisper
CITYLINE_TTS=say
```

## 4. Start it

Each command goes in its own terminal, from the project folder:

```bash
livekit-server --dev
```

```bash
uv run python -m cityline.agent start
```

```bash
uv run python -m cityline.web
```

Open <http://localhost:8000>, pick a language, tick the consent box and press call. Use headphones, or the agent may hear itself.

The first start downloads the speech-to-text model (about 3 GB), so give it a few minutes. Replies take several seconds.

## Nicer voices (optional)

In **System Settings → Accessibility → Spoken Content → System Voice → Manage Voices**, download **Ava (Premium)** for English and **Kiyara (Premium)** for Hindi. Without them the basic Mac voices are used. The menu names can differ between macOS versions.

## If something fails

| What you see | Check |
|---|---|
| The page connects but nobody answers | The agent terminal is still running and shows no error |
| "Model" or "system" error on the first reply | `ollama serve` is running and `ollama list` shows `gemma3:12b` |
| No microphone | Allow it in the browser; you can still type |
| Port already in use | Another LiveKit server or web page is running; stop it |
| The agent stops with `address already in use` on port 8081 | Another agent is already running on this Mac; stop it |

## Check the code

```bash
uv run pytest
```

## A phone number

This needs a free [LiveKit Cloud](https://cloud.livekit.io) project in place of the local server. See "A phone number" in the [README](README.md).
