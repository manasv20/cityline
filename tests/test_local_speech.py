import sys

import pytest

from cityline import providers


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Apple silicon")
def test_silence_is_not_transcribed_into_words():
    import numpy as np

    from cityline.whisper_stt import transcribe

    assert transcribe(np.zeros(16000, dtype="float32"), "en") == ""


@pytest.mark.skipif(sys.platform != "darwin", reason="needs Apple silicon")
def test_local_speech_needs_no_keys(monkeypatch):
    monkeypatch.setenv("CITYLINE_STT", "whisper")
    monkeypatch.setenv("CITYLINE_TTS", "say")
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.setattr("cityline.whisper_stt.worker.submit", lambda *a: None)
    assert type(providers.make_stt(None, "zh")).__name__ == "WhisperSTT"
    assert type(providers.make_tts("zh")).__name__ == "SayTTS"
