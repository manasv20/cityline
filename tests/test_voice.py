import pytest

from cityline import understand, voice


def test_cloud_speech_stops_at_the_spend_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(understand, "SPEND_FILE", tmp_path / "spend.json")
    understand.SPEND_FILE.write_text('{"usd": 10.0}')
    monkeypatch.setattr(voice.urllib.request, "urlopen", lambda *a, **k: pytest.fail("Deepgram was called"))
    with pytest.raises(voice.SpeechError, match="Spending limit"):
        voice.DeepgramSpeaker().synthesize("hello")


def test_cloud_speech_adds_its_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(understand, "SPEND_FILE", tmp_path / "spend.json")
    understand.add_spend(0.5)
    understand.add_spend(0.25)
    assert understand.spent() == pytest.approx(0.75)
