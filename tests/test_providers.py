import pytest

from cityline import providers


def test_provider_order_follows_the_setting_and_skips_missing_keys(monkeypatch):
    monkeypatch.setenv("CITYLINE_TTS", "elevenlabs,deepgram")
    monkeypatch.delenv("ELEVEN_API_KEY", raising=False)
    monkeypatch.setenv("DEEPGRAM_API_KEY", "x")
    assert providers.chosen(providers.TTS, "CITYLINE_TTS") == ["deepgram"]


def test_unknown_provider_is_refused(monkeypatch):
    monkeypatch.setenv("CITYLINE_TTS", "nope")
    with pytest.raises(ValueError):
        providers.chosen(providers.TTS, "CITYLINE_TTS")


def test_a_broken_backup_does_not_stop_calls(monkeypatch):
    def broken():
        raise ValueError("retired model")

    monkeypatch.setenv("KEY", "x")
    monkeypatch.delenv("SETTING", raising=False)
    assert providers.build({"good": ("KEY", lambda: "voice"), "bad": ("KEY", broken)}, "SETTING") == ["voice"]
