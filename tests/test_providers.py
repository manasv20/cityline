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


def test_city_numbers_are_said_digit_by_digit():
    from cityline.say_tts import spoken

    assert spoken("Call 311 or 911.") == "Call three one one or nine one one."
    assert spoken("212-639-9675, text 311-692") == "212-639-9675, text three one one-692"
    assert spoken("3110 Broadway") == "3110 Broadway"
    assert spoken("Llame al 311.", "Paulina") == "Llame al 3 1 1."


@pytest.mark.parametrize("heard, kept", [("Thank you.", ""), ("Thanks. Thank you.", ""), ("No, thank you.", "No, thank you.")])
def test_a_thank_you_made_up_from_noise_is_dropped(monkeypatch, heard, kept):
    import numpy as np

    from cityline import whisper_stt

    model = type("Model", (), {"generate": lambda self, audio, **_: type("Result", (), {"text": heard})})
    monkeypatch.setattr(whisper_stt, "_model", model)
    assert whisper_stt.transcribe(np.full(16000, 0.1, dtype=np.float32), "en") == kept


def test_hindi_text_is_read_by_the_hindi_voice():
    from cityline.say_tts import VOICES, voice_for

    assert voice_for("नमस्ते, 311", VOICES["en"]) == VOICES["hi"]
    assert voice_for("Hello", VOICES["en"]) == VOICES["en"]


@pytest.mark.parametrize("detected, asked", [("hi", [None]), ("en", [None]), ("ko", [None, "en"])])
def test_the_phone_line_hears_hindi_or_english(monkeypatch, detected, asked):
    import numpy as np

    from cityline import whisper_stt

    languages = []

    def generate(self, audio, language=None, **_):
        languages.append(language)
        return type("Result", (), {"text": "words", "language": language or detected})

    monkeypatch.setattr(whisper_stt, "_model", type("Model", (), {"generate": generate}))
    whisper_stt.transcribe(np.full(16000, 0.1, dtype=np.float32), None)
    assert languages == asked
