from cityline import real_voice


def test_word_errors_count_changes_additions_and_drops():
    said = real_voice.words("350 Fifth Avenue, Manhattan.")
    assert real_voice.word_errors(said, real_voice.words("350 fifth avenue manhattan")) == 0
    assert real_voice.word_errors(said, real_voice.words("355th Avenue Manhattan")) == 2
    assert real_voice.word_errors(said, []) == 4


def test_scoring_recordings_sends_no_traces():
    import subprocess
    import sys

    check = "from cityline import real_voice, trace; print(trace.ON)"
    assert subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, check=True).stdout.strip() == "False"
