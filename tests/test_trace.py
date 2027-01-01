import pytest

from cityline.trace import PHONE


@pytest.mark.parametrize("text", ["call 555-123-4567 back", '{"phone": "5551234"}', "a callback number of 5 5 5 1 2 3 4."])
def test_phone_numbers_are_masked(text):
    assert "[phone]" in PHONE.sub("[phone]", text)


@pytest.mark.parametrize("text", ["fireworks at 1200 Main Street", "call 911 now", "id d03757c3-597c-46ef-a5a2-5d5dfe14ac25"])
def test_other_numbers_are_kept(text):
    assert PHONE.sub("[phone]", text) == text
