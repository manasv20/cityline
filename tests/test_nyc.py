import pytest

from cityline import db, nyc

PLACES = [
    {"housenumber": "350", "street": "5 STREET", "borough": "Brooklyn"},
    {"housenumber": "350", "street": "5 AVENUE", "borough": "Brooklyn"},
    {"housenumber": "350", "street": "5 AVENUE", "borough": "Manhattan"},
]


def find(tmp_path, spoken, said=""):
    return nyc.find_address(db.connect(tmp_path / "t.db"), spoken, said, search=lambda text: PLACES)


def test_asks_for_the_borough(tmp_path):
    assert find(tmp_path, "350 5th Avenue")[0] == nyc.NEED_BOROUGH


def test_picks_the_right_borough_and_street(tmp_path):
    row, _ = find(tmp_path, "350 Fifth Avenue", "350 fifth avenue in Manhattan")
    assert row["street"] == "350 5th Avenue, Manhattan"


def test_never_guesses_the_house_number(tmp_path):
    assert find(tmp_path, "351 5th Avenue, Brooklyn")[0] is None


def test_speech_to_text_spellings_still_match(tmp_path):
    places = [{"housenumber": "37-12", "street": "75 STREET", "borough": "Queens"}, {"housenumber": "1", "street": "CENTRE STREET", "borough": "Manhattan"}]
    conn = db.connect(tmp_path / "s.db")
    for spoken in ["37 12 75th Street, Queens", "3712 75th Street, Queens", "1 Center Street, Manhattan"]:
        assert nyc.find_address(conn, spoken, search=lambda text: places)[0] is not None


@pytest.mark.parametrize("error", [ValueError("not JSON"), KeyError("features"), TypeError("not a list")])
def test_an_unreadable_reply_from_the_address_service_counts_as_an_outage(error):
    def search(text):
        raise error

    with pytest.raises(OSError):
        nyc.find_address(None, "1 Centre Street, Manhattan", search=search)
