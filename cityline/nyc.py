"""Real New York City addresses, from the city planning department's free lookup (no key needed).

The address a caller gives is sent to that service.
"""

import difflib
import json
import re
import urllib.parse
import urllib.request

from cityline import db

SEARCH = "https://geosearch.planninglabs.nyc/v2/search"
BOROUGHS = re.compile(r"\b(manhattan|brooklyn|queens|bronx|staten island)\b", re.IGNORECASE)
NEED_BOROUGH = "borough"
ORDINALS = dict(zip("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), map(str, range(1, 13))))


def _plain(street):
    """'Fifth Ave.', '5th Avenue' and '5 AVENUE' all become '5 avenue'."""
    words = db.normalize(street).split()
    words = ["center" if word == "centre" else word for word in words]  # speech-to-text writes the American spelling
    return " ".join(ORDINALS.get(word, re.sub(r"^(\d+)(st|nd|rd|th)$", r"\1", word)) for word in words)


def _ordinal(number):
    """"5" to "5th": the city's data says "5 AVENUE", which is read aloud as "five avenue"."""
    n = int(number[0])
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _search(text):
    url = f"{SEARCH}?{urllib.parse.urlencode({'text': text, 'size': 10})}"
    with urllib.request.urlopen(url, timeout=5) as response:
        return [feature["properties"] for feature in json.load(response)["features"]]


def _places(search, text):
    try:
        return search(text)
    except (ValueError, KeyError, TypeError) as error:  # a reply that isn't the list we expect is an outage too
        raise OSError(f"address service sent an unreadable reply: {error!r}") from error


def find_address(conn, spoken, said="", search=_search):
    """Return (address row, exact), (None, False) if not found, or (NEED_BOROUGH, False).

    The house number and borough must match: the same address often exists in two boroughs.
    """
    borough = BOROUGHS.search(spoken) or BOROUGHS.search(said)
    if not borough:
        return NEED_BOROUGH, False
    borough = borough.group(1).title()
    address = re.sub(r"^(\d{1,3}) (\d{2}) (?=\d)", r"\1-\2 ", BOROUGHS.sub("", spoken).strip(" ,"))  # Queens: "37 12 75th"
    number, _, name = address.partition(" ")
    name = _plain(name)
    best, best_score = None, 0
    for place in _places(search, f"{number} {name}, {borough}"):
        if (place.get("housenumber") or "").replace("-", "").lower() != number.replace("-", "").lower() or place.get("borough") != borough:
            continue
        found = _plain(place.get("street") or "")
        # Numbered streets must have the same number and the same kind: 5 Avenue is not 5 Street.
        if re.findall(r"\d+", name) != re.findall(r"\d+", found):
            continue
        score = max(difflib.SequenceMatcher(None, name, other).ratio() for other in (found, found.rsplit(" ", 1)[0]))
        if "CENTRE" in (place.get("street") or ""):
            score += 0.001  # "Center" and "Centre" sound the same; prefer the well-known spelling
        if score > best_score:
            best, best_score = place, score
    if best_score < 0.85:
        return None, False
    name = re.sub(r"\b\d+(?= (Avenue|Street|Road|Drive|Place)\b)", _ordinal, best["street"].title())
    street = f"{best['housenumber']} {name}, {borough}"
    conn.execute("INSERT OR IGNORE INTO addresses (street) VALUES (?)", (street,))
    return conn.execute("SELECT * FROM addresses WHERE street = ?", (street,)).fetchone(), best_score >= 1  # else "Did you mean"
