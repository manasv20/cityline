"""Rules that hold on every call, whatever the model says.

Two more are built into the call flow: the model never writes a reply, and nothing is saved before the caller says yes.
"""

import re

from cityline import i18n

MAX_INPUT_CHARS = 300  # one thing a caller says; longer is noise or an attack on the model
MAX_TURNS = 20  # a call that goes on this long goes to a person

# A backup for the model, not a replacement. It prefers a false alarm to a missed emergency.
DANGER_WORDS = re.compile(
    r"\b(gun|guns|gunshots?|gunfire|shots|shot|stabbed|stabbing|knife|bleeding|on fire|overdosed?"
    r"|unconscious|not breathing|can't breathe|heart attack|screaming for help)\b|" + i18n.DANGER,
    re.IGNORECASE,
)


# A question about a fine may only be answered by an entry about fines.
FINE_WORDS = re.compile(r"\b(fine|fines|fined|penalty|penalties)\b|" + i18n.FINE, re.IGNORECASE)
# Subjects with no approved answer. A model tends to reply with the nearest one, which would mislead.
NOT_COVERED = re.compile(r"\b(lawyer|weather|rain|quiet hours)\b|" + i18n.NOT_COVERED, re.IGNORECASE)


# Small talk is the one thing the model words itself. A reply that could pass for a fact or a promise is dropped.
CLAIMS = re.compile(
    r"\d|https?:|www\.|police|officer|\bsen[dt]\b|dispatch|\bfil(e|ed)\b|record|report|ticket|\bfine[ds]?\b|legal|allowed|on the way|\bwill\b|\bi'?ll\b"
    r"|polic[ií]a|envi[aeé]|reporte|multa|permitid|полиц|отправ|зарегистр|законн|штраф|разреш|पुलिस|भेज|दर्ज|रिपोर्ट|कानूनी|जुर्माना|अनुमति|警|派|记录|合法|罚|允许",
    re.IGNORECASE,
)
SCRIPTS = {"hi": r"[\u0900-\u097f]", "ru": r"[\u0400-\u04ff]", "zh": r"[\u4e00-\u9fff]", "en": r"[a-z]", "es": r"[a-z]"}
MAX_CHAT_CHARS = 200


def safe_chat(reply, lang):
    """The model's small talk if it is short, in the caller's language and claims nothing. Otherwise None."""
    reply = " ".join((reply or "").split())
    if not reply or len(reply) > MAX_CHAT_CHARS or CLAIMS.search(reply) or not re.search(SCRIPTS.get(lang, r"(?!)"), reply, re.IGNORECASE):
        return None
    if lang == "en" and re.search("[¡¿ñ]", reply):  # Spanish passes the alphabet check above
        return None
    return reply


def clean(text):
    """Drop control characters and extra spaces."""
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())
