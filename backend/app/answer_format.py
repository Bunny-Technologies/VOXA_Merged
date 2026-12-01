"""Pull a typed value out of what the caller actually said.

An open capture stage used to store the whole utterance. On the client's
INDO_HOME_INSTALLATION call (2026-09-08) that produced:

    postal_code      "जी जी, समझ गया समझ गया। पोस्टल कोड है 201304।"
    purchase_date    "हो जाते हैं उनके साथ।"
    geyser_capacity  "यहां तक।"
    geyser_quantity  "20 litre"

The pincode was in there but buried in chatter; the date and capacity were
not answers at all. The capacity is the damaging one: "यहां तक।" is noise, but
because an open slot accepts anything substantive it was stored and the stage
ADVANCED -- so when the caller then said "20 litre", his capacity, the bot had
moved on and filed it as the quantity. One bad accept shifts every field after
it. A wrong value is worse than a missing one because it is indistinguishable
from real data in the client's results.

So a slot that holds a structured value states what shape it is, the value is
extracted from the sentence rather than stored around it, and an answer that
does not contain one is not an answer. The format is inferred from the slot
name and the question, which means campaigns already compiled without it are
covered too -- the client's is, and it needs no recompile.

Names, addresses and free comments are deliberately left alone: there is no
shape to check, and guessing would reject real answers.
"""

from __future__ import annotations

import re
from typing import Dict, Optional

# Slot shapes this module can verify. FREE means "no shape", which is the
# default and the only safe answer for prose.
FREE = "free"
PINCODE = "pincode"
MOBILE = "mobile"
COUNT = "count"
MEASURE = "measure"
DURATION = "duration"
DATE = "date"

STRUCTURED_FORMATS = frozenset(
    {PINCODE, MOBILE, COUNT, MEASURE, DURATION, DATE}
)

# Devanagari and Telugu digits appear verbatim in STT output.
_DIGIT_TRANSLATION = str.maketrans(
    "०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯",
    "01234567890123456789",
)

# Small numbers are often spoken as words, especially for "how many?".
# Only 1-10 plus the round tens a caller would plausibly say for a quantity
# or a capacity; beyond that STT returns digits.
_NUMBER_WORDS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "char_": 4, "paanch": 5,
    "panch": 5, "chhah": 6, "chhe": 6, "che": 6, "saat": 7, "aath": 8,
    "nau": 9, "das": 10,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5,
    "छह": 6, "छे": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
    # Water-heater capacities are quoted in these, so a caller answering
    # "पंद्रह लीटर" must not be made to repeat himself.
    "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14, "पंद्रह": 15,
    "सोलह": 16, "सत्रह": 17, "अठारह": 18, "उन्नीस": 19,
    "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14,
    "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnees": 19,
    "बीस": 20, "पच्चीस": 25, "तीस": 30, "चालीस": 40, "पचास": 50,
    "सौ": 100,
    "bees": 20, "bis": 20, "pachchees": 25, "pachees": 25,
    "tees": 30, "chalis": 40, "pachas": 50, "sau": 100,
    "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "twentyfive": 25, "thirty": 30, "fifty": 50, "hundred": 100,
    # English numerals as the recognizer transliterates them on a Hindi
    # call: "मैडम वन!" was the answer to "how many geysers?" on
    # LOCAL-5806b80dcaa2 (2026-09-08) and read as no number at all.
    "वन": 1, "टू": 2, "थ्री": 3, "फोर": 4, "फाइव": 5, "सिक्स": 6,
    "सेवन": 7, "एट": 8, "नाइन": 9, "टेन": 10, "फिफ्टीन": 15,
    "ट्वेंटी": 20, "ट्वेंटीफाइव": 25,
}

# A measurement unit attached to a number means the caller gave a measure, not
# a count. "20 litre" is a capacity; accepting it as the number of geysers is
# exactly the mix-up seen on the client call.
_MEASURE_UNITS = (
    "litre", "liter", "ltr", "lt", "l",
    "लीटर", "लिटर",
    "kg", "kilo", "watt", "kw", "inch", "feet", "ft", "cm", "mm",
)

# A stretch of time is not a capacity and not a tally of things. On the
# client's 2026-09-08 call LOCAL-4e6f68d576aa the caller answered "आपके गीज़र
# की क्षमता कितनी है?" with "हां, 1 ईयर" and "आप कितने गीज़र इंस्टॉल करवाना
# चाहते हैं?" with "2 दिन में करवा दीजिए।" -- one year, and "do it in two
# days". Neither number was an answer, but no unit here was known, so the
# capacity was filed as 1 and the quantity as 2 and the bot then announced
# the request had been registered successfully.
_TIME_UNITS = (
    "hour", "hours", "hr", "hrs",
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "minute", "minutes", "min",
    "घंटा", "घंटे", "घंटों",
    "दिन", "दिनों", "हफ्ता", "हफ्ते", "सप्ताह",
    "महीना", "महीने", "महीनों", "साल", "साल्", "बरस", "वर्ष",
    "मिनट",
    # As the recognizer transliterates the English words on a Hindi call.
    "ईयर", "इयर", "मंथ", "डे", "डेज़", "आवर", "वीक",
    # And the Hindi words themselves in Roman script, which is what comes
    # back on a Hinglish call: "18 se 20 ghante" kept the 18 but lost the
    # unit, so a supply-hours answer read as a bare number.
    "ghanta", "ghante", "ghanton",
    "din", "dino", "hafta", "hafte",
    "mahina", "mahine", "saal", "baras", "varsh",
    "minat",
)

# Devanagari letters only. U+0964/U+0965 (danda, double danda) sit inside the
# block but are sentence punctuation, so including them in a "not a letter"
# lookaround made a unit stop matching whenever the sentence ended in one:
# "25 लीटर।" lost its unit, and "20 लीटर।" would have passed as a count.
_DEVANAGARI_LETTERS = "\u0900-\u0963\u0966-\u097f"

_MONTH_WORDS = (
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
    "nov", "dec",
    "जनवरी", "फरवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त",
    "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर",
)

# Slots that are free-form no matter how the question is worded. Checked
# first: a callback stage asks "a convenient date and time", which made the
# question-wording fallback below claim callback_time as a calendar date, so
# "shaam ko paanch baje" extracted nothing and the callback was never
# recorded. A time a caller offers is prose ("tomorrow evening", "after 6"),
# and so is a name or an address.
_FREE_SLOT_SIGNALS = (
    "callback", "time", "name", "address", "comment", "suggestion",
    "remark", "reason", "feedback", "note", "detail", "description",
)

# Slot-name signals, most specific first: "mobile_number" must read as a
# mobile and not as a count just because it contains "number".
_SLOT_SIGNALS = (
    (PINCODE, ("pincode", "pin_code", "postal", "postcode", "zip", "pin")),
    (MOBILE, ("mobile", "phone", "whatsapp", "contact_number", "msisdn")),
    (DATE, ("date", "dob", "birth", "purchased_on", "when")),
    (MEASURE, ("capacity", "litre", "liter", "size", "wattage", "volume")),
    # Before COUNT: "daily_supply_hours" and "power_cut_duration" are asking
    # how long, and a time unit on the answer is correct there rather than a
    # mix-up. Reading them as counts made the gate reject "आठ घंटे".
    (
        DURATION,
        (
            "duration", "hours", "hrs", "days", "weeks", "months", "years",
            "how_long", "period",
        ),
    ),
    (COUNT, ("quantity", "count", "how_many", "number_of", "units", "qty")),
)

# Question-wording signals, used only when the slot name says nothing.
_QUESTION_SIGNALS = (
    (PINCODE, ("पोस्टल कोड", "पिन कोड", "pincode", "postal code", "pin code")),
    (DATE, ("तारीख", "तिथि", "date", "kab kharida", "कब खरीदा")),
    (MEASURE, ("कैपेसिटी", "क्षमता", "capacity", "कितने लीटर", "litre")),
    # Before COUNT: both are phrased "कितने ..." and the more specific
    # reading has to win, or "कितने घंटे" is treated as a tally of things.
    (
        DURATION,
        (
            "कितने घंटे", "कितने दिन", "कितने महीने", "कितने साल",
            "कितनी देर", "how many hours", "how many days", "how long",
        ),
    ),
    (COUNT, ("कितने", "कितनी संख्या", "how many")),
)


def _normalize_digits(text: str) -> str:
    return str(text or "").translate(_DIGIT_TRANSLATION)


def _join_spoken_digits(text: str) -> str:
    """Collapse "2 0 1 3 0 4" into "201304".

    Postal codes and phone numbers are read digit by digit -- the client's own
    script instructs the bot to do exactly that -- so STT returns them spaced.
    """

    return re.sub(
        r"(?<!\d)(\d(?:[\s\-.]+\d){3,})(?!\d)",
        lambda match: re.sub(r"[\s\-.]+", "", match.group(1)),
        text,
    )


def _squash_digit_groups(text: str) -> str:
    """Close the gaps in "+91 98108 68018" and "98108-68018".

    A phone number or postal code is one long value that the caller or the
    recognizer may break into groups, so the separators inside a digit run
    carry no meaning. Only used for pincode and mobile: doing it for a count
    or a measure would fuse two unrelated numbers in one sentence.
    """

    return re.sub(
        r"(\d)[\s\-.]+(?=\d)",
        r"\1",
        text,
    )


def infer_answer_format(capture_slot: str, question_text: str = "") -> str:
    """The shape a slot holds, from its name and failing that its question.

    An explicit `answer_format` on the stage wins over this; see
    stage_answer_format.
    """

    slot = re.sub(r"[^a-z0-9]+", "_", str(capture_slot or "").lower())
    for marker in _FREE_SLOT_SIGNALS:
        if re.search(rf"(?:^|_){re.escape(marker)}(?:_|$)", slot):
            return FREE

    for fmt, markers in _SLOT_SIGNALS:
        for marker in markers:
            if re.search(rf"(?:^|_){re.escape(marker)}(?:_|$)", slot):
                return fmt

    question = str(question_text or "").lower()
    for fmt, markers in _QUESTION_SIGNALS:
        if any(marker.lower() in question for marker in markers):
            return fmt

    return FREE


def stage_answer_format(stage_def: Dict, capture_slot: str = "") -> str:
    """The declared format if the campaign states one, else the inferred one."""

    if not isinstance(stage_def, dict):
        return FREE

    declared = str(stage_def.get("answer_format") or "").strip().lower()
    if declared in STRUCTURED_FORMATS or declared == FREE:
        return declared

    slot = capture_slot or str(stage_def.get("capture") or "")
    question = " ".join(
        [str(stage_def.get("bot") or "")]
        + [
            str(value or "")
            for value in (stage_def.get("bot_by_language") or {}).values()
        ]
    )
    return infer_answer_format(slot, question)


def _first_number(text: str) -> Optional[int]:
    digits = re.search(r"(?<!\d)(\d{1,4})(?!\d)", text)
    if digits:
        return int(digits.group(1))
    for token in re.split(r"[^\w\u0900-\u097f]+", text):
        value = _NUMBER_WORDS.get(token.lower())
        if value is not None:
            return value
    return None


def _unit_from(text: str, units) -> str:
    """The first of `units` mentioned in the text, or "" if none is."""

    lowered = text.lower()
    for unit in units:
        if re.search(
            rf"(?<![a-z{_DEVANAGARI_LETTERS}]){re.escape(unit)}"
            rf"(?![a-z{_DEVANAGARI_LETTERS}])",
            lowered,
        ):
            return unit
    return ""


def _unit_in(text: str) -> str:
    """The measurement unit mentioned in the text, or "" if there is none."""

    return _unit_from(text, _MEASURE_UNITS)


def _time_unit_in(text: str) -> str:
    """The unit of time mentioned in the text, or "" if there is none."""

    return _unit_from(text, _TIME_UNITS)


def extract_answer(answer_format: str, text: str) -> Optional[str]:
    """The typed value inside the utterance, or None if it is not there.

    None means "the caller did not answer this question", which is the whole
    point: the stage must ask again rather than write down the sentence.
    """

    if answer_format not in STRUCTURED_FORMATS:
        return None

    raw = _normalize_digits(str(text or "").strip())
    if not raw:
        return None
    joined = _join_spoken_digits(raw)

    if answer_format == PINCODE:
        # Indian postal codes are six digits and never start with zero.
        match = re.search(
            r"(?<!\d)([1-9]\d{5})(?!\d)",
            _squash_digit_groups(joined),
        )
        return match.group(1) if match else None

    if answer_format == MOBILE:
        # Ten digits starting 6-9, optionally with a +91 / 0 prefix.
        match = re.search(
            r"(?<!\d)(?:\+?91|0)?([6-9]\d{9})(?!\d)",
            _squash_digit_groups(joined),
        )
        return match.group(1) if match else None

    if answer_format == COUNT:
        # A unit means this is a measurement, not a count: "20 litre"
        # answering "how many geysers?" is the caller still on the previous
        # question, and storing 20 would claim twenty units. A unit of time
        # is the same mistake in the other direction -- "2 दिन में करवा
        # दीजिए" is a deadline, not two geysers.
        if _unit_in(joined) or _time_unit_in(joined):
            return None
        value = _first_number(joined)
        if value is None or not 1 <= value <= 999:
            return None
        return str(value)

    if answer_format == MEASURE:
        # A span of time cannot be a capacity, and "1 ईयर" would otherwise
        # reduce to a bare "1" and be stored as though the caller had said
        # one litre. A bare number is still taken: a caller answering "15"
        # to "how many litres?" has answered.
        if _time_unit_in(joined):
            return None
        value = _first_number(joined)
        if value is None:
            return None
        # The unit is looked for on its own rather than next to a digit: the
        # number may be a word ("पंद्रह लीटर"), leaving no digit to anchor to.
        return f"{value} {_unit_in(joined)}".strip()

    if answer_format == DURATION:
        # How long, so a unit of time belongs here and a capacity unit does
        # not: "20 litre" is the caller answering the previous question.
        if _unit_in(joined):
            return None
        value = _first_number(joined)
        if value is None:
            return None
        return f"{value} {_time_unit_in(joined)}".strip()

    if answer_format == DATE:
        # A separated numeric date.
        match = re.search(
            r"(?<!\d)(\d{1,4}[\-/.]\d{1,2}(?:[\-/.]\d{2,4})?)(?!\d)",
            joined,
        )
        if match:
            return match.group(1)
        # A month by name, with whatever day and year sit beside it.
        lowered = joined.lower()
        for month in _MONTH_WORDS:
            if month not in lowered:
                continue
            window = re.search(
                rf"(\d{{1,2}}\s*)?{re.escape(month)}[a-z\u0900-\u097f]*"
                rf"(\s*\d{{2,4}})?",
                lowered,
            )
            if window:
                return re.sub(r"\s+", " ", window.group(0)).strip()
        return None

    return None
