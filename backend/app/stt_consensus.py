"""Reconcile the two readings of a turn the streaming recognizer missed.

The rescue for a Hindi turn runs Gemini and the chirp_3 batch chain on the
same audio. Taking whichever answered first stored words nobody said: on the
2026-10-13 gate (rev 00337) a consent "नहीं नहीं नहीं" was filed as "हाँ",
and Gemini's "हम्म" was kept over the chain's "हां". Only a short yes/no
contradiction sends the turn back empty to be asked again. Re-asking on a
lone filler or an unconfirmed one-word reading was measured on that gate's
216 rescued turns and cost ~30 needless re-asks to avoid 2 wrong words
(scripts/_replay_rescue_rules.py), so those readings are kept.
"""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

_YES = frozenset({
    "हां", "हा", "जी", "हांजी", "जीहां", "ठीक", "बिल्कुल", "सही", "यस", "ओके",
    "yes", "haan", "han", "ji", "ok", "okay",
})
_NO = frozenset({"नहीं", "नही", "नहि", "ना", "नो", "मत", "no", "nahi", "nahin"})
# Sounds, not words. "हम" (we) is a word and is deliberately absent.
_FILLER = frozenset({
    "हम्म", "हम्मम", "हूं", "हुं", "हं", "अं", "उं", "आं", "ऊं", "उम्म", "ह", "अ",
    "आ", "ओ", "ए", "hmm", "hm", "um", "umm", "uh",
})
# Polarity is only compared on short answers: in a sentence a "नहीं" is
# usually about something else ("नहीं, ऊपर के कानून से संतुष्ट हैं हम").
_SHORT_ANSWER_WORDS = 3
# Indic scripts other than Devanagari: Gemini sometimes answers a Hindi turn
# in Gurmukhi ("ਮੇਰੀ ਰਾਏ ਜਾਣ"), which no matcher can read.
_OTHER_INDIC_SCRIPT = re.compile(r"[\u0980-\u0dff]")
_MAX_REPEATS = 2
_MAX_REPEAT_PHRASE_WORDS = 4


class Reading(NamedTuple):
    text: str
    engine: str   # "gemini", "chain", "both" or "none"
    verdict: str


def fold_word(word: str) -> str:
    word = word.lower().replace("\u093c", "").replace("\u0901", "\u0902")
    # Devanagari minus the dandas: vowel signs are not \w, "।" is punctuation.
    return re.sub(r"[^\w\u0900-\u0963\u0966-\u097f]", "", word)


def words(text: str) -> list:
    return [w for w in (fold_word(raw) for raw in str(text or "").split()) if w]


def collapse_repeats(text: str) -> str:
    """Cut a phrase repeated more than twice in a row down to two.

    gemini-2.5-flash loops on noisy audio: "नहीं" sixteen times (999 chars)
    and "फोन कर रहा है" five times on the 2026-10-13 gate. A caller saying
    "नहीं नहीं" keeps both.
    """

    raw = str(text or "").split()
    for size in range(1, _MAX_REPEAT_PHRASE_WORDS + 1):
        out, i = [], 0
        while i < len(raw):
            phrase = [fold_word(w) for w in raw[i:i + size]]
            if len(phrase) == size and any(phrase):
                end, repeats = i + size, 1
                while [fold_word(w) for w in raw[end:end + size]] == phrase:
                    end += size
                    repeats += 1
                if repeats > _MAX_REPEATS:
                    out.extend(raw[i:i + size * _MAX_REPEATS])
                    i = end
                    continue
            out.append(raw[i])
            i += 1
        raw = out
    return " ".join(raw)


def is_filler_only(text: str) -> bool:
    tokens = words(text)
    return bool(tokens) and all(token in _FILLER for token in tokens)


def polarity(text: str) -> str:
    tokens = set(words(text))
    if tokens & _NO:
        return "no"
    if tokens & _YES:
        return "yes"
    return ""


def needs_crosscheck(gemini: str) -> bool:
    """Whether any chain reading could change what reconcile_rescue keeps."""

    g = collapse_repeats(gemini)
    if not g:
        return False
    return bool(
        is_filler_only(g) or _OTHER_INDIC_SCRIPT.search(g) or polarity(g)
    )


def reconcile_rescue(gemini: Optional[str], chain: Optional[str]) -> Reading:
    """What the turn heard, given each engine's reading.

    None means the engine gave no answer in time (unreachable, failed or
    late); "" means it answered and heard no speech.
    """

    g = collapse_repeats(gemini) if gemini is not None else None
    c = collapse_repeats(chain) if chain is not None else None

    if g == "":
        # The chain on its own renders noise as words ("1.7", "100"), so an
        # audio model that heard nothing outranks it.
        return Reading("", "gemini", "gemini_silent")
    if g is None:
        if not c:
            return Reading("", "none", "empty")
        return Reading(c, "chain", "chain_only")
    if c is None:
        return Reading(g, "gemini", "gemini_only")
    if c == "":
        return Reading(g, "gemini", "gemini_over_silent_chain")
    if is_filler_only(g) and not is_filler_only(c):
        return Reading(c, "chain", "chain_words")
    if _OTHER_INDIC_SCRIPT.search(g) and not _OTHER_INDIC_SCRIPT.search(c):
        return Reading(c, "chain", "chain_script")
    g_pol, c_pol = polarity(g), polarity(c)
    if (
        g_pol and c_pol and g_pol != c_pol
        and min(len(words(g)), len(words(c))) <= _SHORT_ANSWER_WORDS
    ):
        return Reading("", "both", "polarity_conflict")
    return Reading(g, "both", "both")
