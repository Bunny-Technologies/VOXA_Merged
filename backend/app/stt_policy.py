"""Speech-to-Text model and transcript policy for live phone calls."""

from __future__ import annotations

import os
import re
from typing import Iterable, Sequence


DEFAULT_AUTO_LANGUAGE_MODELS = ("chirp_2", "chirp_3")
DEFAULT_TRUSTED_LANGUAGES = ("en", "hi")

# Languages the platform can run a full call in (STT pinning + native-script
# tokenization). The trusted-language gate additionally admits the session
# language at the call sites, so a Telugu campaign trusts "te" without
# loosening the default en/hi gate on Hindi campaigns.
PLATFORM_LANGUAGES = ("en-IN", "hi-IN", "te-IN", "ta-IN", "kn-IN", "ml-IN")

# Google STT V2 accepts more than one entry in language_codes ONLY in these
# locations. A regional recognizer rejects the whole request with "Multiple
# language recognition is only available in the following locations: eu,
# global, us" -- not a degraded result, a 400. Verified on the 2026-08-31 ECI
# call: every chirp_2@asia-southeast1 turn failed this way and fell through to
# the fallback model, and Hindi calls had been paying the same cost unnoticed
# since language pinning replaced open-set "auto" (one code, always legal).
MULTI_LANGUAGE_LOCATIONS = ("eu", "global", "us")


def location_supports_multiple_languages(location: str) -> bool:
    """Whether this recognizer location accepts a language pair."""

    return str(location or "").strip().lower() in MULTI_LANGUAGE_LOCATIONS


# Recognizer preferences for languages the env-configured default mis-serves,
# proven on the 2026-08-31 ECI Telugu call recordings (three real calls
# replayed offline against six model/location candidates):
#
#   * chirp_2 (asia-southeast1 AND us-central1) transcribed Telugu telephone
#     speech as Devanagari garble -- "మాట్లాడొచ్చు సరే" came back as
#     "आप मतलब अच्छा करें", which is the exact string that flipped a live
#     session to Hindi. It also emits no interim results and delivers its
#     final ~1.5s after audio ends, so the streaming grace expired and every
#     turn paid the batch rescue.
#   * latest_short/latest_long at global stream interim results, return the
#     final ~0.3s after speech ends, and heard the same audio correctly.
#   * chirp_3 at us was the most accurate overall (every caller utterance
#     right, including ones latest_long missed) but streams like chirp_2:
#     no interims, slow finals. Best for the buffered batch rescue.
#
# Streaming and batch orders therefore differ on purpose.
LANGUAGE_STT_PREFERENCES: dict[str, dict[str, tuple[tuple[str, str], ...]]] = {
    "te": {
        "streaming": (
            ("latest_short", "global"),
            ("latest_long", "global"),
            ("chirp_3", "us"),
        ),
        "batch": (
            ("chirp_3", "us"),
            ("latest_long", "global"),
            ("latest_short", "global"),
        ),
    },
    # Proven on 2026-09-01 PM-KISAN Hindi recordings (6 slices, 5 candidates):
    # chirp_2@asia-southeast1 streams 1 interim with the first result at
    # ~3.9s, past the utterance grace, so EVERY Hindi turn logged
    # EMPTY_STT_RECOVERED and paid a duplicated batch rescue (~1s extra
    # latency, STT billed twice). latest_long@global streamed 107-110
    # interims with the first at ~0.3-0.9s and the best fast-model accuracy
    # (caught a leading "हेलो" the others missed; latest_short misheard
    # "स्वचालित" as "140"). Both accept the [hi-IN, en-IN] pair and
    # punctuation at global. For the buffered batch rescue chirp_2 stays
    # first: 1.2s/slice, no misses; chirp_3@us was most accurate but
    # averaged 8.5s and returned a 504.
    #
    # Re-measured 2026-09-19 on LOCAL-5b9feb0dbbc5's 12 captured buffers (a
    # genuinely noisy caller line where streaming came back empty on 7 of 12
    # turns; scripts/_batch_ab_5b9f.py reproduces). The order below held up
    # at every position: latest_long@global returned NOTHING on the same 7
    # buffers in batch too -- the empties are a property of the model on
    # marginal audio, not of the streaming plumbing -- and chirp_3@eu was
    # 2.3x slower than chirp_2 (3.4s vs 1.5s mean) AND less accurate on
    # noise ("film" and "1.7" for buffers chirp_2 heard as "जी..." and
    # "हां।"; "असंतोष" where chirp_2 heard the survey answer "असंतुष्ट").
    #
    # Re-measured 2026-10-10 (scripts/stt_bench.py, gstream engines at
    # real-time pace). Lalit's LOCAL-ec676127ba21, 21 scored turns:
    # latest_long streaming 10/21 with 7 empty turns, chirp_3@eu streaming
    # 16/21 with none, chirp_2 batch 14/21 at up to 6.5s. On 5b9f again
    # latest_long was empty on 7 of 12 while chirp_3 returned text on all 12
    # (three of them noise read as "film", "1.7", "Okay." -- unmatched, so
    # the caller hears the options again rather than "I could not hear").
    # chirp_3 finalizes ~1.0s after audio ends with no interims, which the
    # turn path accounts for (STT_FINAL_ONLY_MODELS in app/main.py).
    # chirp_3 is not served for hi-IN in asia-south1 (403).
    # Rollback without a deploy: VOXA_STT_HI_STREAMING=latest_long@global,
    # latest_short@global and VOXA_STT_HI_BATCH=chirp_2@asia-southeast1,
    # latest_long@global.
    "hi": {
        "streaming": (
            ("chirp_3", "eu"),
        ),
        "batch": (
            ("chirp_3", "eu"),
            ("chirp_3", "us"),
        ),
    },
}


def _parse_targets(raw: str) -> tuple[tuple[str, str], ...]:
    targets = []
    for item in str(raw or "").split(","):
        model, _, location = item.strip().partition("@")
        if model.strip() and location.strip():
            targets.append((model.strip(), location.strip()))
    return tuple(targets)


for _mode, _env_name in (
    ("streaming", "VOXA_STT_HI_STREAMING"),
    ("batch", "VOXA_STT_HI_BATCH"),
):
    _override = _parse_targets(os.getenv(_env_name, ""))
    if _override:
        LANGUAGE_STT_PREFERENCES["hi"][_mode] = _override


def language_stt_preferences(
    language: str,
    mode: str = "batch",
) -> tuple[tuple[str, str], ...]:
    """Proven (model, location) order for this language, if one exists."""

    prefs = LANGUAGE_STT_PREFERENCES.get(base_language(language))
    if not prefs:
        return ()
    return prefs.get(mode) or prefs.get("batch") or ()


def punctuation_supported(model: str, language: str) -> bool:
    """Whether the recognizer accepts enable_automatic_punctuation.

    latest_short/latest_long reject the whole request with 400 "Recognizer
    does not support feature: automatic_punctuation" for Telugu, so the
    feature must be dropped rather than the model.
    """

    normalized = str(model or "").strip().lower()
    if not normalized.startswith("latest"):
        return True
    return base_language(language) in ("en", "hi")


def stt_candidates(
    primary_model: str,
    primary_location: str,
    fallback_model: str,
    fallback_location: str,
    language: str = "",
    mode: str = "batch",
) -> list[tuple[str, str]]:
    """Ordered (model, location) recognizers to try for one utterance.

    A language with proven preferences (see LANGUAGE_STT_PREFERENCES) gets
    them first: the env-configured primary demonstrably mishears Telugu, so
    trying it first is not a fast path, it is the bug. The env chain still
    follows as a safety net.

    Otherwise the regional primary is the fastest and is tried first. The
    same model at a multi-language location comes next, because a location
    limitation must not cost us the better model: telephony_short has no
    Telugu at all, so dropping straight to the fallback made a Telugu call
    deaf. The narrow fallback is last, before V1.
    """

    ordered = list(language_stt_preferences(language, mode))
    ordered.append((primary_model, primary_location))
    # The chirp family is regional-only: "The model 'chirp_2' does not
    # exist in the location named 'global'" (400 observed live on the
    # 2026-09-01 100-call batch, one wasted RPC per fresh container).
    if not str(primary_model or "").strip().lower().startswith("chirp"):
        ordered.append((primary_model, "global"))
    ordered.append((fallback_model, fallback_location))
    unique: list[tuple[str, str]] = []
    for item in ordered:
        if item[0] and item[1] and item not in unique:
            unique.append(item)
    return unique

# Open-set language detection is off by default; see language_codes_for.
OPEN_SET_AUTO_ENABLED = (
    os.getenv("VOXA_STT_OPEN_SET_AUTO", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)

# Base languages that take the session code ALONE, with no English partner.
#
# The pair [hi-IN, en-IN] does not merely widen what can be understood: it
# lets the recognizer decide a Hindi utterance was English and hand back
# romanized Hindi, and romanized Hindi collides with the phrase banks.
# Lalit, LOCAL-0be6452165ba, 2026-09-18: "कौन हो?" -- the caller asking who
# was calling -- came back as en-IN "Kanoon", an exact hit for the
# law-and-order bucket, and was stored as his biggest local issue in 132ms.
# The same call pair produced "madam" for "हां जी मैडम, हो रही है" and
# "Maharaj Ji ko" for "महाराज जी को" (LOCAL-db563843960b, 2026-09-17).
#
# Cost of pinning: a caller who answers a Hindi campaign in English is
# transcribed worse, and because detected_language can no longer come back
# en-IN, decide_language_mirror will not switch a pinned call to English
# mid-survey. That was the explicit trade (2026-09-19) -- the mid-call flip
# was itself doing damage on these calls.
#
# Rollback: VOXA_STT_PIN_LANGUAGES="" restores the bilingual pair.
PINNED_SINGLE_LANGUAGES = {
    value.strip().lower()
    for value in os.getenv("VOXA_STT_PIN_LANGUAGES", "hi").split(",")
    if value.strip()
}

# These replies are complete answers despite being a single token. They must
# bypass the general short-fragment guard because callers naturally answer an
# identity or permission question with only "yes", "hmm", "haan", or "ji".
_SHORT_ACKNOWLEDGEMENTS = {
    "yes",
    "yeah",
    "yea",
    "yep",
    "yup",
    "ya",
    "yah",
    "yas",
    "ok",
    "okay",
    "sure",
    "correct",
    "right",
    "no",
    "nope",
    "nah",
    "na",
    "nahi",
    "nahin",
    "hmm",
    "hm",
    "hmmm",
    "mhm",
    "mm hmm",
    "uh huh",
    "uh-huh",
    "haan",
    "han",
    "haa",
    "ji",
    "हाँ",
    "हां",
    "जी",
    "नहीं",
    "नही",
    "ना",
    "यस",
    "येस",
    "हम्म",
    # Telugu one-word answers (ECI Telugu campaign).
    "అవును",
    "అవునండి",
    "కాదు",
    "కాదండి",
    "లేదు",
    "సరే",
    "వద్దు",
    "హా",
}


def base_language(language_code: str) -> str:
    """Return a normalized base language (``en-IN`` -> ``en``)."""

    return str(language_code or "").strip().lower().split("-", 1)[0]


def is_trusted_language(
    language_code: str,
    trusted_languages: Iterable[str] = DEFAULT_TRUSTED_LANGUAGES,
) -> bool:
    """Whether provider language detection is safe for this campaign."""

    detected = base_language(language_code)
    if not detected:
        return True
    trusted = {base_language(code) for code in trusted_languages if code}
    return detected in trusted


def language_codes_for(
    model: str,
    session_language: str,
    auto_language_models: Iterable[str] = DEFAULT_AUTO_LANGUAGE_MODELS,
    allow_open_set: bool | None = None,
    location: str = "",
) -> list[str]:
    """Choose open-set auto detection or an explicit bilingual pair.

    Open-set detection is only used when the caller's language is genuinely
    unknown. Asking for it on a call whose language we already know from the
    SIP header makes the recognizer worse, not better: across the 2026-08-29
    PM-KISAN batch it reported ``en`` on 20 Hindi turns and even ``es`` and
    ``mk`` once each. English detections produced fluent English
    hallucinations from Hindi audio ("I'm going to go ahead and put this in
    the middle"), and the Spanish and Macedonian turns were discarded outright
    by ``is_trusted_language``. Seven of eight callers never got past the
    greeting.

    ``location`` is honoured because a regional recognizer cannot take a
    language pair at all; there the session language alone is requested, which
    is the code that actually matters. An empty ``location`` means "unknown",
    and the pair is returned as before.

    Set ``VOXA_STT_OPEN_SET_AUTO=true`` to restore the old behaviour.
    """

    normalized_model = str(model or "").strip()
    auto_models = {str(item or "").strip() for item in auto_language_models}
    known_language = bool(base_language(session_language))

    if allow_open_set is None:
        allow_open_set = OPEN_SET_AUTO_ENABLED

    if normalized_model in auto_models and (
        allow_open_set or not known_language
    ):
        return ["auto"]

    # Pin the recognizer to the session language plus English. Before
    # PLATFORM_LANGUAGES this collapsed every non-Hindi session to en-IN,
    # which would have made a Telugu campaign transcribe Telugu speech as
    # English garble.
    session_base = base_language(session_language)
    primary = next(
        (
            code
            for code in PLATFORM_LANGUAGES
            if base_language(code) == session_base
        ),
        "en-IN",
    )
    # A non-en/hi session pins the single session code even where a pair is
    # legal. Adding en-IN changes the output script, not just the language:
    # chirp_3@us with [te-IN, en-IN] returned romanized "Matladachu, sare."
    # for audio it transcribes as "మాట్లాడొచ్చు సరే." when asked for te-IN
    # alone, and romanized Telugu matches none of the campaign's intent
    # terms. latest_* models reject the pair outright.
    if session_base not in ("en", "hi"):
        return [primary]
    # Same reasoning as the non-en/hi case above, reached for a different
    # reason: the partner language changes the SCRIPT the recognizer writes
    # in, and romanized Hindi matches campaign phrase banks it should not.
    if session_base in PINNED_SINGLE_LANGUAGES:
        return [primary]
    secondary = "en-IN" if primary != "en-IN" else "hi-IN"
    if location and not location_supports_multiple_languages(location):
        return [primary]
    return [primary, secondary]


def normalized_words(text: str) -> list[str]:
    """Tokenize Latin and Indic-script words without losing short replies.

    Covers Devanagari, Telugu, Tamil, Kannada and Malayalam blocks: before
    this, Telugu transcripts tokenized to zero words and every one was
    rejected as unclear.
    """

    return re.findall(
        r"[a-z0-9]+|[\u0900-\u097f]+|[\u0b80-\u0bff]+|"
        r"[\u0c00-\u0c7f]+|[\u0c80-\u0cff]+|[\u0d00-\u0d7f]+",
        str(text or "").lower(),
    )


def is_short_acknowledgement(text: str) -> bool:
    """True for a complete one-word acknowledgement such as yes/hmm/haan."""

    value = re.sub(r"\s+", " ", str(text or "").strip().lower())
    value = value.strip(".,!?।॥ ")
    return value in _SHORT_ACKNOWLEDGEMENTS


# A single token this long is a word, not a stray syllable of noise. Survey
# answers are routinely one word -- a district name, "पोर्टल", "आसान" -- and
# the two-token minimum was discarding them: they failed as "unclear", forced
# a replay, and were dropped again if the replay was also one word. In the
# 2026-08-29 batch 9 of 31 replays carried good Hindi that had been rejected
# this way, and 30% of turns ended as empty_stt.
MIN_SINGLE_TOKEN_CHARS = 3


def single_token_is_word(transcript: str) -> bool:
    """True when a one-word transcript looks like a real word, not garble."""

    words = normalized_words(transcript)
    if len(words) != 1:
        return False
    return len(words[0]) >= MIN_SINGLE_TOKEN_CHARS


def transcript_is_clear(
    transcript: str,
    detected_language: str,
    trusted_languages: Sequence[str] = DEFAULT_TRUSTED_LANGUAGES,
    minimum_tokens: int = 2,
) -> bool:
    """Reject garble while preserving valid one-word call responses."""

    if not str(transcript or "").strip():
        return False
    if not is_trusted_language(detected_language, trusted_languages):
        return False
    if is_short_acknowledgement(transcript):
        return True
    # A one-word answer from a trusted language is data, not garble.
    if single_token_is_word(transcript):
        return True
    return len(normalized_words(transcript)) >= max(1, int(minimum_tokens))
