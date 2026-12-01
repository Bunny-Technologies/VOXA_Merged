from __future__ import annotations

from functools import lru_cache

import logging
import os
import re
from typing import Dict, Iterable, Optional


try:
    from .genai_client import make_gemini_client
except ImportError:  # loaded by file path outside the app package (tests)
    import sys as _sys

    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from genai_client import make_gemini_client  # type: ignore


logger = logging.getLogger(__name__)


SUPPORTED_LANGUAGES: Dict[str, str] = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "te-IN": "Telugu",
    "ta-IN": "Tamil",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
}


_LANGUAGE_ALIASES = {
    "en": "en-IN",
    "en-in": "en-IN",
    "english": "en-IN",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "hindi": "hi-IN",
    "te": "te-IN",
    "te-in": "te-IN",
    "telugu": "te-IN",
    "ta": "ta-IN",
    "ta-in": "ta-IN",
    "tamil": "ta-IN",
    "kn": "kn-IN",
    "kn-in": "kn-IN",
    "kannada": "kn-IN",
    "ml": "ml-IN",
    "ml-in": "ml-IN",
    "malayalam": "ml-IN",
}


_SCRIPT_PATTERNS = {
    "hi-IN": re.compile(r"[\u0900-\u097f]"),
    "te-IN": re.compile(r"[\u0c00-\u0c7f]"),
    "ta-IN": re.compile(r"[\u0b80-\u0bff]"),
    "kn-IN": re.compile(r"[\u0c80-\u0cff]"),
    "ml-IN": re.compile(r"[\u0d00-\u0d7f]"),
}


_ROMANIZED_MARKERS = {
    # Hindi speakers rarely produce a Devanagari-only turn on a phone call; they
    # mix English nouns into a Hindi frame ("plans product plan aur something").
    # The frame words below are what identifies such a turn as Hindi rather than
    # English, so the call is not mirrored to en-IN on the English nouns alone.
    # Single-word markers are matched whole-word, so two-letter particles are
    # deliberately excluded: they would collide with English words.
    "hi-IN": (
        "haan",
        "nahi",
        "nahin",
        "mujhe",
        "aap",
        "aapko",
        "kya",
        "baad mein",
        "boliye",
        "batayiye",
        "batao",
        "theek",
        "theek hai",
        "aur",
        "hai",
        "hain",
        "bhi",
        "abhi",
        "kar",
        "karo",
        "karna",
        "karenge",
        "chahiye",
        "kitna",
        "kitne",
        "kaise",
        "kyun",
        "kab",
        "kahan",
        "mera",
        "meri",
        "matlab",
        "lekin",
        "thoda",
        "accha",
        "samajh",
        "hoga",
        # 2026-09-01 wave: "Jab Budhi ke sath sath Hamesha" was tagged en-IN
        # by STT and flipped a Hindi call to English — none of its frame
        # words were in this list. Whole-word matched, so no EN collisions.
        "jab",
        "sath",
        "saath",
        "hamesha",
        "wala",
        "wali",
        "raha",
        "rahi",
        "rahe",
        "hua",
        "gaya",
        "gayi",
        "apna",
        "apni",
        "unka",
        "unki",
        "sabse",
        "bahut",
    ),
    "te-IN": (
        "avunu",
        "kaadu",
        "ledu",
        "nenu",
        "meeru",
        "naaku",
        "cheppandi",
        "tarvata",
    ),
    "ta-IN": (
        "aamam",
        "illai",
        "enakku",
        "neenga",
        "sollunga",
        "piragu",
    ),
    "kn-IN": (
        "haudu",
        "illa",
        "nanage",
        "neevu",
        "heli",
        "nantara",
    ),
    "ml-IN": (
        "athe",
        "alla",
        "enikku",
        "ningal",
        "parayoo",
        "pinne",
    ),
}


_LANGUAGE_SWITCH_MARKERS = {
    "en-IN": (
        "speak english",
        "speak in english",
        "please speak in english",
        "english please",
        "continue in english",
        "tell me in english",
        "reply in english",
        "answer in english",
        "can you speak english",
        "can you speak to me in english",
        "talk to me in english",
        "switch to english",
        "change to english",
        "english mein bolo",
        "इंग्लिश में बोलो",
        "अंग्रेजी में बोलो",
        "इंग्लिश में बात करो",
        "स्पीक इन इंग्लिश",
        "प्लीज स्पीक इन इंग्लिश",
        "इंग्लिश प्लीज",
    ),
    "hi-IN": (
        "speak hindi",
        "hindi please",
        "continue in hindi",
        "hindi mein bolo",
        "हिंदी में बोलो",
        "can you speak hindi",
        "can you speak to me in hindi",
        "talk to me in hindi",
        "reply in hindi",
        "answer in hindi",
        "hindi mein baat karo",
    ),
    "te-IN": (
        "speak telugu",
        "telugu please",
        "telugu lo matladandi",
        "తెలుగులో మాట్లాడండి",
    ),
    "ta-IN": (
        "speak tamil",
        "tamil please",
        "tamil la pesunga",
        "தமிழில் பேசுங்கள்",
    ),
    "kn-IN": (
        "speak kannada",
        "kannada please",
        "kannadadalli matadi",
        "ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ",
    ),
    "ml-IN": (
        "speak malayalam",
        "malayalam please",
        "malayalathil samsarikkuka",
        "മലയാളത്തിൽ സംസാരിക്കുക",
    ),
}


def normalize_language(
    language: str = "en-IN",
    fallback: str = "en-IN",
) -> str:
    """Normalize a language name or short code to a supported code."""

    fallback_value = str(fallback or "en-IN").strip().replace("_", "-")
    fallback_code = _LANGUAGE_ALIASES.get(
        fallback_value.lower(),
        fallback_value,
    )

    if fallback_code not in SUPPORTED_LANGUAGES:
        fallback_code = "en-IN"

    value = str(language or "").strip().replace("_", "-")

    if not value:
        return fallback_code

    for code in SUPPORTED_LANGUAGES:
        if value.lower() == code.lower():
            return code

    alias = _LANGUAGE_ALIASES.get(value.lower())
    if alias:
        return alias

    short_code = value.split("-", 1)[0].lower()
    return _LANGUAGE_ALIASES.get(short_code, fallback_code)


def language_name(language: str = "en-IN") -> str:
    return SUPPORTED_LANGUAGES[normalize_language(language)]


def _contains_marker(text: str, marker: str) -> bool:
    value = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    phrase = re.sub(r"\s+", " ", str(marker or "").lower()).strip()

    if not phrase:
        return False

    if " " in phrase or any(ord(char) > 127 for char in phrase):
        return phrase in value

    words = re.sub(r"[^a-z0-9\s'-]+", " ", value).split()
    return phrase in words


def detect_requested_language(text: str) -> Optional[str]:
    """Detect explicit language-change instructions from customer text."""

    for language, markers in _LANGUAGE_SWITCH_MARKERS.items():
        if any(_contains_marker(text, marker) for marker in markers):
            return language

    return None


_DEVANAGARI_ENGLISH_TOKENS = {
    "येस", "यस", "येह", "या",
    "टेल", "मी",
    "यू", "कैन", "स्पीक",
    "प्लीज", "ओके",
    "गो", "अहेड",
    "कंटिन्यू",
    "हेलो", "हाय",
    "इंग्लिश",
}


def _is_devanagari_transliterated_english(text: str) -> bool:
    """True when STT wrote a short English utterance in Devanagari."""
    tokens = re.findall(r"[\u0900-\u097f]+", str(text or ""))

    if not tokens or len(tokens) > 10:
        return False

    return all(
        token in _DEVANAGARI_ENGLISH_TOKENS
        for token in tokens
    )


def detect_language_from_text(
    text: str,
    fallback: str = "en-IN",
) -> str:
    """Detect the likely customer language without external AI services."""

    value = str(text or "").strip()
    fallback_code = normalize_language(fallback)

    if not value:
        return fallback_code

    requested_language = detect_requested_language(value)
    if requested_language:
        return requested_language

    # Streaming STT sometimes writes spoken English phonetically
    # using Devanagari, for example "येस टेल मी".
    # Do not treat those utterances as genuine Hindi.
    if _is_devanagari_transliterated_english(value):
        return "en-IN"

    script_counts = {
        language: len(pattern.findall(value))
        for language, pattern in _SCRIPT_PATTERNS.items()
    }

    script_language, script_count = max(
        script_counts.items(),
        key=lambda item: item[1],
    )

    latin_count = len(re.findall(r"[A-Za-z]", value))

    if script_count > 0 and (
        latin_count == 0
        or script_count >= max(2, int(latin_count * 0.35))
    ):
        return script_language

    roman_scores = {
        language: sum(
            1
            for marker in markers
            if _contains_marker(value, marker)
        )
        for language, markers in _ROMANIZED_MARKERS.items()
    }

    roman_language, roman_score = max(
        roman_scores.items(),
        key=lambda item: item[1],
    )

    if roman_score > 0:
        return roman_language

    # If there is no Indic-language evidence and the customer spoke a
    # meaningful Latin-script sentence, treat it as English. Short neutral
    # responses are left to the current-language/fallback logic.
    latin_words = re.findall(
        r"[A-Za-z]+(?:'[A-Za-z]+)?",
        value,
    )

    if len(latin_words) >= 3:
        return "en-IN"

    return fallback_code


# Latin words needed before an STT "en-IN" tag alone may flip the call on a
# single turn. Hindi speakers code-switch with short stock English phrases
# ("OK I will do", "no problem"), which is evidence of code-switching rather
# than of a language preference. Measured on a UAT call: a 4-word phrase flipped
# a confidently-Hindi call to en-IN, and 6 of the 8 following turns were dropped
# or garbled, because hi-IN primary reads this caller population's Hinglish
# better than en-IN primary does. Shorter English must instead win the
# call-level debounce (LIVE_LANGUAGE_SWITCH_MIN_TURNS), so a caller who really
# continues in English is still mirrored, one turn later.
_EN_SWITCH_CONFIDENT_WORDS = 6


def decide_language_mirror(
    customer_text: str,
    current_language: str,
    stt_language_code: str = "",
) -> Dict[str, object]:
    """Combine STT language, script, and Hinglish evidence for EN/HI calls."""

    text = str(customer_text or "").strip()
    current = normalize_language(current_language)
    requested = detect_requested_language(text)
    if requested in {"en-IN", "hi-IN"}:
        return {
            "language": requested,
            "switch_signal": requested != current,
            "high_confidence": True,
            "reason": "explicit",
        }

    # Everything below is English/Hindi evidence: Devanagari script, romanized
    # Hindi markers, and Latin word counts. On a call running in a third
    # language those signals are not merely weaker, they are wrong. On the
    # 2026-08-31 ECI call a te-IN-pinned recognizer emitted the Devanagari
    # string 'आप मतलब अच्छा सारे।'; the "script" rule read that as confident
    # Hindi, flipped the session on one turn, and the call could never return
    # because no rule here can detect Telugu at all. So a non-EN/HI call holds
    # its language, and an explicit spoken request (handled above) is the only
    # way to change it.
    current_base = current.split("-", 1)[0]
    if current_base not in {"en", "hi"}:
        return {
            "language": current,
            "switch_signal": False,
            "high_confidence": False,
            "reason": "hold_non_bilingual",
        }

    # Tokenize on whitespace/punctuation instead of \w runs: \w excludes
    # combining marks, so a Devanagari word like "हेलो" split into fragments
    # and single-word Indic turns never hit the filler hold below. That let
    # repeated "हेलो" turns fall through to the text detector, which reads
    # transliterated "hello" as English and flipped Hindi calls to English.
    words = [
        w for w in re.split(
            r"[\s\u0964\u0965.,!?;:\"()\[\]{}\-–—…|/\\]+", text.lower()
        ) if w
    ]
    normalized_words = " ".join(words)
    neutral_fillers = {
        "yes", "yeah", "no", "okay", "ok", "sure", "hmm",
        "haan", "han", "nahi", "nahin", "ji",
        "हाँ", "हां", "नहीं", "जी", "हम्म",
        # "Hello" in any script is a channel check, not language evidence.
        "hello", "helo", "hallo", "hullo", "hey", "hi",
        "हेलो", "हैलो", "हलो", "हेल्लो", "हैल्लो",
        "hello hello", "हेलो हेलो", "हैलो हैलो",
    }
    # all(): "Han ji han ji han ji." (LOCAL-46f0e48996f6, 2026-09-10) is
    # six Latin words, so the single-word and exact-pair checks both missed
    # it, STT tagged it en-IN, and the call mirrored to English on pure
    # filler -- the next bot line went out in English mid-Hindi-survey. A
    # reply built ONLY of filler words is a filler however often it repeats.
    if (
        len(words) <= 1
        or normalized_words in neutral_fillers
        or all(w in neutral_fillers for w in words)
    ):
        return {
            "language": current,
            "switch_signal": False,
            "high_confidence": False,
            "reason": "hold_filler",
        }

    devanagari = re.findall(r"[\u0900-\u097f]", text)
    if devanagari and not _is_devanagari_transliterated_english(text):
        detected = "hi-IN"
        return {
            "language": detected,
            "switch_signal": detected != current,
            "high_confidence": len(devanagari) >= 2,
            "reason": "script",
        }

    hindi_markers = sum(
        1
        for marker in _ROMANIZED_MARKERS["hi-IN"]
        if _contains_marker(text, marker)
    )
    if hindi_markers >= 2 or (hindi_markers == 1 and len(words) >= 4):
        detected = "hi-IN"
        return {
            "language": detected,
            "switch_signal": detected != current,
            "high_confidence": True,
            "reason": "hinglish",
        }

    stt_language = normalize_language(stt_language_code, fallback=current)
    latin_words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    if stt_language == "en-IN" and len(latin_words) >= 3:
        return {
            "language": "en-IN",
            "switch_signal": current != "en-IN",
            # A stray Hindi word means the caller is code-switching, not
            # speaking English, however the recognizer tagged the turn.
            "high_confidence": (
                len(latin_words) >= _EN_SWITCH_CONFIDENT_WORDS
                and hindi_markers == 0
            ),
            "reason": "stt_code",
        }
    if stt_language == "hi-IN" and hindi_markers:
        return {
            "language": "hi-IN",
            "switch_signal": current != "hi-IN",
            "high_confidence": len(words) >= 3,
            "reason": "stt_code",
        }

    detected = detect_language_from_text(text, fallback=current)
    # A switch to English needs actual English words on the wire. The text
    # detector transliterates Devanagari, so loanwords ("हेलो", "ओके") read
    # as English without a single Latin character being spoken.
    if (
        detected == "en-IN"
        and current != "en-IN"
        and len(latin_words) < 2
    ):
        return {
            "language": current,
            "switch_signal": False,
            "high_confidence": False,
            "reason": "hold_no_latin",
        }
    return {
        "language": detected,
        "switch_signal": detected != current,
        "high_confidence": False,
        "reason": "text" if detected != current else "hold",
    }


def resolve_reply_language(
    customer_text: str = "",
    requested_language: str = "en-IN",
    campaign_default: str = "en-IN",
    supported_languages: Optional[Iterable[str]] = None,
) -> str:
    """Resolve the language that should be kept on the call session."""

    base_language = normalize_language(
        requested_language,
        fallback=campaign_default,
    )

    resolved_language = detect_language_from_text(
        customer_text,
        fallback=base_language,
    )

    if supported_languages is None:
        return resolved_language

    supported = {
        normalize_language(language)
        for language in supported_languages
        if str(language or "").strip()
    }

    if not supported or resolved_language in supported:
        return resolved_language

    if base_language in supported:
        return base_language

    default_language = normalize_language(campaign_default)
    if default_language in supported:
        return default_language

    return sorted(supported)[0]


def apply_language_hysteresis(
    current_language: str,
    detected_language: str,
    switch_signal: bool,
    pending_language: str = "",
    pending_turns: int = 0,
    min_turns: int = 1,
) -> Dict[str, object]:
    """Debounce automatic language switches across turns.

    ``switch_signal`` is the per-turn decision (already guarded for neutral
    fillers and Devanagari-written English) that the caller now speaks
    ``detected_language`` rather than ``current_language``. A single noisy
    turn should not flip the whole call, so the same target must win
    ``min_turns`` consecutive turns before the session actually switches.
    ``min_turns=1`` keeps the previous switch-on-first-signal behaviour.
    """

    current = normalize_language(current_language)
    detected = normalize_language(detected_language, fallback=current)
    threshold = max(1, int(min_turns or 1))

    if not switch_signal or detected == current:
        return {
            "language": current,
            "pending_language": "",
            "pending_turns": 0,
            "switched": False,
        }

    pending = str(pending_language or "").strip()

    if pending and detected == normalize_language(pending):
        turns = int(pending_turns or 0) + 1
    else:
        turns = 1

    if turns >= threshold:
        return {
            "language": detected,
            "pending_language": "",
            "pending_turns": 0,
            "switched": True,
        }

    return {
        "language": current,
        "pending_language": detected,
        "pending_turns": turns,
        "switched": False,
    }


@lru_cache(maxsize=1)
def _get_translation_client():
    return make_gemini_client()


@lru_cache(maxsize=512)
def translate_text(
    text: str,
    target_language: str = "en-IN",
    source_language: Optional[str] = None,
) -> str:
    """
    Translate approved dialogue without adding or changing facts.
    Repeated translations are returned from the local cache.
    """

    original_text = str(
        text or ""
    ).strip()

    if not original_text:
        return ""

    target_code = normalize_language(
        target_language
    )

    source_code = (
        normalize_language(
            source_language
        )
        if source_language
        else detect_language_from_text(
            original_text,
            fallback="en-IN",
        )
    )

    if source_code == target_code:
        return original_text

    client = _get_translation_client()

    if client is None:
        logger.warning(
            "Gemini translation unavailable: "
            "source=%s target=%s",
            source_code,
            target_code,
        )
        return original_text

    target_name = SUPPORTED_LANGUAGES.get(
        target_code,
        "English",
    )

    prompt = f"""
Translate the following approved voice-bot sentence into {target_name}
for a natural Indian telephone conversation.

Rules:
- Return only the translated sentence.
- Preserve names, numbers, dates, amounts, product names and placeholders.
- Do not add, remove, explain or change any campaign fact.
- Keep the sentence concise and conversational.

Sentence:
{original_text}
""".strip()

    try:
        response = client.models.generate_content(
            model=os.getenv(
                "GEMINI_MODEL",
                "gemini-3.7-flash",
            ),
            contents=prompt,
            config={
                "temperature": 0.0,
            },
        )

        translated = str(
            getattr(
                response,
                "text",
                "",
            )
            or ""
        ).strip().strip('"')

        return (
            translated
            or original_text
        )

    except Exception as exc:
        logger.warning(
            "Gemini translation failed: "
            "source=%s target=%s error=%r",
            source_code,
            target_code,
            exc,
        )

        return original_text
