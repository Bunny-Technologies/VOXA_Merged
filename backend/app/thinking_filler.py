"""Short "one moment" audio for turns that must wait on the model.

A grounded answer needs a live model call that can run for seconds. Instead of
leaving the caller in silence, the bot plays a brief holding line with a faint
typing bed under it, the way a human agent sounds while still on the line.

Each clip is synthesized once per language and situation and cached as PCM, so
using it costs no synthesis time on the turn itself. Synthesis is injected by
the caller to keep this module free of any dependency on the request layer.
"""

from __future__ import annotations

import random
import threading
from array import array
from typing import Callable, Dict, Tuple

from .prerecorded_audio import wav_to_pcm


# Holding lines must never imply a campaign fact, and must never claim to be
# doing something the bot is not. "Let me check that" and "अभी चेक करती हूँ।"
# describe a record lookup; the client heard the latter immediately after
# giving his name on INDO_GYSER_INSTALLATION (2026-09-08) and asked what the
# bot was checking. Nothing: it was waiting for the model.
#
# Which line plays is decided by the situation, not by a rotating counter. A
# turn goes slow for one of two reasons, and the honest wording differs:
#
#   ANSWERING  the caller asked something and the bot is composing a grounded
#              answer, so saying it is about to answer is true and natural.
#   HOLDING    anything else -- the bot simply is not ready yet, and a plain
#              hold is the only thing that is true.
#
# Two lines per situation so consecutive slow turns of the same kind do not
# repeat verbatim; the situation picks the bucket and the counter only varies
# the wording inside it.
#
# The Hindi lines are deliberately gender-neutral. Voice gender is chosen at
# campaign creation, and the previous lines ("करती हूँ", "देख रही हूँ") made a
# male-voiced bot refer to itself as female.
#
# Kept to a few words on purpose. The answer waits for the line to finish
# rather than cut it mid-word, so every extra syllable is added to a turn that
# was already slow. Measured: these render at roughly 1.0-1.5s.
ANSWERING = "answering"
HOLDING = "holding"
# Second line for a turn still unresolved seconds after the first. One "एक
# क्षण" followed by silence is what callers heard during the 2026-10-08
# Gemini stalls; asking them to stay on the line is true however long the
# wait turns out to be.
STILL_HOLDING = "still_holding"

FILLER_LINES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "en-IN": {
        ANSWERING: (
            "Let me tell you.",
            "I will explain that.",
        ),
        HOLDING: (
            "One moment please.",
            "Just a second.",
        ),
        STILL_HOLDING: (
            "Please hold the line.",
            "Just a moment more.",
        ),
    },
    "hi-IN": {
        ANSWERING: (
            "जी, अभी बताते हैं।",
            "अभी जानकारी देते हैं।",
        ),
        HOLDING: (
            "एक पल दीजिए।",
            "जी, एक क्षण।",
        ),
        STILL_HOLDING: (
            "कृपया लाइन पर रहिए।",
            "बस एक पल और।",
        ),
    },
}

_FALLBACK_LANGUAGE = "en-IN"
_FALLBACK_SITUATION = HOLDING

# Keystroke bed shape. Gaps are irregular so it reads as typing rather than a
# metronome, and each strike is a short decaying transient rather than a tone.
_KEYSTROKE_MIN_GAP_MS = 90
_KEYSTROKE_MAX_GAP_MS = 190
_KEYSTROKE_BODY_MS = 9
_KEYSTROKE_DECAY_EXPONENT = 3.0

# Peak of the bed relative to full scale (~-26 dB). Loud enough to register as
# typing under speech on a narrowband phone leg, quiet enough not to be heard as
# line noise. Raise only with call evidence.
_BED_PEAK_RATIO = 0.05

# Typing continues briefly after the line ends, which sounds natural and buys a
# little extra cover while the model is still generating.
_BED_TAIL_MS = 250

# Fixed seed so a rebuilt clip is byte-identical to the reviewed one.
_BED_SEED = 20260819

_INT16_MAX = 32767
_INT16_MIN = -32768

_cache: Dict[Tuple[str, int], bytes] = {}
_cache_lock = threading.RLock()


def filler_language(language: str) -> str:
    value = str(language or "").strip()
    return value if value in FILLER_LINES else _FALLBACK_LANGUAGE


def filler_situation(
    caller_asked_question: bool,
    on_opening_turn: bool = False,
) -> str:
    """Which holding line is true for this turn.

    The opening turn is held to the plain wording whatever the caller said.
    All the bot has done is ask whether it is speaking to the right person,
    so a slow turn there is the bot not being ready, not the bot composing
    an answer. On 2026-09-09 a caller replied "Yes, can you?" to that
    question, heard "I will explain that.", and was then simply asked the
    same question again -- nothing was ever explained. Promising an answer
    the turn does not deliver is worse than saying nothing.
    """

    if caller_asked_question and not on_opening_turn:
        return ANSWERING
    return HOLDING


def _resolve_situation(language: str, situation: str) -> str:
    value = str(situation or "").strip()
    return (
        value
        if value in FILLER_LINES[filler_language(language)]
        else _FALLBACK_SITUATION
    )


def filler_line(language: str, situation: str, variant: int) -> str:
    resolved = filler_language(language)
    lines = FILLER_LINES[resolved][_resolve_situation(resolved, situation)]
    return lines[variant % len(lines)]


def _typing_bed(total_samples: int, sample_rate_hz: int) -> array:
    bed = array("h", bytes(2 * total_samples))
    if total_samples <= 0:
        return bed

    rng = random.Random(_BED_SEED)
    peak = int(_INT16_MAX * _BED_PEAK_RATIO)
    body_samples = max(1, int(sample_rate_hz * _KEYSTROKE_BODY_MS / 1000))
    position = 0

    while position < total_samples:
        gap_ms = rng.randint(_KEYSTROKE_MIN_GAP_MS, _KEYSTROKE_MAX_GAP_MS)
        position += max(1, int(sample_rate_hz * gap_ms / 1000))

        for offset in range(body_samples):
            index = position + offset
            if index >= total_samples:
                break
            decay = (1.0 - offset / body_samples) ** _KEYSTROKE_DECAY_EXPONENT
            bed[index] = int(rng.uniform(-1.0, 1.0) * peak * decay)

    return bed


def _mix_typing_bed(voice_pcm: bytes, sample_rate_hz: int) -> bytes:
    voice = array("h")
    voice.frombytes(voice_pcm)

    tail_samples = max(0, int(sample_rate_hz * _BED_TAIL_MS / 1000))
    total_samples = len(voice) + tail_samples
    bed = _typing_bed(total_samples, sample_rate_hz)

    mixed = array("h", bytes(2 * total_samples))
    for index in range(total_samples):
        sample = bed[index]
        if index < len(voice):
            sample += voice[index]
        if sample > _INT16_MAX:
            sample = _INT16_MAX
        elif sample < _INT16_MIN:
            sample = _INT16_MIN
        mixed[index] = sample

    return mixed.tobytes()


def build_filler_pcm(
    language: str,
    situation: str,
    variant: int,
    sample_rate_hz: int,
    synthesize_wav: Callable[[str, str], bytes],
    with_typing_bed: bool = True,
) -> bytes:
    """Return cached LINEAR16 PCM for one holding line.

    ``synthesize_wav`` takes ``(text, language)`` and returns a mono 16-bit WAV
    at ``sample_rate_hz`` so this module never imports the TTS layer.
    """

    resolved = filler_language(language)
    resolved_situation = _resolve_situation(resolved, situation)
    key = (
        resolved,
        resolved_situation,
        variant % len(FILLER_LINES[resolved][resolved_situation]),
        bool(with_typing_bed),
    )

    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached

    text = filler_line(resolved, resolved_situation, variant)
    voice_pcm = wav_to_pcm(synthesize_wav(text, resolved))
    pcm = (
        _mix_typing_bed(voice_pcm, sample_rate_hz)
        if with_typing_bed
        else voice_pcm
    )

    with _cache_lock:
        _cache[key] = pcm
    return pcm
