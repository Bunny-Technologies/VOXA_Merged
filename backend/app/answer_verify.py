"""Second opinion on a survey answer the streaming recognizer filed.

The rescue path already reconciles two engines (stt_consensus); the
streamed path stored whatever chirp_3 heard. On the 2026-10-15 batch that
path was right on 190 of 200 turns, and the misses were the costly kind:
"अरे, सुनाओ ना" filed as a refusal, "बीजेपी Tring Tring" from a ringtone,
"हेलो" from sixteen seconds of television. Here Gemini transcribes the
same audio, told nothing about the question, and the local matcher reads
its words exactly as it reads STT's. Only three outcomes change anything:

  nothing_heard     Gemini heard no speech in a short voiced burst -- STT
                    invented the words; the turn is dropped, not answered.
  option_conflict   Gemini's words pick a different option.
  polarity_conflict a short yes/no that the two engines read oppositely.

Both conflicts put the answer back to the caller once; everything else --
agreement, a reading that matches no option, no reading in time -- keeps
what STT heard, so a slow or unreachable model costs nothing but the wait.
"""

from __future__ import annotations

from typing import Any, Dict, NamedTuple, Optional

from .campaign_engine import canonical_intent, detect_stage_choice
from .stt_consensus import polarity, words

_SHORT_ANSWER_WORDS = 3
_YES_NO_INTENTS = frozenset({"affirm", "negate", "callback"})


class Verdict(NamedTuple):
    kind: str      # agree | keep | nothing_heard | option_conflict | polarity_conflict
    detail: str    # the other option, or why STT's reading was kept


def stored_choice_id(stage_def: Dict[str, Any], intent: Any) -> str:
    """The raw choice key an engine intent names, or ""."""

    choices = stage_def.get("choices") or {}
    wanted = str(intent or "")
    if not wanted:
        return ""
    for raw in choices:
        if str(raw) == wanted or canonical_intent(str(raw)) == wanted:
            return str(raw)
    return ""


def is_yes_no_stage(stage_def: Dict[str, Any]) -> bool:
    choices = stage_def.get("choices") or {}
    return bool(choices) and all(
        canonical_intent(str(raw)) in _YES_NO_INTENTS for raw in choices
    )


def choice_label(stage_def: Dict[str, Any], choice: str) -> str:
    """The spoken form of an option, Devanagari first."""

    phrases = [
        str(p) for p in ((stage_def.get("choices") or {}).get(choice) or {})
        .get("phrases") or []
        if str(p).strip()
    ]
    for phrase in phrases:
        if any("\u0900" <= ch <= "\u097f" for ch in phrase):
            return phrase
    return phrases[0] if phrases else choice


def verification_verdict(
    stage_def: Dict[str, Any],
    stored: str,
    transcript: str,
    heard: Optional[str],
    voiced_ms: float,
    *,
    nothing_max_voiced_ms: float,
) -> Verdict:
    """Compare what STT filed with what the audio model heard."""

    if heard is None:
        return Verdict("keep", "no_reading")
    heard = heard.strip()
    if not heard:
        if voiced_ms <= nothing_max_voiced_ms:
            return Verdict("nothing_heard", "")
        return Verdict("keep", "silent_reading_long_voice")

    match = detect_stage_choice(stage_def, heard)
    if match:
        other = stored_choice_id(stage_def, match.get("choice")) or (
            stored_choice_id(stage_def, match.get("intent"))
        )
        if other == stored:
            return Verdict("agree", "")
        if other:
            return Verdict("option_conflict", other)

    stt_pol, heard_pol = polarity(transcript), polarity(heard)
    if (
        stt_pol and heard_pol and stt_pol != heard_pol
        and min(len(words(transcript)), len(words(heard))) <= _SHORT_ANSWER_WORDS
    ):
        return Verdict("polarity_conflict", heard_pol)
    return Verdict("keep", "unmatched_reading")
