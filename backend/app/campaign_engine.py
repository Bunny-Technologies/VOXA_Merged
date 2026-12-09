from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from .bilingual_dialogue import (
    dialogue_requirements_prompt,
    LOCAL_DIALOGUE_VERSION,
    LOCAL_DIALOGUE_LANGUAGES,
    ensure_standard_stage_dialogue,
    local_clarification,
    local_identity_response,
    local_universal_service_response,
    localized_faq_text,
    localized_stage_text,
    normalize_dialogue_language,
    normalize_faq_dialogue,
    normalize_stage_dialogue,
)

# Verification-type variables whose empty value makes a yes/no confirmation
# stage pointless. Deliberately does NOT include customer_name: names always
# resolve (normalize_spoken_value falls back), and skipping the greeting over
# a name made test calls start abruptly at question 1 with no introduction.
EMPTY_VARIABLE_FALLBACKS: Dict[str, Dict[str, str]] = {
    "district_name": {
        "hi": "अपने",
        "te": "మీ",
        "ta": "உங்கள்",
        "kn": "ನಿಮ್ಮ",
        "en": "your",
    },
}


def confirm_stage_skip_for_missing_variable(
    stage_def: Dict[str, Any],
    variables: Dict[str, Any],
) -> str:
    """Affirm target when this confirm stage asks about a missing variable.

    Applies only to binary stages (routes contain both affirm and negate)
    whose question text references a SIP-supplied variable that arrived
    empty on this call (main.py records those in _missing_sip_vars).
    Returns "" when the stage should be spoken normally.
    """

    missing = [
        str(name)
        for name in (variables or {}).get("_missing_sip_vars") or []
        if str(name).strip()
    ]
    if not missing:
        return ""

    routes = stage_def.get("routes") or {}
    affirm_target = str(routes.get("affirm") or "")
    if not affirm_target or "negate" not in routes:
        return ""

    texts: List[str] = [str(stage_def.get("bot") or "")]
    by_language = stage_def.get("bot_by_language")
    if isinstance(by_language, dict):
        texts.extend(str(v or "") for v in by_language.values())
    referenced = any(
        ("{" + name + "}") in text for name in missing for text in texts
    )
    return affirm_target if referenced else ""


def salvage_skipped_stage_intro(
    stage_text: str,
    missing_names: List[str],
) -> str:
    """The declarative part of a stage that is being skipped.

    Compilers fuse the mandatory statement into the district-confirmation
    stage ("Thank you. This is an automated call from PM-KISAN... Are you
    from {district_name} district?"). Skipping that stage over the missing
    district silently dropped the compliance line too: on the 2026-09-04
    client tests every call opened with question one and never said who was
    calling. Keep the sentences that neither ask a question nor reference a
    missing variable; drop the rest.
    """

    kept: List[str] = []
    for sentence in re.split(
        r"(?<=[.!?।？])\s+", str(stage_text or "").strip()
    ):
        sentence = sentence.strip()
        if not sentence or sentence.endswith(("?", "？")):
            continue
        if any(("{" + name + "}") in sentence for name in missing_names):
            continue
        kept.append(sentence)
    return " ".join(kept).strip()


# Set to a canned grounded answer while a flow simulation is running, so the
# engine's LLM branch is exercised without a model call. Empty means live.
SIMULATION_ANSWER: contextvars.ContextVar[str] = contextvars.ContextVar(
    "voxa_simulation_answer", default=""
)


# A caller reporting that they cannot hear us, or asking us to say it again
# or louder. Kept as its own set because it does two jobs: it is banked into
# audio_check below, and it overrides the rule that lets the current stage
# claim a turn first. That rule is right for "हां जी, मैं लाइन पर हूं" at a
# consent question -- the "हां जी" really is the consent -- but wrong here.
# "ज़रा तेज़ बोलिए" ("speak louder") was being recorded as consent, because
# a greeting's affirm bank contains "boliye".
_CANNOT_HEAR_PHRASES = (
    "आवाज़ नहीं आ रही", "आवाज नहीं आ रही", "आवाज़ नहीं आ रहा",
    "आवाज़ साफ़ नहीं", "आवाज साफ नहीं", "आवाज़ कट रही",
    "सुनाई नहीं दे रहा", "सुनाई नहीं दे रही", "कुछ सुनाई नहीं",
    "सुनाई नहीं", "ठीक से सुनाई नहीं",
    "ज़रा तेज़ बोलिए", "जरा तेज बोलिए", "तेज़ बोलिए", "तेज बोलिए",
    "ज़ोर से बोलिए", "जोर से बोलिए", "आवाज़ धीमी है",
    "क्या कहा आपने", "क्या कहा", "क्या बोला आपने",
    "awaz nahi aa rahi", "aawaz nahi aa rahi", "sunai nahi de raha",
    "sunai nahi", "zara tez boliye", "zor se boliye",
    "i cannot hear you", "i can not hear you", "cant hear you",
    "can not hear you", "cannot hear anything", "not audible",
    "you are breaking up", "speak louder", "say that again",
    "what did you say",
)

# Spoken when the caller keeps saying hello into a re-asked question: the
# reverse of the audio_check response (there THEY ask if WE can hear).
_HEARING_CHECK_LINES = {
    "en-IN": "Can you hear me clearly?",
    "hi-IN": "क्या मेरी आवाज़ आप तक साफ़ आ रही है?",
    "te-IN": "నా మాట మీకు స్పష్టంగా వినిపిస్తుందా?",
}

# Asked once the audibility check itself has gone unanswered. Repeating the
# check verbatim is what the conversation simulator caught on the dead-line
# persona: the caller heard the identical sentence twice before the close.
_HEARING_CHECK_FOLLOWUP = {
    "en-IN": "If you can hear me, please say something.",
    "hi-IN": "अगर आप मेरी आवाज़ सुन पा रहे हैं, तो कृपया कुछ बोलिए।",
    "te-IN": "నా మాట వినిపిస్తే, దయచేసి ఏదైనా చెప్పండి.",
}

# Spoken when a question is about to be abandoned because every reply
# arrived as a one-or-two-word shred. On LOCAL-76da54ce0e8b (2026-09-12)
# the inbound leg delivered ~0.4s slivers of Lalit's full sentences inside
# digital silence (the saved retry WAVs show median RMS 1 outside a single
# short burst), so "महंगाई" reached the engine as "हां, गई।" -- and four
# questions in a row were filed no_answer after two clarifications each.
# The caller is answering; the line is shredding him. Saying so, and
# re-asking once more, is both honest and the last chance to save the
# answer. This is NOT the Chaitanya trap (2026-09-07: blaming the line
# while STT transcribed him perfectly) because it only fires when the
# shreds are measurable: the strikes were fragments, not sentences.
_GARBLED_LINE_REASK = {
    "en-IN": (
        "Your voice is reaching me only in pieces, perhaps a network "
        "issue. Please say your answer once more, slowly."
    ),
    "hi-IN": (
        "आपकी आवाज़ बीच-बीच में कट कर आ रही है, शायद नेटवर्क की दिक्कत "
        "है। कृपया अपना जवाब एक बार फिर, थोड़ा रुक कर बताइए।"
    ),
    "te-IN": (
        "మీ మాట మధ్యమధ్యలో తెగి వినిపిస్తోంది, బహుశా నెట్‌వర్క్ సమస్య "
        "కావచ్చు. దయచేసి మీ జవాబు మరోసారి నెమ్మదిగా చెప్పండి."
    ),
}
# The second shredded question on one call means the line itself is bad:
# on LOCAL-77fb90835248 (2026-10-08) the bot kept re-asking for 205s over
# a caller it could not hear. Ending politely beats a third loop.
_BAD_LINE_CLOSE = {
    "en-IN": (
        "Sorry, the line keeps breaking up, so I will end the call here. "
        "Thank you for your time."
    ),
    "hi-IN": (
        "माफ़ कीजिए, लाइन पर आवाज़ बार-बार कट रही है, इसलिए मैं यह कॉल "
        "यहीं समाप्त कर रही हूँ। आपके समय के लिए धन्यवाद।"
    ),
    "te-IN": (
        "క్షమించండి, లైన్ పదే పదే తెగిపోతోంది, అందుకే ఈ కాల్ ఇక్కడ "
        "ముగిస్తున్నాను. మీ సమయానికి ధన్యవాదాలు."
    ),
}
from .campaign_depth import (
    conversational_intent_prompt,
    extract_fact_skeleton,
    fact_skeleton_prompt,
    normalize_depth_content,
    universal_phrase_set,
    universal_route_phrases,
)
from .answer_format import (
    FREE,
    extract_answer,
    stage_answer_format,
)
from .sense_match import sense_match
from . import cost_meter
from . import intent_memory
from .genai_client import (
    gemini_backend_ready,
    live_generate_content,
    make_authoring_gemini_client,
    make_gemini_client,
)



import yaml

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover
    genai = None
    types = None


logger = logging.getLogger(__name__)

# Phone dialogue needs room for the caller to react. At the measured GreenShield
# speaking rate, 35 words is roughly 10-12 seconds; the old 149-word main pitch
# ran for 49 seconds without a check-in.
PITCH_SEGMENT_MAX_WORDS = 35
PITCH_STAGE_MAX_WORDS = 45
PITCH_SEGMENT_PREFIX = "main_pitch_part_"
# A stage is stuck when consecutive turns fail to route, regardless of wording.
# Two grounded answers are allowed first so a caller asking real questions is
# served; after that the caller needs the explicit yes/no/callback menu, and a
# caller who cannot route even then is closed politely instead of looping.
STAGE_UNKNOWN_CLARIFY_TURNS = 3
STAGE_UNKNOWN_CLOSE_TURNS = 5
# How many times one question may be put before the survey moves on.
#
# The two counters above are spent separately -- a grounded answer counted as
# progress and reset nothing -- so a caller who kept talking could be asked
# the same question up to nine times, and the only exit was ending the call.
# On UP_Election_Survey_2026 (2026-09-09) a caller was asked which local issue
# mattered most six times in 84 seconds and hung up. A human interviewer asks
# twice and moves on; 3 is that, plus one.
STAGE_REASK_MAX_TURNS = int(os.getenv("VOXA_STAGE_REASK_MAX_TURNS", "3"))
# Universal service intents (hello/hold/repeat-style turns) bypass the unknown
# guard above, so a caller stuck saying "हेलो" looped the full greeting forever
# (2026-09-01 batch: 12 hellos, 3 minutes, no progress). After this many
# consecutive such turns at one stage the channel is treated as dead (one-way
# audio or a speakerphone pocket call) and the call closes politely.
# 4, not 6: by the third consecutive "हेलो" the caller has already had the
# question replayed twice and heard neither, so the line is one-way and the
# remaining turns only add dead air. On the 2026-09-02 300-burst one call sat
# through five straight hellos at q1_channel and never tripped the 6 threshold
# (25 of 80 connected calls showed repeated greeting turns).
UNIVERSAL_STALL_CLOSE_TURNS = int(
    os.getenv("VOXA_UNIVERSAL_STALL_CLOSE_TURNS", "4")
)
# Defense in depth for non-media callers. The WebSocket path has its own idle
# ladder and the live-call sweeper has 120s/480s hard stops, but direct users
# of handle_turn (including /chat-turn) otherwise receive listen_again forever.
ENGINE_SILENCE_MAX_TURNS = int(
    os.getenv("VOXA_ENGINE_SILENCE_MAX_TURNS", "3")
)
# How many times a structured slot may reject an answer before it gives up and
# stores the raw words flagged for review. One means the caller gets a second
# attempt at the question and then the call moves on: the value matters, but
# not enough to trap someone who cannot produce it.
ANSWER_FORMAT_MAX_RETRIES = int(
    os.getenv("VOXA_ANSWER_FORMAT_MAX_RETRIES", "1")
)
# How many times a caller may say they do not know, on a question that has no
# not-known option, before the survey records that and moves on. Two, so the
# first one still gets the re-ask that often produces a real answer.
DONT_KNOW_ATTEMPTS_BEFORE_ADVANCE = int(
    os.getenv("VOXA_DONT_KNOW_ATTEMPTS", "2")
)
# How long a line the bot already spoke must be before a grounded answer is
# forbidden from restating it. Short lines are acks and one-line facts that a
# caller may legitimately ask about twice; a long one is the campaign intro.
INTRO_SPOKEN_REFERENCE_MIN_WORDS = 8
# Absolute ceiling on turns spent at one stage regardless of intent mix.
# Interleaved hello/garbage/repeat turns each stay under their own guard's
# threshold, so a noisy line could hold a stage for 19 turns.
STAGE_TOTAL_TURN_CAP = int(
    os.getenv("VOXA_STAGE_TOTAL_TURN_CAP", "14")
)
# A caller who asks us to wait must not be nudged by the media idle guard a
# few seconds later. Explicit durations are honoured up to this ceiling;
# duration-free requests ("ज़रा रुकिए") use the short default.
HOLD_DEFAULT_SECONDS = float(
    os.getenv("VOXA_HOLD_DEFAULT_SECONDS", "30")
)
HOLD_MAX_SECONDS = float(
    os.getenv("VOXA_HOLD_MAX_SECONDS", "180")
)
# How many times one call may arrive at the same stage. Every cap above counts
# turns at a single stage, so a loop between two of them slips under all of
# them; this counts arrivals, which a loop cannot hide.
#
# Four, not two: some campaigns legitimately return to a stage to collect a
# second item or re-confirm after a change, and a caller correcting one detail
# then confirming is a normal two-visit path. Four leaves room for that while
# still releasing a caller who is going nowhere.
STAGE_REVISIT_CAP = int(
    os.getenv("VOXA_STAGE_REVISIT_CAP", "4")
)
# Floor under Gemini-classified menu picks. A pick becomes a stored survey
# answer, so the classifier must be sure; below the floor the choice is
# dropped and the deterministic ladder re-asks instead. 0 disables.
GEMINI_CLASSIFIER_MIN_CHOICE_CONFIDENCE = float(
    os.getenv("VOXA_GEMINI_MIN_CHOICE_CONFIDENCE", "0.6")
)
# Grounded answers are served ahead of the guard, so a caller asking real
# questions never sees the clarification prompt. This budget is the backstop
# that stops a caller from circling one stage on questions indefinitely.
STAGE_GROUNDED_ANSWER_BUDGET = 4
# A long pitch splits into several segments and each intermediate one ends with
# a check-in, so a single wording was heard four or five times in one call and
# made the bot sound like a stuck record. Variants rotate by segment index.
# Languages with one variant keep their previous behaviour.
_PITCH_CHECK_INS = {
    "en-IN": [
        "Would you like me to continue with the remaining details?",
        "Shall I carry on?",
        "Is it alright if I tell you the rest?",
        "Shall I go on?",
    ],
    "hi-IN": [
        "क्या मैं बाकी जानकारी बताऊँ?",
        "क्या मैं आगे बताऊँ?",
        "बाकी बात बता दूँ?",
        "आगे बताऊँ?",
    ],
    "te-IN": ["మిగతా వివరాలు చెప్పనా?"],
    "ta-IN": ["மீதமுள்ள விவரங்களைச் சொல்லவா?"],
    "kn-IN": ["ಉಳಿದ ವಿವರಗಳನ್ನು ಹೇಳಲೇ?"],
    "ml-IN": ["ബാക്കിയുള്ള വിവരങ്ങൾ പറയട്ടേ?"],
}


def _pitch_check_in(language: str, index: int) -> str:
    variants = (
        _PITCH_CHECK_INS.get(language)
        or _PITCH_CHECK_INS["en-IN"]
    )
    return variants[index % len(variants)]

VOXA_SENSE_SHADOW = (
    os.getenv("VOXA_SENSE_SHADOW", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
VOXA_SENSE_LIVE = (
    os.getenv("VOXA_SENSE_LIVE", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)
VOXA_SENSE_MIN_SCORE = float(os.getenv("VOXA_SENSE_MIN_SCORE", "0.58"))
VOXA_SENSE_MIN_MARGIN = float(os.getenv("VOXA_SENSE_MIN_MARGIN", "0.12"))
VOXA_SENSE_MIN_MATCHED_TOKENS = int(
    os.getenv("VOXA_SENSE_MIN_MATCHED_TOKENS", "2")
)
VOXA_SENSE_SINGLE_TOKEN_MIN_MARGIN = float(
    os.getenv("VOXA_SENSE_SINGLE_TOKEN_MIN_MARGIN", "0.5")
)


def clean_text(text: str) -> str:
    """
    Normalize customer speech while preserving Indian-language scripts.
    """

    value = str(text or "").lower().strip()
    # Devanagari danda lives inside the script Unicode block, so the broad
    # script-preserving regex below otherwise keeps it attached to the final
    # token ("कंटिन्यू।") and breaks exact/whole-word intent matching.
    value = value.replace("।", " ").replace("॥", " ")
    # Fold the Devanagari nukta: STT writes "जिला" while campaign phrases
    # write "ज़िला", and the two never compared equal -- on 2026-09-04 a
    # caller's exact menu answer ("जिला अधिकारी के पास करी") missed the
    # bucket phrase "ज़िला अधिकारी के पास" over this one dot and the
    # question was re-asked. NFD splits precomposed forms (ज़ = U+095B)
    # into base + combining nukta (U+093C), which is then dropped; both
    # sides of every match pass through here, so the folding is symmetric.
    if "\u093c" in unicodedata.normalize("NFD", value):
        value = unicodedata.normalize("NFD", value).replace("\u093c", "")
        value = unicodedata.normalize("NFC", value)

    value = re.sub(
        r"[^\w\s\u0900-\u097f\u0c00-\u0c7f"
        r"\u0b80-\u0bff\u0c80-\u0cff\u0d00-\u0d7f'-]",
        " ",
        value,
    )

    return re.sub(r"\s+", " ", value).strip()


def normalize_spoken_value(
    value: Any,
    fallback: str = "",
) -> str:
    """Convert SIP display values into natural spoken text."""

    cleaned = re.sub(
        r"\s+",
        " ",
        str(value or "").replace("_", " "),
    ).strip()

    # Contact lists ship names as ALL CAPS ("ASHARAM PARIHAR"); TTS engines
    # may spell such tokens letter by letter, and it reads as shouting in a
    # Devanagari sentence. Title-case only fully-uppercase Latin words of 3+
    # letters; 1-2 letter tokens stay caps because they usually ARE initials
    # or abbreviations ("UP", "MP") that should be spelled out. Mixed-case
    # values and Indic scripts pass through untouched.
    cleaned = re.sub(
        r"\b[A-Z]{3,}\b", lambda m: m.group(0).title(), cleaned
    )

    return cleaned or fallback


def safe_format(
    template: str,
    variables: Dict[str, Any],
) -> str:
    """
    Fill known dynamic variables without failing when a value is missing.
    """

    class SafeDict(dict):
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    filled = str(template or "").format_map(
        SafeDict(**(variables or {}))
    )
    # An empty variable value must not leave an audible hole in the spoken
    # line ("क्या आप  ज़िले से हैं?" reads as a stumble in TTS).
    return re.sub(r"[ \t]{2,}", " ", filled)


def canonical_intent(value: Any) -> str:
    """
    Convert old and new intent names into one common format.

    PyYAML may read unquoted yes/no route keys as True/False,
    so boolean handling is required here.
    """

    if isinstance(value, bool):
        return "affirm" if value else "negate"

    name = clean_text(str(value or "")).replace(" ", "_")

    aliases = {
        "yes": "affirm",
        "no": "negate",
        "busy": "callback",
        "identity": "bot_identity",
        "transfer": "transfer_request",
        "wrong_number": "wrong_person",
        "wrong_person_or_number": "wrong_person",
        "stop": "stop_dnc",
        "do_not_call": "stop_dnc",
    }

    return aliases.get(name, name or "unknown")


def has_phrase(
    text: str,
    marker: str,
) -> bool:
    """
    Match multiword phrases as substrings and single words as tokens.

    This prevents short markers such as 'no' from matching words
    such as 'not'.
    """

    value = clean_text(text)
    phrase = clean_text(marker)

    if not phrase:
        return False

    value_tokens = value.split()
    phrase_tokens = phrase.split()
    if not phrase_tokens:
        return False
    if len(phrase_tokens) == 1:
        return phrase_tokens[0] in value_tokens
    width = len(phrase_tokens)
    return any(
        value_tokens[index:index + width] == phrase_tokens
        for index in range(len(value_tokens) - width + 1)
    )


def parse_json_object(
    value: Any,
) -> Dict[str, Any]:
    """
    Parse the first complete JSON object returned by Gemini.

    Gemini may occasionally append another object or explanatory text.
    The first complete JSON object is accepted and then passed through
    strict campaign validation.
    """

    text = str(
        value or ""
    ).strip()

    if not text:
        return {}

    if text.startswith("```"):
        lines = text.splitlines()

        if (
            lines
            and lines[0].strip().startswith("```")
        ):
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip() == "```"
        ):
            lines = lines[:-1]

        text = "\n".join(
            lines
        ).strip()

    object_start = text.find("{")

    if object_start == -1:
        raise ValueError(
            "Gemini response did not contain a JSON object."
        )

    decoder = json.JSONDecoder()

    try:
        parsed, _ = decoder.raw_decode(
            text[object_start:]
        )

    except json.JSONDecodeError as exc:
        raise ValueError(
            "Gemini response did not contain valid JSON."
        ) from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    return parsed


@dataclass
class Campaign:
    campaign_id: str
    campaign_name: str
    raw_script: str
    config: Dict[str, Any]

    status: str = "DRAFT"
    source_filename: Optional[str] = None

    created_at: float = field(
        default_factory=time.time
    )

    updated_at: float = field(
        default_factory=time.time
    )


@dataclass
class CallSession:
    call_id: str
    campaign_id: str
    customer_id: str
    variables: Dict[str, Any]

    preferred_language: str = "en-IN"
    stage: str = "greeting"
    turn_no: int = 0

    # Anti-flap state for automatic language mirroring: the candidate the
    # caller may be switching to and how many consecutive turns it has held.
    pending_language: str = ""
    pending_language_turns: int = 0

    transcript: List[Dict[str, Any]] = field(
        default_factory=list
    )

    # Survey answers, callback time, customer selections, etc.
    answers: Dict[str, Any] = field(
        default_factory=dict
    )

    ended: bool = False
    transfer_required: bool = False

    # Required for repeat handling.
    last_bot_text: str = ""

    # Required for silence retry and call termination.
    silence_count: int = 0


def record_system_turn(
    session: CallSession,
    text: str,
    intent: str,
    source: str,
) -> None:
    """Log a line the media loop speaks outside the campaign flow.

    Idle reprompts, empty-STT reprompts and the thinking filler are built
    and synthesised in main.py, so they never pass through _bot_reply and
    were missing from the dashboard transcript (client audit 2026-09-07).
    turn_no is deliberately not incremented: these are not campaign turns
    and must not shift turn accounting or the stage caps that read it.
    """

    text = str(text or "").strip()
    if not text:
        return

    session.transcript.append({
        "turn_no": session.turn_no,
        "speaker": "BOT",
        "text": text,
        "stage": session.stage,
        "intent": intent,
        "source": source,
        "time": time.time(),
    })


def annotate_transcript_turn(
    session: CallSession,
    component: str,
    status: str,
    message: str,
    *,
    speaker: str = "",
) -> None:
    """Attach an operator-visible diagnostic to the latest matching turn."""

    wanted = str(speaker or "").strip().upper()
    diagnostic = {
        "component": str(component or "").strip().upper(),
        "status": str(status or "").strip().lower(),
        "message": str(message or "").strip(),
        "time": time.time(),
    }
    if not diagnostic["component"] or not diagnostic["message"]:
        return
    for turn in reversed(session.transcript):
        if wanted and str(turn.get("speaker") or "").upper() != wanted:
            continue
        diagnostics = turn.setdefault("diagnostics", [])
        if isinstance(diagnostics, list):
            diagnostics.append(diagnostic)
        return


def sync_last_bot_turn(session: CallSession, spoken_text: str) -> None:
    """Point the last logged BOT turn at the text actually spoken.

    The engine logs the line it composed, but the caller hears whatever
    main.py finally puts on the wire: translate_text and the transfer
    fallback both rewrite bot_text after handle_turn returns. Without this
    the transcript shows a line nobody heard.
    """

    spoken_text = str(spoken_text or "").strip()
    if not spoken_text:
        return

    for turn in reversed(session.transcript):
        if str(turn.get("speaker") or "").upper() != "BOT":
            continue
        if str(turn.get("text") or "").strip() != spoken_text:
            turn["text"] = spoken_text
            turn["rewritten"] = True
        return


class CampaignStore:
    def __init__(self) -> None:
        self.campaigns: Dict[str, Campaign] = {}
        self.sessions: Dict[str, CallSession] = {}

    def upsert_campaign(
        self,
        campaign_id: str,
        campaign_name: str,
        campaign_script: str,
        *,
        status: Optional[str] = None,
        source_filename: Optional[str] = None,
        default_language: Optional[str] = None,
        supported_languages: Optional[List[str]] = None,
        voice_gender: str = "female",
        bot_name: str = "",
    ) -> Campaign:
        campaign_id = str(campaign_id or "").strip()
        campaign_name = str(campaign_name or "").strip()
        campaign_script = str(campaign_script or "").strip()

        if not campaign_id:
            raise ValueError("campaign_id is required")

        if not campaign_name:
            raise ValueError("campaign_name is required")

        if not campaign_script:
            raise ValueError("campaign_script is required")

        config = parse_campaign_script(
            campaign_id=campaign_id,
            campaign_name=campaign_name,
            campaign_script=campaign_script,
            default_language=default_language,
            supported_languages=supported_languages,
            voice_gender=voice_gender,
            bot_name=bot_name,
        )

        existing = self.campaigns.get(campaign_id)

        final_status = str(
            status
            or config.get("status")
            or (
                existing.status
                if existing
                else "DRAFT"
            )
        ).upper()

        if final_status not in {
            "DRAFT",
            "APPROVED",
            "PAUSED",
            "ARCHIVED",
        }:
            final_status = "DRAFT"

        now = time.time()

        campaign = Campaign(
            campaign_id=campaign_id,
            campaign_name=campaign_name,
            raw_script=campaign_script,
            config=config,
            status=final_status,
            source_filename=(
                source_filename
                or (
                    existing.source_filename
                    if existing
                    else None
                )
            ),
            created_at=(
                existing.created_at
                if existing
                else now
            ),
            updated_at=now,
        )

        campaign.config["status"] = final_status

        self.campaigns[campaign_id] = campaign

        return campaign

    def get_campaign(
        self,
        campaign_id: str,
    ) -> Campaign:
        if campaign_id not in self.campaigns:
            raise KeyError(
                f"Campaign not found: {campaign_id}"
            )

        return self.campaigns[campaign_id]

    def list_campaigns(
        self,
    ) -> List[Dict[str, Any]]:
        """
        Return lightweight data for the Campaigns UI.
        """

        campaigns = sorted(
            self.campaigns.values(),
            key=lambda item: item.updated_at,
            reverse=True,
        )

        return [
            {
                "campaign_id": campaign.campaign_id,
                "campaign_name": campaign.campaign_name,
                "status": campaign.status,
                "source_filename": campaign.source_filename,
                "campaign_type": campaign.config.get(
                    "campaign_type",
                    "generic",
                ),
                "default_language": campaign.config.get(
                    "default_language",
                    "en-IN",
                ),
                "stage_count": len(
                    campaign.config.get("stages") or {}
                ),
                "faq_count": len(
                    campaign.config.get("faq") or {}
                ),
                "compiled_by": campaign.config.get(
                    "compiled_by",
                    "unknown",
                ),
                "created_at": campaign.created_at,
                "updated_at": campaign.updated_at,
            }
            for campaign in campaigns
        ]

    def set_campaign_status(
        self,
        campaign_id: str,
        status: str,
    ) -> Campaign:
        campaign = self.get_campaign(campaign_id)

        final_status = str(status or "").upper()

        if final_status not in {
            "DRAFT",
            "APPROVED",
            "PAUSED",
            "ARCHIVED",
        }:
            raise ValueError(
                f"Unsupported campaign status: {status}"
            )

        campaign.status = final_status
        campaign.config["status"] = final_status
        campaign.updated_at = time.time()

        return campaign

    def approve_campaign(
        self,
        campaign_id: str,
    ) -> Campaign:
        return self.set_campaign_status(
            campaign_id=campaign_id,
            status="APPROVED",
        )

    def start_session(
        self,
        campaign_id: str,
        customer_id: str,
        customer_name: str,
        variables: Dict[str, Any],
        preferred_language: str,
    ) -> CallSession:
        customer_name = normalize_spoken_value(
            customer_name,
            "Customer",
        )

        campaign = self.get_campaign(campaign_id)

        merged_variables = dict(
            campaign.config.get(
                "customer_variables"
            )
            or {}
        )

        merged_variables.update(
            variables or {}
        )

        if customer_name:
            merged_variables[
                "customer_name"
            ] = customer_name

        # A per-customer verification value (like district) can be empty for
        # one contact. Flag it so _speak_stage skips any yes/no confirmation
        # built on it ("are you from your district?" is unanswerable), and
        # fill a possessive pronoun so passing mentions in statement lines
        # still read naturally. This must live HERE, after every variable
        # source is merged: an earlier check on the raw SIP dict wrongly
        # flagged customer_name (a separate request field) as missing and
        # skipped the greeting.
        effective_language = str(
            preferred_language
            or campaign.config.get("default_language", "en-IN")
        )
        lang_key = effective_language.split("-")[0].lower()
        missing_vars = []
        for var_name, fallbacks in EMPTY_VARIABLE_FALLBACKS.items():
            if not str(merged_variables.get(var_name) or "").strip():
                missing_vars.append(var_name)
                merged_variables[var_name] = fallbacks.get(
                    lang_key, fallbacks["en"]
                )
        if missing_vars:
            merged_variables["_missing_sip_vars"] = missing_vars

        call_id = (
            f"LOCAL-{uuid.uuid4().hex[:12]}"
        )

        session = CallSession(
            call_id=call_id,
            campaign_id=campaign_id,
            customer_id=customer_id,
            variables=merged_variables,
            preferred_language=(
                preferred_language
                or campaign.config.get(
                    "default_language",
                    "en-IN",
                )
            ),
        )

        self.sessions[call_id] = session

        return session

    def get_session(
        self,
        call_id: str,
    ) -> CallSession:
        if call_id not in self.sessions:
            raise KeyError(
                f"Call session not found: {call_id}"
            )

        return self.sessions[call_id]


def _as_string_list(value: Any) -> List[str]:
    if value is None:
        return []

    if isinstance(value, str):
        return [value.strip()] if value.strip() else []

    if isinstance(value, (list, tuple, set)):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    return [str(value).strip()] if str(value).strip() else []


def _safe_name(
    value: Any,
    fallback: str,
) -> str:
    name = clean_text(
        str(value or "")
    ).replace(" ", "_")

    name = re.sub(
        r"[^a-z0-9_]+",
        "_",
        name,
    ).strip("_")

    return name or fallback


def _infer_language(
    text: str,
) -> str:
    value = str(text or "")

    counts = {
        "hi-IN": len(
            re.findall(
                r"[\u0900-\u097f]",
                value,
            )
        ),
        "te-IN": len(
            re.findall(
                r"[\u0c00-\u0c7f]",
                value,
            )
        ),
        "ta-IN": len(
            re.findall(
                r"[\u0b80-\u0bff]",
                value,
            )
        ),
        "kn-IN": len(
            re.findall(
                r"[\u0c80-\u0cff]",
                value,
            )
        ),
        "ml-IN": len(
            re.findall(
                r"[\u0d00-\u0d7f]",
                value,
            )
        ),
    }

    language, count = max(
        counts.items(),
        key=lambda item: item[1],
    )

    return language if count >= 5 else "en-IN"


def _infer_campaign_type(
    text: str,
) -> str:
    value = clean_text(text)

    has_grievance = any(
        marker in value
        for marker in (
            "complaint",
            "grievance",
            "शिकायत",
            "निवारण",
        )
    )

    has_survey = any(
        marker in value
        for marker in (
            "questionnaire",
            "survey",
            "feedback",
            "प्रश्नावली",
            "सर्वेक्षण",
            "फीडबैक",
        )
    )

    # A grievance questionnaire is more specific than a generic survey.
    if has_grievance:
        return "grievance_feedback"

    if has_survey:
        return "survey"

    if any(
        marker in value
        for marker in (
            "pending emi",
            "loan emi",
            "collection",
            "flexi pay",
            "payment due",
            "outstanding",
        )
    ):
        return "collection"

    if any(
        marker in value
        for marker in (
            "insurance",
            "policy",
            "offer",
            "plan",
            "benefit",
        )
    ):
        return "offer"

    return "generic"


def _looks_structured(
    value: Any,
) -> bool:
    return bool(
        isinstance(value, dict)
        and isinstance(
            value.get("stages"),
            (dict, list),
        )
        and value.get("stages")
    )


def _source_summary(
    text: str,
    limit: int = 420,
) -> str:
    lines: List[str] = []

    for raw_line in str(
        text or ""
    ).splitlines():
        line = re.sub(
            r"\s+",
            " ",
            raw_line,
        ).strip(
            " -•●▪◦☐☑\t"
        )

        if not line or len(line) < 8:
            continue

        if re.match(
            r"^(part|section|भाग)\s+",
            line,
            re.IGNORECASE,
        ):
            continue

        lines.append(line)

        if len(" ".join(lines)) >= limit:
            break

    summary = " ".join(lines).strip()

    if len(summary) > limit:
        summary = (
            summary[:limit]
            .rsplit(" ", 1)[0]
            .rstrip(" ,;:")
            + "."
        )

    return summary


# Lines that tell the bot how to behave, as opposed to questions to put to
# the caller. A brief mixes the two freely, and an instruction that happens to
# contain a question word was counted as a survey question -- which is what
# the capture-stage parity gate then demanded a stage for. The client's
# Electricity_Department was rejected for "19 questions, 18 capture stages"
# on 2026-09-08 with no other fault, five attempts in a row, and one of the
# lines in the brief was "क्या उपभोक्ता से पूछें कि शिकायत का समाधान हुआ या
# नहीं" -- an order to the bot, carrying "क्या".
#
# Erring here is safe in one direction only, and this is that direction: a
# real question wrongly skipped lowers a floor check, whereas an instruction
# wrongly counted rejects a campaign that is actually correct.
_INSTRUCTION_MARKERS = (
    # Imperatives aimed at the bot.
    "पूछें",
    "पूछिए",
    "पूछना",
    "नोट करें",
    "ध्यान रखें",
    "सुनिश्चित",
    "न करें",
    "मत करें",
    "अगर उपभोक्ता",
    "यदि उपभोक्ता",
    "अगर कॉलर",
    "do not",
    "don't",
    "ensure",
    "make sure",
    "confirm that",
    "note down",
    "instruction",
    "the bot should",
    "the bot must",
    "you must",
    "ask the consumer",
    "ask the customer",
    "ask the caller",
    "if the consumer",
    "if the customer",
    "if the caller",
    "if caller",
    "move to the next",
    "after waiting",
)


# Asking permission to put the questions is not one of the questions. Such a
# line ends in a question mark and so was counted, but it compiles into the
# greeting, and the greeting is deliberately not a capture stage -- there is a
# separate rule holding it to a short address plus the identity question. The
# count therefore always ran exactly one ahead of the stages.
#
# This is the whole of the client's 2026-09-08 rejection. Their brief opens
# "Hello! I am Avni calling from the Electricity Department ... Can I ask you
# a few short questions?", and every attempt came back one short: "19
# questions, 18 capture stages".
_CONSENT_MARKERS = (
    "can i ask you",
    "may i ask you",
    "can i ask a few",
    "may i ask a few",
    "shall i ask you",
    "do you have a minute",
    "do you have a few minutes",
    "is this a good time",
    "is it a good time",
    "would you like to answer",
    "क्या मैं कुछ सवाल",
    "कुछ सवाल पूछ सकता",
    "कुछ सवाल पूछ सकती",
    "कुछ सवाल पूछ सकते",
    "क्या मैं आपसे कुछ",
    "आपके पास कुछ समय",
    "थोड़ा समय है",
)


def _is_consent_line(line: str) -> bool:
    """True when the line asks leave to begin, rather than asking for data."""

    lowered = str(line or "").lower()
    return any(marker in lowered for marker in _CONSENT_MARKERS)


def _is_instruction_line(line: str) -> bool:
    """True when the line directs the bot rather than asking the caller."""

    lowered = str(line or "").lower()
    return any(marker in lowered for marker in _INSTRUCTION_MARKERS)


def _extract_questions(
    text: str,
) -> List[str]:
    questions: List[str] = []

    for raw_line in str(
        text or ""
    ).splitlines():
        line = re.sub(
            r"\s+",
            " ",
            raw_line,
        ).strip(
            " -•●▪◦☐☑\t"
        )

        if not line or len(line) < 8:
            continue

        if _is_instruction_line(line) or _is_consent_line(line):
            continue

        # Only an explicit Q-prefix ("Q1.", "Question 2:") marks a numbered
        # line as a question. A bare "1." must NOT: campaign briefs number
        # facts, rules and flow steps too, and counting those inflated the
        # question total so the capture-stage parity gate rejected valid
        # campaigns (ECI Telugu brief: 5 facts + 2 flow steps counted as
        # questions -> "11 questions, 5 capture stages").
        numbered = bool(
            re.match(
                (
                    r"^q(?:uestion)?\s*"
                    r"\d+(?:\.\d+)*[\).:\-\s]"
                ),
                line,
                flags=re.IGNORECASE,
            )
        )

        question_word = any(
            word in line
            for word in (
                "क्या",
                "कैसे",
                "कौन",
                "कब",
                "कहाँ",
                # Telugu interrogatives, same role as the Hindi set above.
                "ఏమిటి",
                "ఏమైనా",
                "ఎక్కడ",
                "ఎవరు",
                "ఎప్పుడు",
                "ఎలా",
                "ఎంత",
            )
        )

        if (
            "?" in line
            or "？" in line
            or numbered
            or question_word
        ):
            cleaned = re.sub(
                (
                    r"^(?:q(?:uestion)?\s*)?"
                    r"\d+(?:\.\d+)*[\).:\-\s]*"
                ),
                "",
                line,
                flags=re.IGNORECASE,
            ).strip()

            if (
                cleaned
                and cleaned not in questions
            ):
                questions.append(cleaned)

    return questions[:40]


_SCRIPT_RANGES = (
    (
        "devanagari",
        re.compile(r"[\u0900-\u097f]"),
    ),
    (
        "telugu",
        re.compile(r"[\u0c00-\u0c7f]"),
    ),
    (
        "latin",
        re.compile(r"[A-Za-z]"),
    ),
)


def _dominant_script(
    text: str,
) -> str:
    best = "other"
    best_hits = 0

    for name, pattern in _SCRIPT_RANGES:
        hits = len(
            pattern.findall(
                str(text or "")
            )
        )
        if hits > best_hits:
            best = name
            best_hits = hits

    return best


def distinct_question_count(
    questions: Sequence[str],
) -> int:
    """How many questions the brief really asks, ignoring translations.

    A bilingual brief writes every question twice -- once per language -- and
    the two copies share no tokens, so exact-string de-duplication in
    _extract_questions never merges them. The parity gate then demanded one
    capture stage per *line* instead of per question.

    On 2026-09-08 that blocked the client's Electricity_Department campaign
    four times in fifteen minutes: the brief is English plus Telugu plus
    Hindi, so 18-19 real questions were counted as 37 and the gate rejected a
    generator output that was actually correct. Nothing was ever saved.

    Each language states the same question set, so the real count is the
    largest single-script set rather than the sum. This deliberately
    under-counts a brief that asks genuinely different questions in different
    languages; that direction only relaxes a floor check, whereas the old
    direction rejected valid campaigns outright.
    """

    buckets: Dict[str, int] = {}
    for question in questions:
        if not str(question or "").strip():
            continue
        script = _dominant_script(question)
        buckets[script] = buckets.get(script, 0) + 1

    if not buckets:
        return 0

    return max(buckets.values())


def stable_compile_seed(source_text: str) -> int:
    """Return a reproducible Gemini seed for one approved source corpus."""

    return int(
        hashlib.sha256(str(source_text).encode("utf-8")).hexdigest()[:8],
        16,
    ) & 0x7FFFFFFF


# Campaign authoring is a one-time offline job that must write a deep, grounded,
# bilingual flow, so it uses the strongest reasoning model. It deliberately does
# NOT read GEMINI_MODEL: that knob is tuned for the in-call fallback, where
# latency forces a small model (production sets flash-lite), and inheriting it
# silently compiled campaigns with the weakest model on the account. Pinned
# rather than an auto-updating "-latest" alias so recompiling an approved source
# stays reproducible.
#
# Chosen by A/B on a fact-rich renewal brief: gemini-3.7-flash produced 37
# grounded local intents at depth 93/100 in 49s, against 36 intents at 85/100 in
# 143s for gemini-3.1-pro-preview, and is stable rather than preview.
# Rollback: set CAMPAIGN_COMPILE_MODEL to a previous model name.
CAMPAIGN_COMPILE_MODEL_DEFAULT = "gemini-3.7-flash"


def campaign_authoring_model() -> str:
    """Model used to compile and repair campaigns (never the in-call model)."""

    return (
        os.getenv("CAMPAIGN_COMPILE_MODEL", "").strip()
        or CAMPAIGN_COMPILE_MODEL_DEFAULT
    )


def _log_authoring_shortfall(
    phase: str,
    response: Any,
    parsed: Optional[Dict[str, Any]] = None,
) -> None:
    """Explain an unusable authoring response instead of hiding it.

    A response truncated against the output budget (finish_reason MAX_TOKENS,
    which thinking tokens also draw from) and an outright refusal both arrive as
    an empty or partial JSON object. Without the finish reason and the keys that
    did arrive, both looked identical to "Gemini returned an empty campaign
    object", which is not actionable.
    """

    candidates = getattr(response, "candidates", None) or []
    finish_reason = ""
    if candidates:
        finish_reason = str(
            getattr(candidates[0], "finish_reason", "") or ""
        )
    usage = getattr(response, "usage_metadata", None)
    logger.warning(
        "CAMPAIGN_AUTHORING_UNPARSABLE phase=%s finish_reason=%s "
        "prompt_tokens=%s answer_tokens=%s thought_tokens=%s "
        "total_tokens=%s text_chars=%s returned_keys=%s",
        phase,
        finish_reason or "unknown",
        getattr(usage, "prompt_token_count", None),
        getattr(usage, "candidates_token_count", None),
        getattr(usage, "thoughts_token_count", None),
        getattr(usage, "total_token_count", None),
        len(str(getattr(response, "text", "") or "")),
        sorted(parsed.keys()) if isinstance(parsed, dict) else None,
    )


def _requested_dialogue_languages(
    default_language: Optional[str],
    supported_languages: Optional[List[str]],
) -> List[str]:
    """Known dialogue languages a compile request asks for, en/hi included."""

    from .bilingual_dialogue import (
        KNOWN_DIALOGUE_LANGUAGES,
        normalize_dialogue_language,
    )

    requested = []
    for value in [default_language, *(supported_languages or [])]:
        normalized = normalize_dialogue_language(value, fallback="")
        if normalized and normalized not in requested:
            requested.append(normalized)
    for baseline in LOCAL_DIALOGUE_LANGUAGES:
        if baseline not in requested:
            requested.append(baseline)
    return [
        code for code in KNOWN_DIALOGUE_LANGUAGES if code in requested
    ]


def _persona_prompt(voice_gender: str, bot_name: str) -> Tuple[str, str]:
    """(persona requirements block, bot identity name) for the compile prompt."""

    name = str(bot_name or "").strip() or (
        "Arjun" if voice_gender == "male" else "Avni"
    )
    if voice_gender == "male":
        block = f"""MALE BOT PERSONA REQUIREMENTS:
- The bot persona is male and is named {name}.
- In every hi-IN sentence spoken by the bot, use natural masculine Hindi grammar whenever the bot refers to itself.
- Use forms such as: "मैं बात कर रहा हूँ", "मैं बता सकता हूँ", "मैं जोड़ सकता हूँ", "मैं नोट कर देता हूँ", and "मैं आपकी सहायता कर सकता हूँ".
- Never use feminine bot self-reference such as "कर रही हूँ", "बोल रही हूँ", "कर सकती हूँ", "जोड़ सकती हूँ", or "कर देती हूँ".
- Apply this rule to all hi-IN bot content, including bot_by_language, answer_by_language, greetings, FAQs, callbacks, transfer prompts, mandatory statements, and closing stages.
- Do not change the gender of the customer, representative, agent, or any person mentioned in campaign facts.
- Change only the bot's own first-person grammar.
- Keep English and other languages natural and unchanged."""
    else:
        block = f"""FEMALE BOT PERSONA REQUIREMENTS:
- The bot persona is female and is named {name}.
- In every hi-IN sentence spoken by the bot, use natural feminine Hindi grammar whenever the bot refers to itself.
- Use forms such as: "मैं बात कर रही हूँ", "मैं बता सकती हूँ", "मैं जोड़ सकती हूँ", "मैं नोट कर देती हूँ", and "मैं आपकी सहायता कर सकती हूँ".
- Never use masculine bot self-reference such as "कर रहा हूँ", "बोल रहा हूँ", "कर सकता हूँ", "जोड़ सकता हूँ", or "कर देता हूँ".
- Apply this rule to all hi-IN bot content, including bot_by_language, answer_by_language, greetings, FAQs, callbacks, transfer prompts, mandatory statements, and closing stages.
- Do not change the gender of the customer, representative, agent, or any person mentioned in campaign facts.
- Change only the bot's own first-person grammar.
- Keep English and other languages natural and unchanged."""
    block += (
        f'\n- The bot must introduce itself as "{name}" and bot_identity.name '
        f'must be exactly "{name}".'
    )
    return block, name


def _compile_with_gemini(
    campaign_id: str,
    campaign_name: str,
    source_text: str,
    target_languages: Optional[List[str]] = None,
    voice_gender: str = "female",
    bot_name: str = "",
) -> Optional[Dict[str, Any]]:
    if not gemini_backend_ready() or types is None:
        return None

    dialogue_requirements = dialogue_requirements_prompt(
        target_languages or LOCAL_DIALOGUE_LANGUAGES
    )

    persona_prompt, persona_name = _persona_prompt(voice_gender, bot_name)

    depth_prompt = fact_skeleton_prompt(
        extract_fact_skeleton(source_text)
    )
    # Always emitted; the model applies it only to persuasion campaigns per the
    # guard in the block. normalize_depth_content re-checks campaign_type after
    # compile, so a survey never carries a sales objection bank.
    conversational_prompt = conversational_intent_prompt("generic")

    prompt = f"""
You are compiling a client-provided business document into a production
outbound voice-bot campaign.

The client document may be a dialogue script, business brief, survey,
appointment or intake workflow, support procedure, or another campaign.
Build the complete editable conversation flow from its actual objective.
Industry examples and intent banks are optional guidance, not requirements.
Do not manufacture product facts, sales objections, FAQs, or external actions
for a campaign that does not need them. Preserve source questions and identity
where consistent with the operator-selected persona. A fact-light campaign
is valid if it contains enough information to conduct its stated conversation.
For open captures, ask for the actual value in every language; do not route a
bare yes/no as if it were substantive feedback. Keep operational instructions
and social greetings/closings out of business_rules.

CAMPAIGN ID:
{campaign_id}

CAMPAIGN NAME:
{campaign_name}

CLIENT DOCUMENT:
--------------------
{source_text[:40000]}
--------------------

{depth_prompt}

{conversational_prompt}

{dialogue_requirements}

{persona_prompt}

Return one valid JSON object only, without markdown:

{{
  "campaign_id": "{campaign_id}",
  "campaign_name": "{campaign_name}",
  "status": "DRAFT",
  "campaign_type": "offer|collection|survey|grievance_feedback|service|generic",
  "objective": "purpose of the call",
  "default_language": "en-IN|hi-IN|te-IN|ta-IN|kn-IN|ml-IN",
  "supported_languages": ["en-IN"],
  "bot_identity": {{
    "name": "{persona_name}",
    "company": "organization from the source",
    "purpose": "reason for the call"
  }},
  "customer_variables": {{
    "customer_name": ""
  }},
  "business_rules": [
    "material customer-facing approved fact that must also be spoken"
  ],
  "mandatory_statements": [
    "statement that must be spoken"
  ],
  "prohibited_claims": [
    "claim the bot must not make"
  ],
  "safety_rules": [
    "Never ask for OTP, PIN, CVV, password, UPI PIN, or full card number."
  ],
  "local_intents": {{
    "campaign_specific_intent": {{
      "description": "what the customer means",
      "phrases": [
        "short customer phrase"
      ],
      "priority": 80,
      "answer": "short approved English answer from the client document",
      "answer_by_language": {{
        "en-IN": "short approved English answer from the client document",
        "hi-IN": "क्लाइंट दस्तावेज़ पर आधारित संक्षिप्त स्वीकृत हिंदी उत्तर"
      }},
      "resume_after_answer": true
    }}
  }},
  "faq": {{
    "faq_key": {{
      "keywords": [
        "customer wording in each supported language"
      ],
      "answer": "short factual English answer from the source",
      "answer_by_language": {{
        "en-IN": "short factual English answer from the source",
        "...": "one key per language listed in the dialogue requirements"
      }}
    }}
  }},
  "stages": {{
    "greeting": {{
      "bot": "exact short English line the bot speaks",
      "bot_by_language": {{
        "en-IN": "exact short English line the bot speaks",
        "...": "one key per language listed in the dialogue requirements, in that language's native script"
      }},
      "next": "next_stage",
      "routes": {{
        "affirm": "next_stage",
        "negate": "wrong_person",
        "callback": "callback_request"
      }},
      "choices": {{
        "affirm": {{
          "phrases": [
            "context-specific way the caller may accept THIS stage's question",
            "इस चरण के प्रश्न को स्वीकार करने का स्वाभाविक हिंदी तरीका"
          ]
        }}
      }},
      "capture": "field_name_when_this_stage_asks_for_a_value_else_null",
      "answer_type": "open|binary|menu (required whenever capture is set)",
      "answer_format": "pincode|mobile|date|count|measure|free (open answers only)",
      "action": "speak|capture_answer|capture_callback|end_call|transfer",
      "end": false,
      "transfer": false
    }}
  }},
  "review_warnings": []
}}

Rules:

1. Use only facts in the source. Do not invent prices, dates,
   eligibility, benefits, discounts, approvals, guarantees,
   charges, or outcomes.

2. Generate the full end-to-end flow. Every stage must contain
   the exact local sentence the bot should speak.

2A. Every non-terminal stage must have a valid "next" stage or at least one
    valid route. The greeting must route an affirmative identity response into
    main_pitch, and the flow from greeting must be able to reach an end_call or
    transfer stage. Never emit a spoken stage with no way to continue.

2B. ANY STAGE THAT ASKS THE CALLER FOR A VALUE MUST STORE IT. Set
    "action": "capture_answer", "capture" to the field name the answer belongs
    in (for example "customer_full_name", "delivery_pincode",
    "appliance_model"), and "answer_type" to "open" for a value in the
    caller's own words, "binary" for yes/no, or "menu" when you also define
    one named bucket per option in "choices". "listen" is NOT a valid action.
    A stage that asks a question with "capture": null throws the answer away
    and then asks the same question again forever, because there is no
    captured value for any route to act on.

2C. When an open answer has a fixed shape, say so in "answer_format":
    "pincode" (six digits), "mobile" (ten digits), "date", "count" (how
    many), or "measure" (a number with a unit such as litres). The value is
    then taken out of the sentence instead of the sentence being stored
    whole, and a reply that does not contain one is not mistaken for an
    answer. Use "free" or omit it for names, addresses and comments.

2D. A survey question about something that already happened must offer the
    caller a way to say they do not know. Add a "dont_know" bucket to
    "choices" with phrases for not remembering, route it to the next
    question, and name the option in the spoken sentence. Without it a
    caller who does not remember has no answer that fits, and the question
    repeats: PM-KISAN's channel menu offered portal, seva kendra and
    district officer only, and "मुझे याद नहीं" matched none of them.

3. Ask only one question per stage.

4. Add identity confirmation, permission, explanation or survey
   questions, objections, callback, transfer confirmation,
   transfer, and endings where they apply.

5. For surveys, create one stage per question, capture every
   answer, and preserve stated yes/no branches and skip logic.

6. The currently supported call-time placeholders are
   {{customer_name}}, {{customer_id}}, {{campaign_name}}, {{bot_name}},
   {{district_name}}, {{caller_number}}, and {{destination_number}}. Other
   placeholders may be used only when a non-empty fixed value is included in
   customer_variables. Never create an unresolved placeholder.

6A. PRERECORDABLE STAGE TEXT. Audio for stage lines without placeholders is
    pre-recorded and plays instantly; a placeholder anywhere in the line
    forces slow live synthesis of the whole line. Therefore keep every
    placeholder inside its own SHORT sentence and keep the long
    informational sentences fully static. For the greeting, put the
    personalized address in a short first sentence ("नमस्ते {{customer_name}}
    जी।") and the full campaign introduction in the following static
    sentences. Never weave a placeholder into a long sentence.

7. Create only campaign-specific business local intents. Universal
   yes/no, callback, repeat, stop/DNC, transfer, identity,
   wrong-person, and language intents are supplied by the application.

7F. For each stage that has an affirm, negate, or callback route, add a
    "choices" entry giving natural, context-specific example replies for that
    route in both English and Hindi. These are the ways a caller would answer
    THIS stage's question (for an identity question: "yes speaking", "जी बोल
    रही हूँ"; for a permission question: "please go ahead", "जी बताइए"). Do not
    restate the plain "yes"/"no"/"call me later" universals; the application
    already matches those. Keep only wordings that fit the stage's own question.

7F-2. DEPTH. Every choices bucket must carry 12 to 20 distinct phrases,
    spread across English, Hinglish (Latin script), and the native script of
    every language in the dialogue requirements. Cover echo-style replies that
    repeat words of the question ("हो रही है" for "क्या बात हो रही है?"),
    partial answers, polite forms, and rural colloquial variants. Each phrase
    is 2 to 8 words. A thin bucket forces a slow LLM round-trip on a live
    call, so depth here is a correctness requirement, not decoration.

7F-1. If a question offers the caller a choice between two or more named
    options, do NOT put them under "affirm" or "negate". Give each option its
    own bucket, named after the answer itself, because the bucket name is what
    gets recorded as the caller's answer. For "was the process easy or
    difficult?" use "easy" and "difficult". For "portal, service centre, or
    district officer?" use "portal", "csc", "district_officer". Putting
    several options in one bucket makes every caller record the same answer
    and destroys the survey data. Bucket names must be lowercase ASCII
    identifiers; the caller-facing wordings go in "phrases".

7A. For every campaign-specific informational intent that can be
    answered from the approved client document, include:
    - a clear description,
    - several natural English phrases,
    - Hinglish phrases where appropriate,
    - Devanagari Hindi phrases where appropriate,
    - priority between 75 and 90,
    - answer,
    - answer_by_language for en-IN and hi-IN,
    - resume_after_answer=true.

7B. The local-intent answer must use only facts explicitly present
    in the client document. Never invent an amount, percentage,
    eligibility rule, date, benefit, charge, approval, guarantee,
    validity period, service condition, or other business fact.

7C. Generate useful wording variations for the same meaning.
    Example only:
      "interest rate"
      "what is the interest rate"
      "what rate applies"
      "rate kya hai"
      "interest kitna hai"
      "ब्याज कितना है"

    Do not copy this example into unrelated campaigns.

7D. Use local intents for frequently asked campaign questions so
    normal calls can answer without Gemini at runtime. Examples of
    intent categories may include price, rate, amount, eligibility,
    tenure, validity, benefit, service date, process, charges,
    exclusions, product details, or other facts actually present in
    the uploaded client document.

7E. Do not create a local answer when the source does not contain
    enough information to answer safely. Such questions must remain
    eligible for the grounded runtime fallback.

7G. OBJECTION HANDLING. For offer, collection, service, and generic
    that actually seek to persuade, author relevant objection intents listed in the
    OPTIONAL CAMPAIGN-RELEVANT CONVERSATIONAL LOCAL INTENTS block as a local_intent. Each
    rebuttal must:
    - acknowledge the caller's concern respectfully first,
    - persuade using only the value proposition, continuity, peace of mind,
      and risk already implied by the client source - never invent a number,
      price, discount, percentage, guarantee, benefit, waiver, or eligibility
      rule that is not in the source,
    - stay within prohibited_claims and never pressure or shame the caller,
    - close with a soft, single check-in that leaves the decision to the
      caller (for example "shall I go ahead and share the details?").
    Skip this bank for any non-persuasive campaign, including surveys and grievance feedback.

7H. EMPATHY AND SERVICE. Author relevant empathy intents from list A of the same
    block. The answer must sincerely acknowledge the grievance, then offer the
    campaign's approved safe next step (a verified human handoff or the
    stated care channel). Do not invent compensation, timelines, or outcomes.
    Skip unrelated empathy intents for any campaign. For surveys and grievance
    feedback, consider relevant list C intents instead. Without that exemption a farmer
    feedback survey was compiled with service_bad_experience,
    service_complaint, service_already_done and service_too_many_calls -
    retail service-desk intents, ungrounded in the document, and no answer
    to anything the caller actually asked.

7H1. SURVEY EXPLANATION (survey and grievance_feedback only). Author relevant
    intents in list C. These are the questions people ask when an
    institution rings them: what this is for, who is calling, how you got
    my number, will this actually help, when will my matter be resolved,
    is what I say confidential, how long will this take, who reads my
    answers. Answer each from the campaign's approved fields. Never promise
    that answering resolves the caller's matter and never state a date the
    source does not give.

7H2. PROCESS GUIDANCE AND UPGRADES. For every intent in list B that the client
    document actually describes, author a local_intent that walks the caller
    through the real steps in order, in plain spoken language, one step at a
    time. Name only channels, portals, apps, documents, and timelines that
    appear in the source. Skip any list B intent the document does not cover -
    an omitted process intent is correct; an invented one is a defect. Aim for
    the full set the document supports so the bot handles how-to questions
    without the LLM.

7I. CONVERSATIONAL SPACE AND CHECK-INS. The flow must breathe. Never put more
    than 35 factual words into one pitch stage. Split a longer pitch into
    main_pitch, main_pitch_part_2, main_pitch_part_3, and so on. Every
    intermediate part must end with a single short permission check such as
    "Would you like me to continue?" and route affirm to the next pitch part;
    preserve callback, DNC, objection, and transfer routes at every part. After
    the final pitch part, and after any answered question, the bot must leave space and
    invite the caller with a short check-in such as "Is there anything you'd
    like to ask about this?" / "क्या इस बारे में आप कुछ पूछना चाहेंगे?" before
    moving on. Keep every spoken turn short and one idea at a time so the
    caller can interject; never stack two questions in one turn. Add a
    dedicated check_in stage (action "speak") between the pitch and the
    close, routing affirm back into the pitch/answer flow and negate to the
    closing.

7J. WARM CLOSE. The closing stage must thank the caller by acknowledging
    their time, confirm the agreed next step if any, and invite them to reach
    out again - a complete, unhurried ending, not an abrupt hang-up.

8. Every route target and next target must exist in stages.

9. Never ask for or repeat OTP, PIN, CVV, password,
   verification code, UPI PIN, or full card details.

10. Never create a stage that requests OTP, PIN, CVV, password,
    verification code, UPI PIN, or complete card details. Put the unsafe
    request in prohibited_claims and replace it with a verified human-agent
    handoff. When this safe replacement is complete, do not add a review
    warning merely because the original document contained that request.

11. A transfer request must go to transfer_confirmation before
    transfer.

12. Keep spoken lines concise and natural for a phone call.

13. Never put authoring instructions or operational directions in a
    stage "bot" value. Forbidden examples include "greet the customer",
    "use customer_name", "introduce the purpose", "explain the offer",
    "if the customer", "capture the callback", and "offer to connect".
    A "bot" value must contain only words that may be spoken aloud to
    the customer.

14. For offer, collection, service, and generic campaigns, create a
    main_pitch stage. Its bot text must clearly state the actual approved
    product, service, offer, payment, or campaign facts from the client
    document. Do not replace those facts with a generic promise that a
    representative will explain them later.

15. Put only the core approved facts that the bot actually speaks during the
    main conversation into business_rules. Use wording close enough to the
    spoken dialogue for deterministic validation. Put secondary facts in FAQ
    answers or later stages instead of business_rules. Preserve amounts,
    percentages, dates, validity periods, eligibility, limits, charges, and
    exclusions accurately. Put internal operating constraints in safety_rules
    or prohibited_claims, not in business_rules.

16. Always include callback_request, callback_saved, not_interested,
    stop_dnc, wrong_person, transfer_confirmation, transfer, and closing
    stages. transfer_confirmation must route affirm to transfer. Callback,
    DNC, wrong-person, and closing outcomes must end correctly.
    callback_request must have action "capture_callback", capture
    "callback_time", and next "callback_saved". transfer must have action
    "transfer" and transfer true. callback_saved, not_interested, stop_dnc,
    wrong_person, and closing must have action "end_call" and end true.

17. The greeting must use {{customer_name}}. Customer identity values are
    supplied at call time through SIP headers; never invent a customer name,
    customer ID, amount, due date, or other customer-specific value.

17A. The greeting must be ONE short sentence of address plus ONE identity
    question, and nothing else. Hard limit: 14 words AND 90 characters in
    every language. Devanagari and other Indic scripts speak far slower than
    English per word, so count characters too.
    Correct: "नमस्ते {{customer_name}} जी। क्या मेरी बात {{customer_name}} जी से
    हो रही है?" / "Namaste {{customer_name}} ji. Am I speaking with
    {{customer_name}} ji?"
    Wrong (this is the failure being corrected): "नमस्ते {{customer_name}} जी।
    यह प्रधानमंत्री किसान सम्मान निधि, कृषि एवं किसान कल्याण मंत्रालय की ओर से
    एक स्वचालित कॉल है। क्या मेरी बात {{customer_name}} जी से हो रही है?"
    Who is calling, which organization, that the call is automated, and why —
    all of it belongs in the stage AFTER identity is confirmed, never in the
    greeting. Any regulatory or mandatory disclosure goes there too; it is
    still spoken on every call, just after the caller has said hello back.
    MOVED, NOT DROPPED. If the source script says the call is automated,
    recorded, or pre-recorded, the stage after the greeting must still say so,
    and must still name the organization in full as the source names it. Do
    not compress "an automated call from PM-KISAN, Ministry of Agriculture and
    Farmers Welfare" into "a call from PM-KISAN, Ministry of Agriculture":
    dropping "automated" or half the ministry name is a compliance failure,
    not a shortening. Put the disclosure in its own short sentence.

17A-2. THE STAGE AFTER THE GREETING IS ALSO A BUDGET. It carries the
    disclosure, so it gets more room than the greeting — but only exactly two
    short sentences: the disclosure, then the stage's own question. Hard limit
    28 words and 170 characters in every language. Cut every sentence that
    explains why you are calling, what the survey will cover, or how long it
    takes: the caller learns that by being asked. A first regeneration wrote
    "धन्यवाद। यह ... स्वचालित कॉल है। योजना से जुड़े आपके अनुभव को जानने के लिए
    हम कुछ प्रश्न पूछना चाहते हैं। क्या आप {{district_name}} ज़िले से हैं?" —
    39 words, ~16 seconds, and 27% of connected calls died inside it, which
    was worse than the long greeting it replaced. Drop the middle sentence.
    Reason: the caller has just picked up an unexpected call. Every second
    before they are asked something is a second they spend saying "हेलो?" or
    hanging up. A 29-word Hindi greeting measured 12 seconds of speech and
    37% of connected calls died inside it.

17B. Never address the caller with a gendered honorific: no "सर", "साहब",
    "मैडम", "sir" or "madam". The call list is mixed and the bot cannot know
    the caller's gender. Write "धन्यवाद।", not "धन्यवाद सर।".

17C. Only {{customer_name}}, {{customer_id}}, {{campaign_name}},
    {{district_name}}, {{caller_number}} and {{destination_number}} are
    delivered at call time.
    Any other placeholder must have a real fixed value in customer_variables
    that makes sense for every caller. Never fill one with a pronoun such as
    "आपके" or "your" — spoken aloud that becomes "are you from your
    district?". If the value genuinely varies per caller and is not in the
    list above, ask it as an open question instead.
    Equally, never write a possessive stand-in in place of a placeholder:
    "अपने पंजीकृत ज़िले से" ("from your registered district") is the same
    unanswerable question written longhand. When the campaign needs the
    caller's district, ask "क्या आप {{district_name}} ज़िले से हैं?" and route
    it as a yes/no confirmation — the real district is delivered at call time,
    so the caller can simply confirm it.

17D. For a survey, add a "precondition_not_met" stage with action "end_call"
    and end true, and route to it from the first question whose answer shows
    the survey does not apply to this caller (for example, they never filed
    the grievance being surveyed). Without it, such a caller is walked through
    every question and their refusals are recorded as answers.

17E. Every stage that captures an answer must declare "answer_type" as
    exactly one of: "open" (a value must be spoken, e.g. a district name),
    "binary" (an explicit yes/no question), or "menu" (the caller picks one
    of the enumerated options). A "menu" stage must define one named choice
    bucket per option offered; a "binary" stage must actually offer yes/no
    in its wording. The runtime uses answer_type to decide whether a bare
    "haan ji" may advance the stage, so a wrong label corrupts survey data.

17F. A binary stage records only "affirm" or "negate". So if the stage's
    capture slot is meant to hold the caller's OWN WORDS -- a suggestion,
    reason, feedback, comment, name, district, place, time, amount, or an
    "other, please specify" -- the stage MUST be answer_type "open" and MUST
    be worded as an open question. Ask "आपका क्या सुझाव है?" / "What is your
    suggestion?", never "क्या आपका कोई सुझाव है?" / "Do you have a
    suggestion?". The yes/no form can only ever record THAT a suggestion
    exists, never WHAT it was, so the survey's open question collects
    nothing. This is a real defect that shipped: a suggestion stage was
    labelled binary and every caller's suggestion was discarded.

    This does NOT apply to a slot holding a yes/no ABOUT one of those
    things. district_confirmed, received_sms, and callback_requested are
    flags, so their stages stay "binary" and keep their yes/no wording.
    Judge by what the slot stores, not by the noun in its name. Do not turn
    "क्या आप Kurda ज़िले से हैं?" into an open question.

17G. A stage that returns the caller to a confirmation stage must be able to
    change what that confirmation asks about. If a summary stage asks "have
    I captured your details correctly?" and routes "negate" to a correction
    stage, the correction stage MUST be answer_type "menu" with one bucket
    per correctable field, and each bucket MUST route to a stage that
    collects that one field again.

    Those re-collection stages must be SEPARATE stages that go straight back
    to the summary -- "recapture_pincode" with next set to the summary
    stage -- not the original questions. The original questions carry the
    rest of the questionnaire in their "next", so routing a correction into
    them makes a caller who wants one field changed answer every question
    that follows it as well. Correcting the first field would re-ask all of
    them, which is restarting the call, not correcting it.

    A correction stage that only records free text and goes back to the
    summary is worse still: it can never converge, because the field it was
    told about is still wrong, the summary asks again, the caller says no
    again, and the two cycle until the caller hangs up. This shipped, and
    callers who had answered all eleven questions were trapped at the end of
    the call.

    If the fields cannot be re-collected, do not offer a correction stage at
    all -- route "negate" to a callback so a human can fix the record.

18. If the source does not contain enough approved facts to write a real
    customer-facing main pitch, do not invent them. Add a clear item to
    review_warnings explaining which information is missing. Do not create
    review warnings for normal paraphrasing, safe removal of credential
    requests, or secondary information placed in FAQ answers.
"""

    client = make_authoring_gemini_client()
    if client is None:
        return None
    compile_seed = stable_compile_seed(source_text)

    for attempt in range(1, 3):
        try:
            response = (
                client.models.generate_content(
                    model=campaign_authoring_model(),
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        # Recompiling the same approved source must not produce
                        # a different stage graph on every deployment.
                        seed=compile_seed + attempt - 1,
                        response_mime_type=(
                            "application/json"
                        ),
                    ),
                )
            )

            compiled = parse_json_object(
                response.text or "{}"
            )

            if compiled and compiled.get("stages"):
                return compiled

            # Accepting a stage-less result silently degrades the campaign to
            # the generic fallback flow, which then fails validation with
            # misleading errors. Spend the retry attempt instead.
            _log_authoring_shortfall("compile", response, compiled)
            raise ValueError(
                "Gemini returned a campaign without a stage graph."
            )

        except Exception as exc:
            logger.warning(
                "Campaign compilation attempt %s/2 failed: %r",
                attempt,
                exc,
            )

    return None


def repair_compiled_campaign(
    campaign_id: str,
    campaign_name: str,
    source_text: str,
    current_config: Dict[str, Any],
    validation_errors: List[str],
    repair_attempt: int = 1,
    validation_warnings: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Repair a Gemini campaign that failed strict validation.

    The repaired result must still pass server validation before approval.

    validation_warnings carries the advice that does not block approval --
    depth gaps, a missing did-not-apply bucket, ungrounded numbers. These
    were computed for a human reviewer and never sent back to the model, so
    nothing ever acted on them and no campaign improved by itself
    (2026-09-07). They are labelled separately from errors so the model does
    not trade a correct campaign for a tidier one.
    """

    if not gemini_backend_ready() or types is None:
        return None

    errors_json = json.dumps(
        list(validation_errors or []),
        ensure_ascii=False,
        indent=2,
    )

    # Stages first: the deepened intent and FAQ banks run past 60k characters
    # on their own, so in key order the prompt cut-off removed every stage and
    # the model rebuilt the flow blind -- stages with no text, routes the
    # engine cannot take, main_pitch gone (BANNERBUZZ_DEALER_WINBACK_UAT_001,
    # 2026-10-22: 3 errors became 65, then 82).
    current = dict(current_config or {})
    leading_keys = (
        "stages",
        "business_rules",
        "mandatory_statements",
        "prohibited_claims",
        "fact_skeleton",
    )
    ordered_config = {
        key: current[key] for key in leading_keys if key in current
    }
    ordered_config.update(
        (key, value)
        for key, value in current.items()
        if key not in ordered_config
    )
    config_json = json.dumps(
        ordered_config,
        ensure_ascii=False,
        indent=2,
    )

    warnings_block = ""
    if validation_warnings:
        warnings_json = json.dumps(
            list(validation_warnings),
            ensure_ascii=False,
            indent=2,
        )
        warnings_block = f"""
ADVISORY FINDINGS (these do not block approval):
{warnings_json}

Address these as well where the client document supports it. They are
advice, not failures: never invent a fact, drop a required stage, or break
anything listed under VALIDATION ERRORS in order to satisfy one. If the
document does not support a fix, leave that finding alone.
"""

    prompt = f"""
Repair this generated outbound voice-bot campaign.

Return the complete corrected JSON object only.
Do not return markdown or explanations.

CAMPAIGN ID:
{campaign_id}

CAMPAIGN NAME:
{campaign_name}

ORIGINAL CLIENT DOCUMENT:
--------------------
{str(source_text or "")[:40000]}
--------------------

VALIDATION ERRORS:
{errors_json}
{warnings_block}
CURRENT CAMPAIGN JSON:
{config_json[:200000]}

Repair rules:

1. Correct every validation error.
2. Do not delete approved facts merely to pass validation.
3. Use only facts from the original client document.
4. Every business_rules fact must appear naturally in main_pitch
   or another reachable spoken stage.
5. Exclusions, charges and approval requirements must be spoken.
6. Preserve exact dates, amounts, percentages and eligibility rules.
7. Preserve callback, DNC, transfer confirmation, transfer and endings.
8. Provide natural English and Hindi bot_by_language dialogue.
9. Provide English and Hindi FAQ answers where applicable.
9C. Repair every non-terminal dead end. Each spoken stage must have a valid
    next stage or route; greeting must reach main_pitch, and every branch must
    be able to reach an end_call or transfer stage.
9D. Split a pitch longer than 35 factual words across main_pitch,
    main_pitch_part_2, and further parts. Each intermediate part asks whether
    to continue and routes affirm to the next part while preserving callback,
    DNC, objection, and transfer routes.
9A. Preserve campaign-specific local intent answers, including
    answer, answer_by_language, and resume_after_answer. Local
    answers must remain grounded only in the original client document.
9B. For every fact_skeleton entry, preserve its exact intent key,
    source_refs, en-IN + hi-IN answers, and at least 8 distinct English,
    Hinglish, and Devanagari customer phrases.
10. Preserve the {{customer_name}} runtime placeholder.
11. Never request OTP, PIN, CVV, password, UPI PIN,
    verification code or complete card details.
12. Keep compiled_by as gemini.

Repair attempt:
{max(int(repair_attempt), 1)}
"""

    try:
        client = make_authoring_gemini_client()

        response = client.models.generate_content(
            model=campaign_authoring_model(),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.05,
                response_mime_type="application/json",
            ),
        )

        repaired = parse_json_object(
            response.text or "{}"
        )

        if not repaired:
            _log_authoring_shortfall("repair", response)
            raise ValueError(
                "Gemini returned an empty repair object."
            )

        repaired["compiled_by"] = "gemini"
        repaired["compile_repair_attempt"] = max(
            int(repair_attempt),
            1,
        )

        return _normalize_campaign_config(
            campaign_id,
            campaign_name,
            repaired,
            str(source_text or ""),
        )

    except Exception as exc:
        logger.warning(
            "Campaign repair attempt %s failed for %s: %r",
            repair_attempt,
            campaign_id,
            exc,
        )

        return None


def _build_fallback_config(
    campaign_id: str,
    campaign_name: str,
    source_text: str,
) -> Dict[str, Any]:
    campaign_type = _infer_campaign_type(
        source_text
    )

    language = _infer_language(
        source_text
    )

    summary = _source_summary(
        source_text
    )

    questions = _extract_questions(
        source_text
    )

    stages: Dict[str, Dict[str, Any]] = {
        "greeting": {
            "bot": (
                "Hello, am I speaking with "
                "{customer_name}?"
            ),
            "next": "permission",
            "routes": {
                "affirm": "permission",
                "negate": "wrong_person",
            },
        },
        "permission": {
            "bot": (
                f"I am calling regarding "
                f"{campaign_name}. "
                "Is this a convenient time "
                "to speak?"
            ),
            "next": "main_pitch",
            "routes": {
                "affirm": "main_pitch",
                "negate": "callback_request",
                "callback": "callback_request",
            },
        },
    }

    if (
        campaign_type
        in {
            "survey",
            "grievance_feedback",
        }
        and questions
    ):
        stages["permission"][
            "next"
        ] = "question_1"

        stages["permission"][
            "routes"
        ]["affirm"] = "question_1"

        for index, question in enumerate(
            questions,
            start=1,
        ):
            next_stage = (
                f"question_{index + 1}"
                if index < len(questions)
                else "closing"
            )

            stages[
                f"question_{index}"
            ] = {
                "bot": question,
                "next": next_stage,
                "routes": {},
                "capture": (
                    f"answer_{index}"
                ),
                "action": "capture_answer",
            }

    else:
        # Never speak source instructions directly to the customer.
        # The source may contain internal directions such as "Greet the
        # customer" or "Explain the approved product information".
        stages["main_pitch"] = {
            "bot": (
                f"This call is about {campaign_name}. "
                "A representative can provide the approved "
                "product or service information and answer "
                "your questions. Are you interested in "
                "learning more?"
            ),
            "next": "interest_check",
            "routes": {
                "affirm": "interest_check",
                "negate": "not_interested",
                "callback": "callback_request",
                "transfer_request": (
                    "transfer_confirmation"
                ),
            },
        }

        stages["interest_check"] = {
            "bot": (
                "Would you like me to connect you "
                "to a representative?"
            ),
            "routes": {
                "affirm": "transfer",
                "negate": "not_interested",
                "callback": "callback_request",
                "transfer_request": "transfer",
            },
        }

    stages["closing"] = {
        "bot": "Thank you for your time.",
        "end": True,
        "action": "end_call",
    }

    # Studio's labelled brief distinguishes dialogue from operator directions.
    fields = {}
    for line in source_text.splitlines():
        label, separator, value = line.partition(":")
        if separator and value.strip():
            fields[label.strip().casefold()] = value.strip()

    greeting = fields.get("greeting", "")
    if greeting and re.match(r"^(hello|hi\b|good (morning|afternoon|evening)|namaste|नमस्ते)", greeting, re.I):
        stages["greeting"]["bot"] = greeting
        if re.search(r"(good|convenient|right) time", greeting, re.I):
            # The opening already asks permission. A refusal requests a callback.
            stages["greeting"]["next"] = stages["permission"]["next"]
            stages["greeting"]["routes"] = dict(stages["permission"]["routes"])
            del stages["permission"]

    company = fields.get("company", "")
    if not company:
        match = re.search(r"\bfrom ([^.!?\n]+)[.!?]", greeting)
        company = match.group(1).strip() if match else "the organization"
    if fields.get("discovery") and "main_pitch" in stages:
        discovery = fields["discovery"]
        stages["main_pitch"] = {
            "bot": discovery if discovery.endswith("?") else "What would you like help with today?",
            "capture": "customer_need", "action": "capture_answer",
            "next": "interest_check", "routes": {"callback": "callback_request"},
        }
        if fields.get("callback"):
            stages["interest_check"] = {
                "bot": "Would you like someone to call you back?",
                "routes": {"affirm": "callback_request", "callback": "callback_request", "negate": "not_interested"},
            }
    closing = fields.get("closing", fields.get("end", ""))
    if re.match(r"^(thank you|thanks|goodbye)\b", closing, re.I):
        stages["closing"]["bot"] = closing

    return {
        "campaign_id": campaign_id,
        "campaign_name": campaign_name,
        "status": "DRAFT",
        "campaign_type": campaign_type,
        "fallback_revision": 2,
        "objective": fields.get("goal") or fields.get("objective") or (
            f"Conduct the "
            f"{campaign_name} campaign."
        ),
        "default_language": language,
        "supported_languages": [
            language
        ],
        "bot_identity": {
            "name": fields.get("agent", "Avni"),
            "company": company,
            "purpose": campaign_name,
        },
        "customer_variables": {
            "customer_name": "",
        },
        "business_rules": [fields["approved business description"]] if fields.get("approved business description") else [],
        "mandatory_statements": [],
        "prohibited_claims": [],
        "safety_rules": [
            (
                "Never ask for OTP, PIN, CVV, "
                "password, UPI PIN, or full "
                "card number."
            ),
            (
                "Use only facts in the approved "
                "campaign configuration."
            ),
        ],
        "local_intents": {},
        "faq": {},
        "stages": stages,
        "compiled_by": (
            "deterministic_fallback"
        ),
        "review_warnings": [
            (
                "Gemini compilation was unavailable. "
                "Review the generated flow before "
                "approval."
            )
        ],
    }


def _spoken_sentences(text: str) -> List[str]:
    """Split phone dialogue at sentence boundaries without losing punctuation."""

    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if not value:
        return []
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?।॥])\s+", value)
        if part.strip()
    ]


def _balanced_spoken_chunks(text: str, count: int) -> List[str]:
    """Create exactly ``count`` ordered chunks, preferring sentence boundaries."""

    sentences = _spoken_sentences(text)
    if count <= 1 or not sentences:
        return [str(text or "").strip()]

    # If a translation has fewer sentences than the source language, split its
    # longest sentence at a comma before falling back to an even word boundary.
    while len(sentences) < count:
        longest_index = max(
            range(len(sentences)),
            key=lambda index: len(sentences[index].split()),
        )
        longest = sentences.pop(longest_index)
        clauses = [
            clause.strip()
            for clause in re.split(r"(?<=[,;:])\s+", longest)
            if clause.strip()
        ]
        if len(clauses) < 2:
            words = longest.split()
            midpoint = max(1, len(words) // 2)
            clauses = [
                " ".join(words[:midpoint]),
                " ".join(words[midpoint:]),
            ]
        sentences[longest_index:longest_index] = clauses

    total_words = sum(len(sentence.split()) for sentence in sentences)
    chunks: List[str] = []
    cursor = 0
    words_remaining = total_words
    for chunk_index in range(count):
        chunks_remaining = count - chunk_index
        if chunks_remaining == 1:
            chunks.append(" ".join(sentences[cursor:]).strip())
            break

        target_words = max(1, round(words_remaining / chunks_remaining))
        selected: List[str] = []
        selected_words = 0
        # Leave at least one sentence for every remaining chunk.
        max_cursor = len(sentences) - (chunks_remaining - 1)
        while cursor < max_cursor:
            sentence = sentences[cursor]
            sentence_words = len(sentence.split())
            if (
                selected
                and selected_words + sentence_words > target_words
                and abs(target_words - selected_words)
                <= abs(
                    target_words
                    - (selected_words + sentence_words)
                )
            ):
                break
            selected.append(sentence)
            selected_words += sentence_words
            cursor += 1
        if not selected:
            selected = [sentences[cursor]]
            selected_words = len(selected[0].split())
            cursor += 1
        chunks.append(" ".join(selected).strip())
        words_remaining -= selected_words
    return chunks


def _pitch_segment_count(stage: Dict[str, Any]) -> int:
    dialogue = dict(stage.get("bot_by_language") or {})
    dialogue.setdefault("en-IN", str(stage.get("bot") or ""))
    longest_words = max(
        (len(str(text or "").split()) for text in dialogue.values()),
        default=0,
    )
    return max(
        1,
        (longest_words + PITCH_SEGMENT_MAX_WORDS - 1)
        // PITCH_SEGMENT_MAX_WORDS,
    )


def add_pitch_interactions(config: Dict[str, Any]) -> int:
    """Split a long main pitch into short, caller-controlled stages.

    The transformation is deterministic and idempotent so it upgrades restored
    campaigns as well as newly compiled ones. Intermediate affirmative replies
    continue the explanation; explicit link, callback, DNC, objection, and
    transfer requests retain the campaign's original behavior.
    """

    stages = config.get("stages")
    if not isinstance(stages, dict):
        return 0
    main_pitch = stages.get("main_pitch")
    if not isinstance(main_pitch, dict):
        return 0
    if any(name.startswith(PITCH_SEGMENT_PREFIX) for name in stages):
        return int(
            (config.get("pitch_interaction") or {}).get("segment_count")
            or 1
        )

    segment_count = _pitch_segment_count(main_pitch)
    if segment_count <= 1:
        return 1

    dialogue = dict(main_pitch.get("bot_by_language") or {})
    dialogue.setdefault("en-IN", str(main_pitch.get("bot") or ""))
    while True:
        dialogue_chunks = {
            language: _balanced_spoken_chunks(text, segment_count)
            for language, text in dialogue.items()
        }
        longest_spoken_turn = max(
            (
                len(
                    (
                        chunk
                        + (
                            " " + _pitch_check_in(language, index)
                            if index < segment_count - 1
                            else ""
                        )
                    ).split()
                )
                for language, chunks in dialogue_chunks.items()
                for index, chunk in enumerate(chunks)
            ),
            default=0,
        )
        if longest_spoken_turn <= PITCH_STAGE_MAX_WORDS:
            break
        segment_count += 1
    original_routes = dict(main_pitch.get("routes") or {})
    original_next = main_pitch.get("next")
    original_choices = main_pitch.get("choices")

    segment_names = [
        "main_pitch",
        *(
            f"{PITCH_SEGMENT_PREFIX}{index}"
            for index in range(2, segment_count + 1)
        ),
    ]
    for index, stage_name in enumerate(segment_names):
        is_final = index == segment_count - 1
        segment = dict(main_pitch)
        segment_dialogue: Dict[str, str] = {}
        for language, chunks in dialogue_chunks.items():
            spoken = chunks[index]
            if not is_final:
                check_in = _pitch_check_in(language, index)
                spoken = f"{spoken} {check_in}".strip()
            segment_dialogue[language] = spoken

        segment["bot_by_language"] = segment_dialogue
        segment["bot"] = (
            segment_dialogue.get("en-IN")
            or next(iter(segment_dialogue.values()), "")
        )
        segment["action"] = "speak"
        segment["end"] = False
        segment["transfer"] = False

        if is_final:
            segment["routes"] = original_routes
            if original_next:
                segment["next"] = original_next
            else:
                segment.pop("next", None)
            if original_choices:
                segment["choices"] = original_choices
        else:
            routes = dict(original_routes)
            routes["affirm"] = segment_names[index + 1]
            segment["routes"] = routes
            segment["next"] = segment_names[index + 1]
            segment["choices"] = {
                "affirm": [
                    "please continue",
                    "go ahead",
                    "जी बताइए",
                    "आगे बताइए",
                ],
                "negate": [
                    "that is enough",
                    "no more details",
                    "इतना काफी है",
                ],
            }
        stages[stage_name] = segment

    config["pitch_interaction"] = {
        "segment_count": segment_count,
        "max_words": PITCH_SEGMENT_MAX_WORDS,
        "check_in_after_each_intermediate_segment": True,
    }
    return segment_count


def _normalize_stages(
    value: Any,
) -> Dict[str, Dict[str, Any]]:
    if isinstance(value, dict):
        raw_items = list(
            value.items()
        )

    elif isinstance(value, list):
        raw_items = [
            (
                item.get("name")
                or item.get("stage")
                or f"stage_{index}",
                item,
            )
            for index, item in enumerate(
                value,
                start=1,
            )
            if isinstance(item, dict)
        ]

    else:
        raw_items = []

    stages: Dict[
        str,
        Dict[str, Any],
    ] = {}

    for index, (
        raw_name,
        raw_stage,
    ) in enumerate(
        raw_items,
        start=1,
    ):
        name = _safe_name(
            raw_name,
            f"stage_{index}",
        )

        if isinstance(
            raw_stage,
            str,
        ):
            stage = {
                "bot": raw_stage
            }

        elif isinstance(
            raw_stage,
            dict,
        ):
            stage = dict(
                raw_stage
            )

        else:
            continue

        if not stage.get("bot"):
            stage["bot"] = (
                stage.get("prompt")
                or stage.get("message")
                or stage.get("reply")
                or ""
            )

        normalize_stage_dialogue(stage)

        routes: Dict[str, str] = {}

        raw_routes = (
            stage.get("routes")
            or stage.get("transitions")
            or {}
        )

        if isinstance(
            raw_routes,
            dict,
        ):
            for (
                raw_intent,
                raw_target,
            ) in raw_routes.items():
                target = str(
                    raw_target or ""
                ).strip()

                if target:
                    routes[
                        canonical_intent(
                            raw_intent
                        )
                    ] = _safe_name(
                        target,
                        target,
                    )

        normalized: Dict[
            str,
            Any,
        ] = {
            "bot": str(stage.get("bot") or "").strip(),
            "bot_by_language": dict(
                stage.get("bot_by_language")
                or {}
            ),
            "routes": routes,
            "action": str(
                stage.get("action")
                or "speak"
            ),
            "end": bool(
                stage.get(
                    "end",
                    False,
                )
            ),
            "transfer": bool(
                stage.get(
                    "transfer",
                    False,
                )
            ),
        }

        next_stage = (
            stage.get("next")
            or stage.get("next_stage")
        )

        if next_stage:
            normalized[
                "next"
            ] = _safe_name(
                next_stage,
                str(next_stage),
            )

        capture = (
            stage.get("capture")
            or stage.get("capture_as")
        )

        if capture:
            normalized[
                "capture"
            ] = str(capture)

        choices = (
            stage.get("choices")
            or stage.get("options")
        )

        if choices:
            normalized[
                "choices"
            ] = choices

        # Menu stage that records every option the caller names (see
        # stage_allows_multiple). Carried through only when set.
        if stage.get("multi_capture") is not None:
            normalized["multi_capture"] = stage_allows_multiple(stage)

        stages[name] = normalized

    return stages


def _normalize_faq(
    value: Any,
) -> Dict[str, Dict[str, Any]]:
    result: Dict[
        str,
        Dict[str, Any],
    ] = {}

    if isinstance(value, dict):
        items = list(
            value.items()
        )

    elif isinstance(value, list):
        items = [
            (
                item.get("key")
                or item.get("topic")
                or f"faq_{index}",
                item,
            )
            for index, item in enumerate(
                value,
                start=1,
            )
            if isinstance(item, dict)
        ]

    else:
        items = []

    for index, (
        raw_key,
        raw_item,
    ) in enumerate(
        items,
        start=1,
    ):
        key = _safe_name(
            raw_key,
            f"faq_{index}",
        )

        if isinstance(
            raw_item,
            str,
        ):
            normalized_item: Dict[str, Any] = {
                "answer": raw_item.strip(),
            }

            keywords = [
                str(raw_key)
            ]

        elif isinstance(
            raw_item,
            dict,
        ):
            normalized_item = dict(raw_item)
            if not normalized_item.get("answer"):
                normalized_item["answer"] = (
                    raw_item.get(
                    "answer_guidance"
                )
                    or raw_item.get("reply")
                    or ""
                )

            keywords = _as_string_list(
                raw_item.get("keywords")
                or raw_item.get(
                    "examples"
                )
                or raw_item.get(
                    "question"
                )
                or raw_key
            )

        else:
            continue

        normalize_faq_dialogue(
            normalized_item
        )
        answer = str(
            normalized_item.get("answer")
            or ""
        ).strip()

        if answer:
            result[key] = {
                "keywords": list(
                    dict.fromkeys(
                        keywords
                    )
                ),
                "answer": answer,
                "answer_by_language": dict(
                    normalized_item.get(
                        "answer_by_language"
                    )
                    or {}
                ),
            }

    return result



def _normalize_local_intents(
    value: Any,
) -> Dict[str, Dict[str, Any]]:
    """
    Normalize campaign-specific local intents while preserving
    approved deterministic answers.

    Universal intents such as affirm/negate remain runtime-owned.
    """
    result: Dict[
        str,
        Dict[str, Any],
    ] = {}

    if isinstance(value, dict):
        items = list(
            value.items()
        )

    elif isinstance(value, list):
        items = [
            (
                item.get("intent")
                or item.get("name")
                or f"intent_{index}",
                item,
            )
            for index, item in enumerate(
                value,
                start=1,
            )
            if isinstance(item, dict)
        ]

    else:
        items = []

    blocked = {
        "affirm",
        "negate",
        "callback",
        "repeat",
        "stop_dnc",
        "not_interested",
        "transfer_request",
        "bot_identity",
        "wrong_person",
        "silence",
    }

    for raw_name, raw_item in items:
        name = canonical_intent(
            raw_name
        )

        if name in blocked:
            continue

        if isinstance(
            raw_item,
            dict,
        ):
            phrases = _as_string_list(
                raw_item.get("phrases")
                or raw_item.get("keywords")
                or raw_item.get("examples")
            )

            description = str(
                raw_item.get(
                    "description"
                )
                or ""
            ).strip()

            try:
                priority = int(
                    raw_item.get(
                        "priority",
                        70,
                    )
                )
            except (
                TypeError,
                ValueError,
            ):
                priority = 70

            answer = str(
                raw_item.get("answer")
                or ""
            ).strip()

            raw_answers = (
                raw_item.get(
                    "answer_by_language"
                )
                or {}
            )

            answer_by_language: Dict[
                str,
                str,
            ] = {}

            if isinstance(
                raw_answers,
                dict,
            ):
                for language, language_answer in (
                    raw_answers.items()
                ):
                    clean_answer = str(
                        language_answer
                        or ""
                    ).strip()

                    if clean_answer:
                        answer_by_language[
                            str(language)
                        ] = clean_answer

            resume_after_answer = bool(
                raw_item.get(
                    "resume_after_answer",
                    bool(
                        answer
                        or answer_by_language
                    ),
                )
            )

            match_mode = str(
                raw_item.get(
                    "match_mode",
                    "phrase",
                )
                or "phrase"
            ).strip().lower()

            if match_mode not in {
                "exact",
                "phrase",
            }:
                match_mode = "phrase"

        else:
            phrases = _as_string_list(
                raw_item
            )
            description = ""
            priority = 70
            answer = ""
            answer_by_language = {}
            resume_after_answer = False
            match_mode = "phrase"

        if phrases:
            item: Dict[str, Any] = {
                "description": description,
                "phrases": list(
                    dict.fromkeys(
                        phrases
                    )
                ),
                "priority": max(
                    1,
                    min(
                        priority,
                        99,
                    ),
                ),
                "match_mode": match_mode,
            }

            if answer:
                item["answer"] = answer

            if answer_by_language:
                item[
                    "answer_by_language"
                ] = answer_by_language

            if (
                answer
                or answer_by_language
            ):
                item[
                    "resume_after_answer"
                ] = resume_after_answer

            result[name] = item

    return result



def _normalize_campaign_config(
    campaign_id: str,
    campaign_name: str,
    config: Dict[str, Any],
    source_text: str,
    *,
    preserve_curated: bool = False,
) -> Dict[str, Any]:
    result = dict(
        config or {}
    )

    # Curated audit metadata survives the structured round-trip, and ONLY
    # that round-trip. Persisted compiled YAML re-enters this function at
    # every startup reload and on every surgical re-post, and re-deriving
    # these lists from the YAML *text* scraped question fragments
    # ("hi-IN: '...'"), half-lines ("या खराब?'"), and commercial fact seeds
    # (ask_price, ask_documents) out of syntax and FAQ answers. The approval
    # gate then counted that debris against the campaign:
    # UP_Election_Survey_2026 was refused re-approval on 2026-09-10 for
    # "28 questions, 11 capture stages" when the survey asks exactly 11.
    #
    # preserve_curated is False for fresh model output (compile and repair):
    # the audit lists exist to check the model's work against the client's
    # source, so the model must never supply its own copy of the answer key
    # (review finding 1, 2026-09-10). A present-but-empty list is a curated
    # statement and is preserved; only an absent key derives (finding 2).
    _curated: Dict[str, Optional[list]] = {
        key: (
            list(result[key])
            if isinstance(result.get(key), list)
            else None
        )
        for key in (
            "extracted_questions",
            "fact_skeleton",
            "fact_questionnaire",
        )
    }

    result["local_dialogue_version"] = LOCAL_DIALOGUE_VERSION

    result[
        "campaign_id"
    ] = campaign_id

    result[
        "campaign_name"
    ] = campaign_name

    result["status"] = str(
        result.get("status")
        or "DRAFT"
    ).upper()

    result[
        "campaign_type"
    ] = str(
        result.get(
            "campaign_type"
        )
        or _infer_campaign_type(
            source_text
        )
    )

    result["objective"] = str(
        result.get("objective")
        or (
            f"Conduct the "
            f"{campaign_name} campaign."
        )
    )

    result[
        "default_language"
    ] = str(
        result.get(
            "default_language"
        )
        or _infer_language(
            source_text
        )
    )

    supported = _as_string_list(
        result.get(
            "supported_languages"
        )
    )

    if (
        result["default_language"]
        not in supported
    ):
        supported.insert(
            0,
            result[
                "default_language"
            ],
        )

    result[
        "supported_languages"
    ] = list(
        dict.fromkeys(
            supported
        )
    )

    variables = result.get(
        "customer_variables"
    )

    if not isinstance(
        variables,
        dict,
    ):
        variables = {}

    variables.setdefault(
        "customer_name",
        "",
    )

    variables.setdefault(
        "campaign_name",
        campaign_name,
    )

    result[
        "customer_variables"
    ] = variables

    identity = result.get(
        "bot_identity"
    )

    if not isinstance(
        identity,
        dict,
    ):
        identity = {}

    identity.setdefault(
        "name",
        "Virtual Assistant",
    )

    identity.setdefault(
        "company",
        "the organization",
    )

    identity.setdefault(
        "purpose",
        campaign_name,
    )

    result[
        "bot_identity"
    ] = identity

    for key in (
        "business_rules",
        "mandatory_statements",
        "prohibited_claims",
        "safety_rules",
        "review_warnings",
    ):
        result[key] = (
            _as_string_list(
                result.get(key)
            )
        )

    for required_language in (
        LOCAL_DIALOGUE_LANGUAGES
    ):
        if required_language not in supported:
            supported.append(
                required_language
            )

    result["supported_languages"] = list(
        dict.fromkeys(supported)
    )

    required_safety = (
        "Never ask for OTP, PIN, CVV, "
        "password, UPI PIN, or full "
        "card number."
    )

    if (
        required_safety
        not in result[
            "safety_rules"
        ]
    ):
        result[
            "safety_rules"
        ].append(
            required_safety
        )

    result["faq"] = (
        _normalize_faq(
            result.get("faq")
        )
    )

    result[
        "local_intents"
    ] = _normalize_local_intents(
        result.get(
            "local_intents"
        )
    )

    # Build audit metadata and FAQ twins only after local intents have been
    # normalized. Universal call-control intents remain owned by
    # detect_common_intent and must never inflate campaign depth.
    normalize_depth_content(
        result,
        source_text,
    )
    if str(result.get("campaign_type") or "").lower() in {
        "survey",
        "grievance_feedback",
    }:
        result["extracted_questions"] = _extract_questions(source_text)
        # Logged because the capture-stage parity gate rejects on this list
        # and nothing recorded it: five rejections of the client's
        # Electricity_Department on 2026-09-08 said "19 questions" without
        # ever saying which nineteen, so the spurious line had to be guessed
        # at from the brief. Truncated per line to keep the entry readable.
        logger.info(
            "EXTRACTED_QUESTIONS campaign=%s count=%s questions=%s",
            campaign_id,
            len(result["extracted_questions"]),
            " | ".join(
                str(question)[:70]
                for question in result["extracted_questions"]
            ),
        )

    # Restore curated metadata captured above. Fresh model output never
    # reaches here (preserve_curated=False), and a key the structured
    # source did not carry keeps its freshly derived value.
    if preserve_curated:
        if _curated["extracted_questions"] is not None:
            result["extracted_questions"] = (
                _curated["extracted_questions"]
            )
        if _curated["fact_skeleton"] is not None:
            result["fact_skeleton"] = _curated["fact_skeleton"]
            if _curated["fact_questionnaire"] is not None:
                result["fact_questionnaire"] = (
                    _curated["fact_questionnaire"]
                )

    stages = _normalize_stages(
        result.get("stages")
    )

    if not stages:
        fallback = (
            _build_fallback_config(
                campaign_id,
                campaign_name,
                source_text,
            )
        )

        stages = _normalize_stages(
            fallback["stages"]
        )

        result[
            "review_warnings"
        ].append(
            (
                "No valid stages were returned, "
                "so a fallback flow was generated."
            )
        )

    standard_stages = {
        "callback_request": {
            "bot": (
                "Please tell me a convenient "
                "date and time for the callback."
            ),
            "next": "callback_saved",
            "capture": "callback_time",
            "action": (
                "capture_callback"
            ),
        },
        "callback_saved": {
            "bot": (
                "Thank you. Your callback "
                "request has been recorded."
            ),
            "end": True,
            "action": "end_call",
        },
        "not_interested": {
            "bot": (
                "Understood. Thank you "
                "for your time."
            ),
            "end": True,
            "action": "end_call",
        },
        "stop_dnc": {
            "bot": (
                "Understood. We will record "
                "your request and end this "
                "call. Thank you."
            ),
            "end": True,
            "action": "end_call",
        },
        "wrong_person": {
            "bot": (
                "I apologize for the "
                "inconvenience. I will "
                "end the call now."
            ),
            "end": True,
            "action": "end_call",
        },
        "transfer_confirmation": {
            "bot": (
                "Would you like me to "
                "connect you to a "
                "representative now?"
            ),
            "routes": {
                "affirm": "transfer",
                "negate": (
                    "not_interested"
                ),
            },
            "action": "speak",
        },
        "transfer": {
            "bot": (
                "Please stay on the line "
                "while I connect you to "
                "a representative."
            ),
            "transfer": True,
            "action": "transfer",
        },
        "closing": {
            "bot": (
                "Thank you for your time."
            ),
            "end": True,
            "action": "end_call",
        },
    }

    _strip_gendered_address(stages)
    _ensure_answer_types(stages)

    normalized_standard_stages = (
        _normalize_stages(
            standard_stages
        )
    )

    for (
        stage_name,
        standard_stage,
    ) in normalized_standard_stages.items():
        existing_stage = stages.get(
            stage_name
        )

        if not isinstance(
            existing_stage,
            dict,
        ):
            stages[stage_name] = dict(
                standard_stage
            )
            continue

        # Preserve Gemini's spoken text and enforce operational fields.
        if not str(
            existing_stage.get("bot")
            or ""
        ).strip():
            existing_stage["bot"] = (
                standard_stage["bot"]
            )

        if stage_name == "callback_request":
            existing_stage.update({
                "next": "callback_saved",
                "capture": "callback_time",
                "action": "capture_callback",
                # A time of day is free text, never yes/no. The model
                # labelled this stage "binary" on a 2026-09-04 recompile,
                # which reads as a stage that cannot hold what it captures.
                # Validation skips capture_callback stages, so nothing would
                # have caught it -- settle it here instead of asking.
                "answer_type": "open",
                "end": False,
                "transfer": False,
            })

        elif stage_name in {
            "callback_saved",
            "not_interested",
            "stop_dnc",
            "wrong_person",
            "closing",
        }:
            existing_stage.update({
                "action": "end_call",
                "end": True,
                "transfer": False,
            })

        elif stage_name == "transfer_confirmation":
            routes = dict(
                existing_stage.get("routes")
                or {}
            )

            routes["affirm"] = "transfer"

            routes.setdefault(
                "negate",
                "not_interested",
            )

            existing_stage.update({
                "routes": routes,
                "action": "speak",
                "end": False,
                "transfer": False,
            })

        elif stage_name == "transfer":
            existing_stage.update({
                "action": "transfer",
                "end": False,
                "transfer": True,
            })

    # A survey must be able to stop when its premise does not hold. A PM-KISAN
    # caller said five times that he had never filed a grievance and was still
    # walked through every question, with each refusal captured as an answer.
    if str(
        config.get("campaign_type") or ""
    ).strip().lower() in {"survey", "grievance_feedback"}:
        if "precondition_not_met" not in stages:
            stages["precondition_not_met"] = {
                "bot": (
                    "Thank you for clarifying. Since this does not apply to "
                    "you, I will not take more of your time. Thank you."
                ),
                "bot_by_language": {
                    "en-IN": (
                        "Thank you for clarifying. Since this does not apply "
                        "to you, I will not take more of your time. "
                        "Thank you."
                    ),
                    "hi-IN": (
                        "बताने के लिए धन्यवाद। चूँकि यह आप पर लागू नहीं होता, "
                        "मैं आपका और समय नहीं लूँगी। धन्यवाद।"
                    ),
                },
                "end": True,
                "action": "end_call",
                "routes": {},
            }

    # "Call me later" must reach callback_request, which stores callback_time
    # and ends at callback_saved. A compiler-authored time question on the
    # callback route saved the time under its own slot and then asked "is
    # there anything else?", keeping a busy caller on the line
    # (BANNERBUZZ_DEALER_WINBACK_UAT_001, 2026-10-22).
    if "callback_request" in stages:
        for stage_def in stages.values():
            if not isinstance(stage_def, dict):
                continue
            stage_routes = stage_def.get("routes")
            if not isinstance(stage_routes, dict):
                continue
            target = str(stage_routes.get("callback") or "")
            if (
                target
                and target != "callback_request"
                and _stage_asks_for_callback(stages.get(target) or {})
            ):
                stage_routes["callback"] = "callback_request"

    if "greeting" not in stages:
        first_stage = next(
            iter(stages)
        )

        stages[
            "greeting"
        ] = _normalize_stages(
            {
                "greeting": {
                    "bot": (
                        "Hello, am I "
                        "speaking with "
                        "{customer_name}?"
                    ),
                    "next": first_stage,
                    "routes": {
                        "affirm": (
                            first_stage
                        ),
                        "negate": (
                            "wrong_person"
                        ),
                    },
                }
            }
        )["greeting"]

    ensure_standard_stage_dialogue(
        stages,
        result["supported_languages"],
    )
    result["stages"] = stages
    add_pitch_interactions(result)

    valid_stages = set(
        stages
    )

    for (
        stage_name,
        stage,
    ) in stages.items():
        stage["routes"] = {
            intent: target
            for intent, target
            in (
                stage.get(
                    "routes"
                )
                or {}
            ).items()
            if target in valid_stages
        }

        if (
            stage.get("next")
            not in valid_stages
        ):
            stage.pop(
                "next",
                None,
            )

    dedupe_scripted_mandatory_statements(
        stages,
        result.get("mandatory_statements") or [],
    )

    result["stages"] = stages

    result.setdefault(
        "compiled_by",
        "structured_yaml",
    )

    result.setdefault(
        "source_summary",
        _source_summary(
            source_text,
            300,
        ),
    )

    return result


def parse_campaign_script(
    campaign_id: str,
    campaign_name: str,
    campaign_script: str,
    *,
    default_language: Optional[str] = None,
    supported_languages: Optional[List[str]] = None,
    voice_gender: str = "female",
    bot_name: str = "",
) -> Dict[str, Any]:
    """
    Accept structured YAML/JSON or raw text extracted from a client
    DOCX, XLSX, PDF, CSV, TXT, or pasted business script.

    ``default_language`` and ``supported_languages`` come from the compile
    request so the LLM prompt asks for dialogue in the languages the client
    actually wants (e.g. Telugu), not just the en/hi baseline.
    """

    source_text = str(
        campaign_script or ""
    ).strip()

    if not source_text:
        raise ValueError(
            "campaign_script is required"
        )

    parsed: Any = None

    try:
        parsed = yaml.safe_load(
            source_text
        )

    except Exception:
        parsed = None

    # True only when the Gemini compile runs in THIS invocation. The
    # persisted compiled YAML keeps "compiled_by: gemini", so that field
    # cannot distinguish a fresh compile from a startup reload.
    freshly_compiled = False

    if isinstance(parsed, dict) and _looks_structured(parsed.get("config")):
        parsed = dict(parsed["config"])
        for key in list(parsed):
            if key.startswith(("audio_", "approval_", "approved_", "validation_")) or key in {
                "storage", "source_path", "auto_approved", "status", "version", "source_checksum"
            }:
                parsed.pop(key)
        parsed.update(campaign_id=campaign_id, campaign_name=campaign_name, status="DRAFT")

    if _looks_structured(parsed):
        compiled = dict(parsed)

        compiled.setdefault(
            "compiled_by",
            "structured_yaml",
        )

        compile_text = (
            source_text
        )

    else:
        compile_text = (
            source_text
        )

        if isinstance(
            parsed,
            dict,
        ):
            embedded = (
                parsed.get(
                    "campaign_script"
                )
                or parsed.get(
                    "script"
                )
                or parsed.get(
                    "business_script"
                )
                or parsed.get(
                    "content"
                )
            )

            if (
                isinstance(
                    embedded,
                    str,
                )
                and embedded.strip()
            ):
                compile_text = (
                    embedded.strip()
                )

        compiled = (
            _compile_with_gemini(
                campaign_id,
                campaign_name,
                compile_text,
                target_languages=_requested_dialogue_languages(
                    default_language,
                    supported_languages,
                ),
                voice_gender=voice_gender,
                bot_name=bot_name,
            )
        )

        if compiled:
            freshly_compiled = True
            compiled[
                "compiled_by"
            ] = "gemini"

            compiled.setdefault(
                "review_warnings",
                [],
            )

        if not compiled:
            compiled = (
                _build_fallback_config(
                    campaign_id,
                    campaign_name,
                    compile_text,
                )
            )

    # The request's languages win over whatever the LLM inferred, so a
    # Telugu compile stays Telugu even if the LLM echoes its en/hi habit.
    if default_language:
        compiled["default_language"] = str(default_language)
    if supported_languages:
        merged = _as_string_list(
            compiled.get("supported_languages")
        )
        for language in supported_languages:
            if language and language not in merged:
                merged.append(language)
        compiled["supported_languages"] = merged

    config = _normalize_campaign_config(
        campaign_id,
        campaign_name,
        compiled,
        compile_text,
        # Only structured input (persisted YAML reloads, surgical re-posts)
        # may carry curated audit metadata. Fresh Gemini output must not
        # grade itself (review finding 1, 2026-09-10).
        preserve_curated=_looks_structured(parsed),
    )

    # Deepen only on a FRESH Gemini compile. Startup reloads persisted
    # compiled YAML through this same function (structured path); running a
    # Gemini call per stored campaign there once pushed Cloud Run boot past
    # the 4-minute startup probe and failed the deploy.
    if freshly_compiled and not config.get("intent_deepened"):
        try:
            if deepen_stage_choices(campaign_id, config):
                config["intent_deepened"] = True
        except Exception:
            logger.exception(
                "Intent deepening skipped for %s", campaign_id
            )
    # Guardrails always run, including for structured-YAML campaigns whose
    # hand-authored banks can carry the same ambiguities. Cheap and local.
    try:
        apply_choice_guardrails(config)
    except Exception:
        logger.exception(
            "Choice guardrails failed for %s", campaign_id
        )

    return config


def script_text_to_campaign_config(
    campaign_id: str,
    campaign_name: str,
    text: str,
) -> Dict[str, Any]:
    """
    Backward-compatible alias retained for existing application calls.
    """

    return parse_campaign_script(
        campaign_id=campaign_id,
        campaign_name=campaign_name,
        campaign_script=text,
    )


# ---------------------------------------------------------------------------
# Compile-time intent deepening
#
# A thin choices bucket forces the live call onto a Gemini round-trip (about
# 1s and real money) for wordings a compiler could have anticipated. After
# normal compilation, one extra Gemini call per campaign expands every stage
# bucket to a deep phrase bank in all campaign languages, and guardrails keep
# the bigger banks from introducing cross-route ambiguity.
# ---------------------------------------------------------------------------

INTENT_DEEPEN_ENABLED = (
    os.getenv("VOXA_COMPILE_DEEPEN", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
INTENT_DEEPEN_MIN = int(os.getenv("VOXA_COMPILE_DEEPEN_MIN", "12"))
INTENT_DEEPEN_TARGET = int(os.getenv("VOXA_COMPILE_DEEPEN_TARGET", "18"))
CHOICE_PHRASE_MAX_WORDS = 8
CHOICE_BANK_CAP = 40

# Routes whose vocabulary is owned entirely by the application layer; the
# deepener adds contextual phrasing for them but plain universals are barred.
_DEEPEN_SKIP_ROUTES = {
    "stop_dnc", "transfer_request", "language_switch", "repeat",
}


def _choice_bucket_phrases(raw_def: Any) -> List[str]:
    return _normalize_choice_phrases(raw_def)


def _set_choice_bucket_phrases(
    choices: Dict[str, Any], route: str, phrases: List[str]
) -> None:
    raw_def = choices.get(route)
    if isinstance(raw_def, dict):
        raw_def["phrases"] = phrases
    else:
        choices[route] = {"phrases": phrases}


def _deepenable_stages(
    config: Dict[str, Any],
) -> List[Tuple[str, Dict[str, Any], List[str]]]:
    """(stage_name, stage_def, route buckets worth deepening)."""

    result: List[Tuple[str, Dict[str, Any], List[str]]] = []
    stages = config.get("stages")
    if not isinstance(stages, dict):
        return result
    for name, stage in stages.items():
        if not isinstance(stage, dict) or stage.get("end"):
            continue
        routes = stage.get("routes") or {}
        choices = stage.get("choices") or {}
        buckets: List[str] = []
        for key in list(choices) + list(routes):
            bucket = _safe_name(key, str(key))
            if bucket in _DEEPEN_SKIP_ROUTES or bucket in buckets:
                continue
            buckets.append(bucket)
        if buckets:
            result.append((name, stage, buckets))
    return result


def apply_choice_guardrails(config: Dict[str, Any]) -> Dict[str, int]:
    """Sanitize stage choice banks so depth never causes wrong routing.

    Drops: phrases claimed by two routes of the same stage (ambiguous),
    single-token phrases the universal bank already owns (universals match
    first; a campaign copy only invites collisions), over-long phrases, and
    anything past the per-bucket cap.
    """

    universal_single = {
        p for p in universal_phrase_set() if len(p.split()) == 1
    }
    universal_single.update(
        k for k in _SHORT_FRAGMENT_EXACT if len(k.split()) == 1
    )

    dropped = {"ambiguous": 0, "universal": 0, "too_long": 0, "overflow": 0}
    stages = config.get("stages")
    if not isinstance(stages, dict):
        return dropped

    for stage in stages.values():
        if not isinstance(stage, dict):
            continue
        choices = stage.get("choices")
        if not isinstance(choices, dict) or not choices:
            continue

        claimed: Dict[str, str] = {}
        ambiguous: set = set()
        for route in sorted(choices):
            for phrase in _choice_bucket_phrases(choices.get(route)):
                key = clean_text(normalize_short_confirmation(phrase))
                if not key:
                    continue
                owner = claimed.get(key)
                if owner is None:
                    claimed[key] = route
                elif owner != route:
                    ambiguous.add(key)

        for route in sorted(choices):
            kept: List[str] = []
            seen: set = set()
            for phrase in _choice_bucket_phrases(choices.get(route)):
                key = clean_text(normalize_short_confirmation(phrase))
                if not key or key in seen:
                    continue
                if key in ambiguous:
                    dropped["ambiguous"] += 1
                    continue
                words = key.split()
                if len(words) == 1 and key in universal_single:
                    dropped["universal"] += 1
                    continue
                if len(words) > CHOICE_PHRASE_MAX_WORDS:
                    dropped["too_long"] += 1
                    continue
                if len(kept) >= CHOICE_BANK_CAP:
                    dropped["overflow"] += 1
                    continue
                seen.add(key)
                kept.append(str(phrase).strip())
            _set_choice_bucket_phrases(choices, route, kept)

    return dropped


def deepen_stage_choices(
    campaign_id: str,
    config: Dict[str, Any],
) -> bool:
    """One compile-time Gemini call that deepens every stage phrase bank."""

    if not INTENT_DEEPEN_ENABLED:
        return False
    if not gemini_backend_ready() or types is None:
        return False

    targets = _deepenable_stages(config)
    if not targets:
        return False

    languages = _as_string_list(
        config.get("supported_languages")
    ) or [str(config.get("default_language") or "en-IN")]

    stage_blocks: List[str] = []
    for name, stage, buckets in targets:
        question = str(stage.get("bot") or "").strip()
        by_lang = stage.get("bot_by_language") or {}
        localized = "; ".join(
            f"{lang}: {text}" for lang, text in by_lang.items() if text
        )
        bucket_lines = []
        for bucket in buckets:
            existing = _choice_bucket_phrases(
                (stage.get("choices") or {}).get(bucket)
            )
            bucket_lines.append(
                f"  bucket '{bucket}' (existing: "
                f"{json.dumps(existing[:10], ensure_ascii=False)})"
            )
        stage_blocks.append(
            f"stage: {name}\nquestion: {question}\n"
            f"localized: {localized}\nbuckets:\n"
            + "\n".join(bucket_lines)
        )

    prompt = f"""
You expand caller-reply phrase banks for an Indian outbound telephone bot.
Campaign languages: {", ".join(languages)}

For every stage below and every listed bucket, write NEW natural spoken
replies a caller would give on a phone to answer THAT stage's question with
THAT bucket's meaning. Requirements:
- {INTENT_DEEPEN_MIN} to {INTENT_DEEPEN_TARGET} new phrases per bucket.
- Spread across English, Hinglish (Latin script), and the native script of
  every non-English campaign language.
- Include echo-style replies that reuse words of the question, partial
  answers, polite/rural colloquial variants.
- 2 to 8 words each. Never a bare universal ("yes", "no", "haan", "nahi",
  "ok", "theek hai", "call me later").
- A phrase must belong to exactly one bucket; never write a phrase that
  could answer a different bucket of the same stage.
- Do not repeat the existing phrases.

Additionally return a top-level "_universal" object with buckets
"callback", "not_interested", "bot_identity", "wrong_person", and
"transfer_request": for each, 8 to 12 phrases a caller of THIS campaign
would actually say for that intent (same language mix, 2 to 8 words).

Return only JSON:
{{"stage_name": {{"bucket": ["phrase", ...]}},
  "_universal": {{"callback": ["phrase", ...]}}}}

STAGES:
{chr(10).join(stage_blocks)}
"""

    try:
        client = make_authoring_gemini_client()
        response = client.models.generate_content(
            model=campaign_authoring_model(),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        expansion = parse_json_object(response.text or "{}")
    except Exception:
        logger.exception(
            "INTENT_DEEPEN failed campaign=%s", campaign_id
        )
        return False

    if not isinstance(expansion, dict):
        return False

    added = 0
    stages = config.get("stages") or {}
    for name, stage, buckets in targets:
        stage_expansion = expansion.get(name)
        if not isinstance(stage_expansion, dict):
            continue
        choices = stage.setdefault("choices", {})
        if not isinstance(choices, dict):
            continue
        for bucket in buckets:
            new_phrases = stage_expansion.get(bucket)
            if not isinstance(new_phrases, list):
                continue
            merged = _choice_bucket_phrases(choices.get(bucket))
            before = len(merged)
            for phrase in new_phrases:
                text = str(phrase or "").strip()
                if text and text not in merged:
                    merged.append(text)
            added += len(merged) - before
            _set_choice_bucket_phrases(choices, bucket, merged)

    dropped = apply_choice_guardrails(config)

    # Warm the cross-instance learned-intent store with campaign-contextual
    # phrasings of the stage-independent safe intents. learn() enforces the
    # whitelist, confidence floor, and token minimum, so a bad generation
    # cannot poison routing; affirm/negate are rejected by design.
    seeded = 0
    universal = expansion.get("_universal")
    if isinstance(universal, dict):
        for intent, phrases in universal.items():
            intent_name = _safe_name(str(intent), str(intent))
            if intent_name not in intent_memory.SAFE_LEARNABLE_INTENTS:
                continue
            if not isinstance(phrases, list):
                continue
            for phrase in phrases[:12]:
                if intent_memory.learn(
                    campaign_id, str(phrase), intent_name, 0.9
                ):
                    seeded += 1

    logger.info(
        "INTENT_DEEPEN campaign=%s stages=%d added=%d seeded=%d dropped=%s",
        campaign_id,
        len(targets),
        added,
        seeded,
        dropped,
    )
    return added > 0

# Confusion markers that only count in a SHORT reply. समझा/samjha takes an
# object in Hindi, so embedded in a sentence these words usually describe
# someone else's understanding, not the caller's: "सरकार ने हमें कुछ नहीं
# समझा" (the government never considered us) is a survey answer, and the
# 2026-09-09 adversarial probe showed it being routed to confusion, where
# the bot re-explains the question instead of listening. Four tokens is
# enough for every real confusion reply seen on calls ("यह नही समझा",
# "समझा नहीं कुछ"); a complaint needs a subject and builds a longer clause.
_SHORT_ONLY_CONFUSION_MAX_TOKENS = 4
_SHORT_ONLY_CONFUSION = frozenset({
    "नहीं समझा", "नही समझा", "समझा नहीं", "समझा नही",
    "समझ नहीं पाया", "समझ नही पाया", "समझ नहीं पाए",
    "nahi samjha", "nahin samjha", "samjha nahi", "samjha nahin",
    "samajh nahi paya", "samajh nahi payi",
})

# "X के समझ में आना" is impersonal: the understanding is the subject and the
# person is marked with को/के. That is a different verb frame from समझा above,
# which takes the person as agent and a thing as object, so the "सरकार ने हमें
# कुछ नहीं समझा" false positive the token cap defends against cannot be built
# out of these forms at all. Holding them to the same cap made them unusable --
# "समझ में नहीं आ रहा" is itself five tokens, one over the limit, so the marker
# could never fire no matter what the caller said. On LOCAL-451f6d8f740f
# (2026-09-19) "अरे, मुझे तो समझ में नहीं आ रहा है" therefore reached the Gemini
# classifier, which read the नहीं as a refusal and ended the call 21s in with
# survey_consent=negate -- the same incident as LOCAL-67e802750ada, whose fix
# had landed in this unreachable branch.
#
# The frame is only ambiguous in who is confused, not whether someone is: with
# a third-person experiencer ("उनको हमारी बात समझ में नहीं आती") it is a
# complaint about politicians and a legitimate survey answer, so those are
# excluded below rather than capped by length.
_IMPERSONAL_CONFUSION = frozenset({
    "समझ में नहीं आ रहा", "समझ में नही आ रहा",
    "समझ में नहीं आ रही", "समझ में नही आ रही",
    "समझ में नहीं आया", "समझ में नही आया",
    "समझ में नहीं आती", "समझ में नहीं आता",
    "samajh me nahi aa raha", "samajh mein nahi aa raha",
    "samajh me nahi aaya", "samajh mein nahi aaya",
})

# Experiencer markers that move the confusion onto somebody else. Only the
# oblique (को/के) forms count: "मुझे" keeps the confusion first-person, and a
# bare "सरकार" without the case marker is not the experiencer of this frame.
_CONFUSION_OTHER_EXPERIENCER = (
    "उनको", "उन्हें", "उनके", "इनको", "इन्हें", "इनके",
    "उसको", "उसे", "किसी को", "सरकार को", "नेता को", "नेताओं को",
    "अधिकारी को", "अधिकारियों को", "पार्टी को", "इन लोगों को",
    "unko", "unhe", "unhein", "kisi ko", "sarkar ko", "neta ko",
)


def _impersonal_confusion_is_first_person(text: str) -> bool:
    """True when an impersonal confusion phrase is about the caller."""

    value = clean_text(text)
    return not any(
        has_phrase(value, marker)
        for marker in _CONFUSION_OTHER_EXPERIENCER
    )


# "Not at home" wordings in the wrong_person bank. They mean the named
# person is away only when said about somebody else, in the present. On
# LOCAL-b2f7ffcf755a (2026-10-17) the caller who had confirmed his name and
# answered seven questions said at the past-vote question "हमने घर पर नहीं
# था, हमने वोट ही नहीं डाला" -- he was away on polling day -- and the call
# was ended as wrong_person. First-person or past-tense absence is the
# caller talking about himself, so these markers do not fire then.
_ABSENCE_WRONG_PERSON = frozenset({
    "घर पर नहीं", "घर पे नहीं", "घर में नहीं", "बाहर गए", "बाहर गये",
    "मौजूद नहीं", "अभी घर पर नहीं", "ghar par nahi", "ghar pe nahi",
})
_ABSENCE_SELF_OR_PAST_TOKENS = frozenset({
    "मैं", "मै", "हम", "हमने", "मैंने", "मेरे", "हमारे", "मुझे", "हमको",
    "था", "थे", "थी", "main", "hum", "humne", "maine", "tha", "the", "thi",
})


def _absence_is_about_the_named_person(text: str) -> bool:
    """False when an absence phrase describes the caller's own past."""

    tokens = set(clean_text(text).split())
    return not (tokens & _ABSENCE_SELF_OR_PAST_TOKENS)


# Backstop for confusion wordings the phrase bank has not seen. This is
# deliberately looser than the banks above and is used ONLY to veto a model
# decision, never to produce an answer, so its failure mode is one extra
# re-ask rather than a fabricated one.
_COMPREHENSION_TOKENS = frozenset({
    "समझ", "समझा", "समझी", "समझे", "समझना", "सुनाई", "सुना",
    "samajh", "samjha", "samjhi", "understand", "understood", "clear",
})
# NOTE: named to avoid the module-wide _NEGATION_TOKENS defined further down;
# a same-named set here would be silently shadowed by the later assignment.
_CONFUSION_NEGATION_TOKENS = frozenset({
    "नहीं", "नही", "ना", "न", "nahi", "nahin", "not", "cant", "cannot",
})
# Distance in tokens between the comprehension word and the negation. The
# frame keeps them close ("समझ में नहीं आ रहा"); anything further apart is
# usually two separate clauses, where the negation belongs to the other one.
_CONFUSION_NEGATION_WINDOW = 3


def looks_like_first_person_confusion(text: str) -> bool:
    """
    Loose test for 'I did not follow that', used as a veto only.

    A caller reporting confusion is asking to hear the question again. They
    are never declining, so a model decision that turns such an utterance
    into a refusal is wrong regardless of how it was worded.
    """

    value = clean_text(text)
    if not value:
        return False

    if any(has_phrase(value, ack) for ack in ("समझ गया", "समझ गयी", "समझ गई")):
        return False

    if not _impersonal_confusion_is_first_person(value):
        return False

    tokens = value.split()
    comprehension = [
        index for index, token in enumerate(tokens)
        if token in _COMPREHENSION_TOKENS
    ]
    negations = [
        index for index, token in enumerate(tokens)
        if token in _CONFUSION_NEGATION_TOKENS
    ]
    if not comprehension or not negations:
        return False

    return any(
        abs(left - right) <= _CONFUSION_NEGATION_WINDOW
        for left in comprehension
        for right in negations
    )


# Model decisions that end or sour the call. A confusion utterance must never
# be resolved into one of these; every other intent stays reachable.
_CONFUSION_VETOED_INTENTS = frozenset({
    "negate", "not_interested", "stop_dnc", "wrong_person",
})

COMMON_INTENT_RULES: List[Tuple[str, List[str]]] = [
    # "End this call" is not "never call me again": the caller wants to stop
    # talking now, and DNC-flagging them for it would be wrong. Kept ahead of
    # every answer bank and marked a safety intent so the request can never
    # be stored as a survey answer. The client MD asked twice on the
    # 2026-09-04 call ("इस काल समाप्त करें") and the bot replied with the
    # generic "I did not understand" line both times, then kept asking.
    ("end_call_request", [
        "end this call", "end the call", "end call", "hang up",
        "cut the call", "cut this call", "disconnect the call",
        "stop the call", "stop this call", "finish the call",
        "कॉल समाप्त", "काल समाप्त", "कॉल ख़त्म", "कॉल खत्म",
        "काल ख़त्म", "काल खत्म", "कॉल बंद", "काल बंद",
        "फोन रखो", "फोन रखिए", "फ़ोन रखिए", "फोन रख", "फोन काट",
        "कॉल काट", "काल काट", "कॉल रोक", "बात खत्म", "बात समाप्त",
        # STT returns transliterated English in Devanagari on hi-IN calls.
        # "कैन वी एंड" covers the MD's "कैन वी एंड दिस शॉप" (2026-09-04),
        # where STT garbled the trailing word but the intent was plain.
        "एंड दिस कॉल", "एंड द कॉल", "एंड कॉल", "हैंग अप", "कट द कॉल",
        "कैन वी एंड", "कॉल एंड कर",
        # Romanized Hindi, which STT emits on code-mixed audio. Stems are
        # anchored on call/phone so plain "band karo" (stop it) never ends
        # a call by accident.
        "call band", "call khatam", "call kaat", "call kat do",
        "phone rakh", "phone kaat", "call samapt",
        "కాల్ ముగించండి", "కాల్ ఆపండి", "ఫోన్ పెట్టేయండి",
    ] + [
        # Hand-listing English phrasings kept failing: the bank had "end the
        # call" and "hang up" but not "hang the call", "complete the call" or
        # "conclude the call", which is how Chaitanya asked three times on
        # 2026-09-07. The bot answered each request with a grounded answer
        # and kept the call open for another 80 seconds. Any terminate verb
        # against a call object is the same request, so generate the grid
        # instead of guessing which wording a caller will pick.
        #
        # The object must stay call/phone/line: "complete the survey" and
        # "finish the survey" are the opposite request -- the caller wants to
        # answer the remaining questions, not hang up.
        f"{verb} {determiner}{obj}"
        for verb in (
            "end", "hang", "cut", "stop", "finish", "complete", "conclude",
            "close", "terminate", "drop", "disconnect", "wrap up", "wind up",
        )
        for determiner in ("the ", "this ", "")
        for obj in ("call", "phone", "line")
    ]),
    # Hindi imperatives conjugate (करना / कीजिए / करो / करिए / कीजिएगा), so
    # the stems "कॉल मत" and "नंबर हटा" are listed alongside the full forms.
    # The stems must also out-rank repeat's "दोबारा": both intents carry
    # safety priority, so ties break on matched-phrase length, and a caller
    # saying "दोबारा कॉल मत कीजिए" must be a DNC and never a repeat request.
    ("stop_dnc", [
        "stop calling", "do not call", "don't call", "remove my number",
        "never call again", "take me off", "unsubscribe", "stop these calls",
        "कॉल मत करना", "फोन मत करना", "मेरा नंबर हटा दें",
        "कॉल मत", "फोन मत", "कॉल न करें", "कॉल नहीं करना",
        "नंबर हटा", "नंबर निकाल", "नंबर डिलीट", "परेशान मत",
        # Telugu conjugates the prohibitive as చేయొద్దు / చేయవద్దు / చేయకండి,
        # so the stems "కాల్ వద్దు" and "కాల్ చేయ" variants are all listed
        # (the ECI e2e caller said "మళ్ళీ కాల్ చేయవద్దు" and was not matched).
        "కాల్స్ చేయొద్దు", "నా నంబర్ తొలగించండి",
        "కాల్ చేయవద్దు", "కాల్ చేయొద్దు", "కాల్ చేయకండి",
        "ఫోన్ చేయవద్దు", "ఫోన్ చేయొద్దు", "ఫోన్ చేయకండి",
        "కాల్ వద్దు", "నంబర్ తీసేయండి",
    ]),
    # The caller never did the thing the survey is asking about. Every
    # PM-KISAN question presumes a grievance was filed ("आपने अपनी शिकायत कहाँ
    # दर्ज कराई थी"), so denying that is a rejection of the premise, not an
    # answer. Patterns are anchored on शिकायत/complaint deliberately: a bare
    # "नहीं" is a legitimate answer to most of these questions and must stay
    # a plain negate.
    ("precondition_denied", [
        "कोई शिकायत नहीं", "शिकायत नहीं की", "शिकायत नहीं किया",
        "शिकायत नहीं कराई", "शिकायत नहीं करवाई",
        "शिकायत नहीं लिखाई", "शिकायत नहीं लिखाया", "शिकायत नहीं लिखवाई",
        "शिकायत लिखाई ही नहीं", "शिकायत लिखाया ही नहीं",
        "शिकायत नहीं दिखाया", "शिकायत नहीं दिखाई",
        "शिकायत दर्ज नहीं", "शिकायत नहीं दर्ज",
        "दर्ज नहीं कराई", "दर्ज नहीं करवाई", "दर्ज नहीं किया",
        "शिकायत ही नहीं", "शिकायत की ही नहीं",
        "no complaint", "never filed", "did not file", "didn't file",
        "never registered a complaint", "no grievance",
    ]),
    ("wrong_person", [
        "wrong person", "wrong number", "not me", "i am not the person", "i am not the right person", "you called the wrong number",
        "गलत व्यक्ति", "गलत नंबर", "मैं वह व्यक्ति नहीं हूँ",
        "वो नहीं हूँ", "वह नहीं हूँ", "उनका नंबर नहीं",
        "कोई ऐसा नहीं रहता", "ऐसा कोई नहीं रहता",
        # A relative answers for the farmer, which is very common on these
        # numbers. Attributing survey answers to the named farmer would be
        # false data, so treat it as the wrong person and exit politely.
        # "उनसे बात हो रही है" is deliberately absent: that means the caller IS
        # the right person confirming it.
        "उनका लड़का", "उनका बेटा", "उनकी बेटी", "उनका भाई", "उनकी पत्नी",
        "उनके पति", "उनका पोता", "उनके पिता", "उनकी माँ", "उनकी मां",
        "लड़का बोल रहा", "बेटा बोल रहा", "बेटी बोल रही", "पत्नी बोल रही",
        "भाई बोल रहा", "रिश्तेदार",
        # The husband answering for the named woman (LOCAL-0b8cc48ab836,
        # 2026-10-17: "जी हमने कहा हस्बैंड बोल रहे हैं बताओ" was unknown, the
        # lag gate dropped it, and he said हेलो into silence until the call
        # died at the greeting). The English loan-word is how it is said.
        "हस्बैंड बोल", "हसबैंड बोल", "हज़बैंड बोल", "हजबैंड बोल",
        "पति बोल रह", "वाइफ बोल", "मिसेज बोल",
        "husband bol", "husband speaking", "wife speaking", "pati bol",
        "घर पर नहीं", "घर पे नहीं", "घर में नहीं", "बाहर गए", "बाहर गये",
        "मौजूद नहीं", "अभी घर पर नहीं",
        "unka ladka", "unka beta", "ghar par nahi", "ghar pe nahi",
        "తప్పు వ్యక్తి", "తప్పు నంబర్", "నేను కాదు",
        "ఆయన లేరు", "ఆమె లేరు", "ఇంట్లో లేరు", "బయటికి వెళ్ళారు",
        "వాళ్ల అబ్బాయిని", "వాళ్ల అమ్మాయిని",
    ]),
    ("voicemail", [
        "leave a message", "after the tone", "voice mail", "voicemail",
        "person you are trying to reach", "record your message",
        # Indian network announcements. On LOCAL-87d8aabd474c (2026-09-09)
        # the Airtel busy message -- "Aapke dwara dial kiya gaya number
        # abhi vyast hai" -- was transcribed as caller speech, routed to
        # the callback flow, and SAVED as the callback time. Multi-word
        # phrases only: a real caller says "busy hoon" about himself, and
        # that must keep meaning a callback request, not an announcement.
        "dial kiya gaya number", "number abhi vyast hai",
        "number currently busy", "currently busy please try",
        "please try later", "try again later", "number is busy",
        "number is switched off", "switched off please try",
        "not reachable", "out of coverage", "coverage area",
        "number does not exist", "check the number",
        "डायल किया गया नंबर", "नंबर अभी व्यस्त है", "अभी व्यस्त है कृपया",
        "स्विच ऑफ है", "पहुंच से बाहर", "कवरेज क्षेत्र से बाहर",
        "कृपया कुछ समय बाद", "थोड़ी देर बाद डायल",
    ]),
    ("please_hold", [
        "please wait", "hold on", "one minute", "just a minute",
        "wait", "ek minute", "zara ruko", "ruko zara",
        "एक मिनट", "ज़रा रुकिए", "रुकिए", "रुकिये", "रुको",
        "होल्ड कीजिए",
        "ఒక్క నిమిషం", "కాస్త ఆగండి",
    ]),
    ("audio_check", [
        "can you hear me", "are you there", "hello hello",
        "aawaz aa rahi", "awaz aa rahi", "sun rahe ho",
        "आवाज़ आ रही", "आवाज आ रही", "सुन रहे हैं", "लाइन पर हैं",
        "వినపడుతుందా", "వినిపిస్తుందా",
        # Asserting presence, not asking about it. The bank held only the
        # question forms ("are you there"), so the commoner statement form
        # fell through to the model: the client's UP survey,
        # LOCAL-9b0c573c17e8, 2026-09-08, at stage_cm_preference, the caller
        # said "हां जी, मैं लाइन पर हूं", then "संजय लाइन पर हूं", then "मैं
        # तो हूं पर तुम तो चुप हो" -- three ~1.4s round trips to the model,
        # 34s of dead air between two of them, and the question never
        # re-asked. He was announcing he was still on the line because he
        # could not hear us; twice in that window the recognizer picked up
        # the bot's own menu option coming back down the line.
        #
        # Same meaning as "are you there", so it belongs in the same intent
        # and inherits the ladder already built for it: re-ask the question
        # alone, and on a second one ask about audibility.
        "लाइन पर हूं", "लाइन पर हूँ", "लाइन पे हूं", "मैं लाइन पर",
        "line par hoon", "line par hun", "line pe hoon",
        "i am on the line", "im on the line", "on the line",
        "मैं यहीं हूं", "मैं यहीं हूँ", "main yahi hoon",
        "तुम चुप हो", "तुम तो चुप हो", "आप चुप हैं", "कुछ बोलिए",
        "kuch boliye", "aap chup hain",
        # Saying outright that they cannot hear. Only the positive and
        # question forms were banked, so the plainest way a caller reports
        # the problem -- "आवाज़ नहीं आ रही" -- missed "आवाज़ आ रही" because
        # the negation sits between the two halves and broke the contiguous
        # phrase. On UP_Election_Survey_2026 (2026-09-09) callers picked up
        # into a greeting already in progress and said exactly these; they
        # scored unknown, spent the re-ask budget, and got no replay of the
        # question they had missed.
        *_CANNOT_HEAR_PHRASES,
    ]),
    ("misheard_complaint", [
        "you don't understand", "you dont understand",
        "you are not understanding", "you are not listening",
        "aap samajh nahi rahe", "aap sun nahi rahe",
        "आप समझ नहीं रहे", "आप सुन नहीं रहे",
    ]),
    ("confusion", [
        "i don't understand", "i dont understand", "i am confused",
        "this is confusing", "samajh nahi aa raha", "samajh nahi aaya",
        "मुझे समझ नहीं आ रहा", "समझ नहीं आया", "मैं उलझन में हूँ",
        # The verb-final orders. Only "समझ नहीं आया" was banked, so "यह नही
        # समझा" fell through to the Gemini classifier, which read the नही
        # as a refusal: on LOCAL-67e802750ada (2026-09-09) a caller who
        # said he had not understood the consent question was recorded as
        # survey_consent=negate and hung up on. A caller reporting
        # confusion is asking to hear it again, never declining.
        #
        # These forms are SHORT-REPLY-ONLY (see _SHORT_ONLY_CONFUSION):
        # समझा takes an object, so inside a sentence the same words are a
        # complaint about somebody else's understanding -- "सरकार ने हमें
        # कुछ नहीं समझा" is a survey answer, found as a false positive by
        # the adversarial probe on 2026-09-09. A caller reporting his own
        # confusion says it in a handful of words.
        "नहीं समझा", "नही समझा", "समझा नहीं", "समझा नही",
        "समझ नहीं पाया", "समझ नही पाया", "समझ नहीं पाए",
        "nahi samjha", "nahin samjha", "samjha nahi", "samjha nahin",
        "samajh nahi paya", "samajh nahi payi",
        # The impersonal frame, matched at any length but only when the
        # caller is the one confused (see _IMPERSONAL_CONFUSION).
        *sorted(_IMPERSONAL_CONFUSION),
    ]),
    ("multiple_calls", [
        "too many calls", "multiple calls", "calling again and again",
        "you keep calling", "every day you call", "baar baar call",
        "roz call", "itni calls", "बार बार कॉल", "रोज़ कॉल",
    ]),
    ("service_issue", [
        "poor service", "bad service", "bad experience",
        "service is bad", "service kharab", "bura experience",
        "सर्विस खराब", "बुरा अनुभव", "सेवा खराब",
    ]),
    ("repeat", [
        "repeat", "say again", "say that again", "come again", "not clear",
        "फिर से", "दोबारा", "स्पष्ट नहीं",
        "మళ్లీ చెప్పండి", "అర్థం కాలేదు",
    ]),
    ("bot_identity", [
        "who are you", "what is your name", "what's your name",
        "what is name", "tell me your name", "may i know your name",
        "your name please", "are you a bot", "are you a machine",
        "robot", "automated call",
        "आप कौन हैं", "आपका नाम क्या है", "तुम्हारा नाम क्या है",
        "नाम क्या है", "अपना नाम बताइए",
        "क्या आप मशीन हैं", "क्या आप बॉट हैं",
        "మీరు ఎవరు", "మీ పేరు ఏమిటి", "మీరు బాట్ ఆ",
        # Call-purpose questions. In the 2026-09-01 PM-KISAN batch these
        # were ~30% of all Gemini fallbacks, each answered with the same
        # boilerplate identity line at ~2.7s + LLM cost; the local identity
        # response is the same content at fast-path latency. Phrases are
        # full questions on purpose -- a bare "कौन सी?" or "किसने?" can be a
        # stage answer and must keep flowing to context-aware routing.
        "why are you calling", "why did you call", "what is this call",
        "what is this about", "where are you calling from",
        "which company", "which department", "what call is this",
        "कहाँ से बोल रहे", "कहां से बोल रहे", "कहाँ से बोल रही",
        "कहां से बोल रही", "कहाँ से कॉल", "कहां से कॉल",
        "कहाँ से फोन", "कहां से फोन", "किस लिए कॉल", "किसलिए कॉल",
        "क्यों कॉल किया", "क्यों फोन किया", "काहे को फोन",
        "कौन बोल रहा है", "कौन बोल रही है", "कौन बोल रहे हैं",
        "किस विभाग से", "कौन सी कंपनी", "किस कंपनी से",
        "कैसी कॉल है", "कैसा कॉल है", "यह कॉल क्यों",
        "kahan se bol rahe", "kaun bol raha", "kis liye call",
        "kyu call kiya", "kyon phone kiya",
        "ఎందుకు కాల్ చేశారు", "ఎక్కడ నుండి మాట్లాడుతున్నారు",
        "ఏ కంపెనీ నుండి", "ఎవరు మాట్లాడేది",
    ]),
    # "अधिकारी से बात" is deliberately left narrow: in a grievance survey a
    # caller describing "मैंने अधिकारी से बात की थी" is giving an answer,
    # not asking to be transferred.
    ("transfer_request", [
        "manager", "agent", "human", "representative", "supervisor", "transfer me",
        "connect me", "मैनेजर", "एजेंट", "किसी अधिकारी से बात",
        "इंसान से बात", "आदमी से बात", "बात कराइए", "बात कराओ", "बात कराएं",
        "మేనేజర్", "ఏజెంట్", "మనిషితో మాట్లాడాలి",
    ]),
    ("callback", [
        "call me later", "call back", "callback", "call tomorrow",
        "not now", "i am busy", "बाद में कॉल", "कल कॉल", "अभी व्यस्त",
        "देर बाद कॉल", "शाम को कॉल", "बाद में बात", "अभी समय नहीं",
        # "try later." missed this bank on the 2026-09-03 batch; the LLM then
        # PROMISED a callback in prose and re-asked the question instead of
        # entering the callback flow -- worst of both worlds. "दोबारा कॉल" and
        # "फिर कॉल" are deliberately NOT here: callback and stop_dnc are both
        # safety intents whose tie breaks on phrase length, and those longer
        # markers would out-rank stop_dnc's "कॉल मत" stem on "दोबारा कॉल मत
        # कीजिए", booking a callback for someone demanding never to be called.
        "try later", "try again later", "try after some time", "call later",
        "phone later", "बाद में ट्राई", "बाद में फोन",
        # "शाम के टाइम बात करियो ना" twice on LOCAL-05d09c7c51bd
        # (2026-10-14); the survey carried on until the caller hung up.
        "शाम को बात", "शाम को फोन", "शाम के टाइम बात", "शाम के टाइम करियो",
        "शाम के टाइम कॉल", "शाम के समय बात", "शाम के समय कॉल",
        "रात को बात", "रात को कॉल", "रात को फोन",
        "తర్వాత ప్రయత్నించండి", "మళ్ళీ కాల్",
    ]),
    ("not_interested", [
        "not interested", "no thanks", "don't want", "dont want", "not required",
        "मुझे रुचि नहीं", "नहीं चाहिए", "जरूरत नहीं",
        "रुचि नहीं", "दिलचस्पी नहीं", "इच्छा नहीं",
        # Callers say the English loanword far more often than "रुचि". On the
        # 2026-08-29 batch "मुझे कोई इंटरेस्ट नहीं है" was captured as a survey
        # answer instead of ending the call.
        "इंटरेस्ट नहीं", "इंट्रेस्ट नहीं", "interest nahi", "koi interest nahi",
        "मतलब नहीं", "लेना देना नहीं", "काम नहीं", "नहीं करना",
        "ఆసక్తి లేదు", "వద్దు", "అవసరం లేదు", "ఇష్టం లేదు",
    ]),
    ("affirm", [
        "yes", "yeah", "yep", "sure", "okay", "ok", "hmm", "hm", "hmmm",
        "mhm", "mm hmm", "uh huh", "speaking", "go ahead",
        "you can ask", "please continue", "tell me", "explain", "do it", "proceed",
        "हाँ", "हां", "जी", "हम्म", "बिल्कुल", "पूछिए", "बता दीजिए", "कर दीजिए", "आगे बढ़िए",
        "అవును", "అవునండి", "సరే", "చెప్పండి", "కొనసాగించండి", "చేయండి",
        "తెలుసు", "విన్నాను", "హా",
        "ஆம்", "சரி", "சொல்லுங்கள்",
        "ಹೌದು", "ಸರಿ", "ಹೇಳಿ",
        "അതെ", "ശരി", "പറയൂ",
    ]),
    ("negate", [
        "no", "nope", "not correct", "not now", "cannot", "can't", "do not",
        "नहीं", "नही", "गलत है", "सही नहीं", "मत कीजिए",
        # తెలియదు / వినలేదు are "don't know" / "haven't heard": on a binary
        # awareness question they are the no-branch, and the ECI info branch
        # is exactly for these callers.
        "లేదు", "లేదండి", "కాదు", "కాదండి", "సరైంది కాదు",
        "తెలియదు", "వినలేదు",
        "இல்லை", "வேண்டாம்",
        "ಇಲ್ಲ", "ಬೇಡ",
        "ഇല്ല", "വേണ്ട",
    ]),
]

SOCIAL_GREETING_EXACT = {
    "hello",
    "hi",
    "hey",
    "hello hello",
    "namaste",
    "namaskar",
    "ram ram",
    "नमस्ते",
    "नमस्कार",
    "राम राम",
    "हेलो",
    "हैलो",
    "हलो",
    "हेलो हेलो",
    "हैलो हैलो",
    "నమస్తే",
    "నమస్కారం",
    "హలో",
}

GOODBYE_EXACT = {
    "bye",
    "goodbye",
    "good bye",
    "bye bye",
    "thank you bye",
    "thanks bye",
    "phone rakh raha hoon",
    "phone rakh rahi hoon",
    "theek hai rakhta hoon",
    "रखता हूँ",
    "रखती हूँ",
    "ठीक है रखता हूँ",
    "बाय",
}


LANGUAGE_SWITCH_RULES: Dict[str, List[str]] = {
    "en-IN": [
        "speak english", "speak in english", "english please", "continue in english",
        "tell me in english", "can you speak english", "इंग्लिश में", "अंग्रेजी में",
    ],
    "hi-IN": [
        "speak hindi", "speak in hindi", "hindi please", "continue in hindi",
        "can you speak hindi", "can you speak to me in hindi",
        "talk to me in hindi", "reply in hindi", "answer in hindi",
        "hindi mein bolo", "hindi mein baat karo",
        "हिंदी में", "हिन्दी में",
    ],
    "te-IN": [
        "speak telugu", "speak in telugu", "telugu please", "తెలుగులో మాట్లాడండి",
    ],
    "ta-IN": [
        "speak tamil", "speak in tamil", "tamil please", "தமிழில் பேசுங்கள்",
    ],
    "kn-IN": [
        "speak kannada", "speak in kannada", "kannada please", "ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡಿ",
    ],
    "ml-IN": [
        "speak malayalam", "speak in malayalam", "malayalam please", "മലയാളത്തിൽ സംസാരിക്കുക",
    ],
}


SAFETY_INTENTS = {
    "stop_dnc",
    "wrong_person",
    "repeat",
    "bot_identity",
    "transfer_request",
    "callback",
    # A network announcement is not a person. It must outrank callback in
    # particular: the Airtel busy message ends in "please try later", and
    # at priority 60 the announcement lost to callback's "try later" at
    # 100 -- on LOCAL-87d8aabd474c (2026-09-09) the announcement was then
    # SAVED as the caller's requested callback time. Nothing an
    # answering machine says may ever be stored as an answer.
    "voicemail",
    # An explicit request to hang up outranks any stage choice; storing it as
    # an answer and carrying on is the rudest thing the bot can do.
    "end_call_request",
    # Refusing to take part is not a survey answer. The conversation
    # simulator caught "मुझे कोई इंटरेस्ट नहीं है" being written in as the
    # district answer while the survey carried on to the next question --
    # the caller declined and was interviewed regardless.
    "not_interested",
    # The caller says the survey's premise does not hold. Listed here so it
    # outranks a stage choice and is never written into the answers: on
    # 2026-08-29 a caller said five times that he had never filed a grievance
    # and each denial was stored as the answer to a different question.
    "precondition_denied",
}


# Declining ONE question ("अभी बताएंगे नहीं") is not declining the survey.
# On LOCAL-d33ccc1e8b84 (2026-10-08) the classifier read that reply to the
# party question as not_interested and the call was closed; the caller said
# "बीजेपी बीजेपी बीजेपी" over the goodbye.
_WITHHOLD_VERBS = {
    "बताएंगे", "बताएँगे", "बताते", "बताना", "बताऊंगा", "बताऊँगा",
    "बताऊंगी", "बताऊँगी", "बताएगा", "बताएगी",
    "batayenge", "bataenge", "batate", "batana", "bataunga", "bataungi",
}
_WITHHOLD_NEGATIONS = {"नहीं", "नही", "nahi", "nahin", "nhi"}
_WITHHOLD_PHRASES = (
    "won't tell", "wont tell", "will not tell", "not telling",
    "rather not say", "prefer not to say", "गुप्त", "गोपनीय", "secret",
)


# Decline phrases that also occur inside real answers. "सरकार ने कोई काम
# नहीं किया" carries "काम नहीं", "वोट नहीं करना है" carries "नहीं करना", and
# on the 2026-10-09 batch "मेरी बात के लिए कोई मतलब नहीं है" ended a survey
# seven answers in. Once the caller has consented and answered, they only
# decline the call when they also mention the call itself.
_SOFT_DECLINE_PHRASES = frozenset({
    "मतलब नहीं", "लेना देना नहीं", "काम नहीं", "नहीं करना", "नहीं चाहिए",
    "जरूरत नहीं",
})
_CALL_REFERENCE_TOKENS = frozenset({
    "सर्वे", "सवाल", "फोन", "फ़ोन", "कॉल", "call", "phone", "survey",
})
# Bare "बात" is also "matter" ("मेरी बात के लिए कोई मतलब नहीं"), so only
# talking itself counts.
_CALL_REFERENCE_PHRASES = ("बात कर", "बात नहीं", "baat kar", "baat nahi")


def soft_decline_mid_survey(
    match: Dict[str, Any], text: str, answers: Dict[str, Any],
) -> bool:
    if match.get("intent") != "not_interested":
        return False
    if str(match.get("matched_phrase") or "") not in _SOFT_DECLINE_PHRASES:
        return False
    cleaned = clean_text(text)
    if _CALL_REFERENCE_TOKENS & set(cleaned.split()) or any(
        phrase in cleaned for phrase in _CALL_REFERENCE_PHRASES
    ):
        return False
    return any(
        value not in (None, "")
        and not key.startswith("_")
        and "__" not in key
        and not key.startswith("callback_")
        for key, value in answers.items()
    )


def withholds_answer(text: str) -> bool:
    """The caller refuses to share this answer, not to take the call."""
    lowered = str(text or "").lower()
    if any(phrase in lowered for phrase in _WITHHOLD_PHRASES):
        return True
    tokens = set(clean_text(lowered).split())
    return bool(tokens & _WITHHOLD_VERBS) and bool(
        tokens & _WITHHOLD_NEGATIONS
    )


def free_text_answer_is_safe(
    stage_def: Dict[str, Any],
    routes: Dict[str, Any],
) -> bool:
    """Whether an unmatched reply can be captured without misrouting the call.

    Free text used to be captured only at stages with no menu at all. That
    refused every survey question that also listed haan/nahin, so a caller who
    answered "हजारीबाग से बोल रहा हूं" to "are you from {district} district?"
    had nothing captured and was told to answer yes or no instead — the reply
    matched no phrase, so the turn fell through to the yes/no clarification and
    the caller repeated themselves into a loop.

    The menu only has to win when it decides *where the call goes*. Once every
    answer-bearing route lands on the stage's own `next`, the branch the caller
    picks cannot change the path, so their actual words are worth more than the
    menu. Stages that genuinely fork — greeting, where negate means wrong
    person, or satisfaction, where negate opens the dissatisfied branch — still
    refuse and clarify.
    """

    answer_routes = {
        intent: target
        for intent, target in (routes or {}).items()
        if intent not in SAFETY_INTENTS
    }

    if not answer_routes and not (stage_def.get("choices") or {}):
        return True

    next_stage = stage_def.get("next")
    if not next_stage:
        return False

    return all(target == next_stage for target in answer_routes.values())


def campaign_allows_language(
    config: Dict[str, Any],
    language: str,
) -> bool:
    """Whether the campaign can actually converse in this language.

    On the 2026-08-31 ECI Telugu call the recognizer returned the single word
    "हिंदी" and the session switched to Hindi, even though that campaign has no
    Hindi dialogue: STT then listened for Hindi while the bot kept speaking
    Telugu. Honouring a switch we cannot fulfil is worse than ignoring it, so
    the request is only accepted for a language the campaign actually carries.

    A campaign that declares no languages at all is left unconstrained, which
    keeps every existing bilingual campaign behaving exactly as before.
    """

    from .bilingual_dialogue import normalize_dialogue_language

    requested = normalize_dialogue_language(language, fallback="")
    if not requested:
        return False

    allowed = {
        normalize_dialogue_language(code, fallback="")
        for code in (config.get("supported_languages") or [])
    }
    default_language = normalize_dialogue_language(
        config.get("default_language"), fallback="",
    )
    if default_language:
        allowed.add(default_language)
    allowed.discard("")

    if not allowed:
        return True
    return requested in allowed


def detect_requested_language_intent(
    text: str,
) -> Optional[str]:
    """
    Change language only when the customer explicitly requests it.

    Ordinary statements such as:
      - Yes
      - Okay
      - Aap please continue
      - Haan boliye

    must not change the session language.
    """

    import re

    normalized = re.sub(
        r"[^a-z0-9\u0900-\u097f]+",
        " ",
        str(text or "").lower(),
    ).strip()

    if not normalized:
        return None

    english_terms = (
        "english",
        "इंग्लिश",
        "अंग्रेजी",
        "अंग्रेज़ी",
    )

    hindi_terms = (
        "hindi",
        "हिंदी",
        "हिन्दी",
    )

    request_cues = (
        "speak",
        "speek",
        "talk",
        "continue",
        "switch",
        "switching",
        "change",
        "please",
        "can you",
        "could you",
        "speak ine",
        "स्पीक",
        "कैन यू",
        "बोल",
        "बोलिए",
        "बात",
        "में",
    )

    def language_requested(
        language_terms: tuple[str, ...],
    ) -> bool:
        has_language = any(
            term in normalized
            for term in language_terms
        )

        if not has_language:
            return False

        # A single language name is treated as an explicit request.
        if normalized in language_terms:
            return True

        return any(
            cue in normalized
            for cue in request_cues
        )

    english_requested = language_requested(
        english_terms
    )

    hindi_requested = language_requested(
        hindi_terms
    )

    if english_requested and not hindi_requested:
        return "en-IN"

    if hindi_requested and not english_requested:
        return "hi-IN"

    # When both languages are mentioned in an explicit request,
    # use whichever language name appears last.
    if english_requested and hindi_requested:
        english_position = max(
            normalized.rfind(term)
            for term in english_terms
        )

        hindi_position = max(
            normalized.rfind(term)
            for term in hindi_terms
        )

        if english_position > hindi_position:
            return "en-IN"

        return "hi-IN"

    return None


_LANGUAGE_REQUEST_SPLIT_RE = re.compile(
    r"\s*(?:[,;]|[.!?।॥]+\s*|\bbut\b|\bhowever\b|\band\b|लेकिन|परंतु|मगर|और)\s*",
    re.IGNORECASE,
)
_LANGUAGE_REQUEST_PHRASE_RE = re.compile(
    r"(?:"
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?"
    r"(?:speak|talk|continue|switch|change)(?:\s+(?:to|in))?\s+"
    r"(?:english|hindi)"
    r"|(?:please\s+)?(?:speak|talk|continue|switch|change)"
    r"(?:\s+(?:to|in))?\s+(?:english|hindi)"
    r"|(?:english|hindi)\s+(?:please\s+)?"
    r"(?:speak|talk|continue|switch|change)"
    r"|(?:hindi|english)\s+(?:mein|me)\s+(?:boliye|bolo|baat karo)"
    r"|(?:हिंदी|हिन्दी|इंग्लिश|अंग्रेजी|अंग्रेज़ी)\s+में\s+"
    r"(?:बोलिए|बोलो|बोलें|बात कीजिए|बात करें)"
    r"|(?:कृपया\s+)?(?:हिंदी|हिन्दी|इंग्लिश|अंग्रेजी|अंग्रेज़ी)\s+"
    r"(?:बोलिए|बोलो|बोलें)"
    r")",
    re.IGNORECASE,
)


def language_request_remainder(text: str, requested_language: str) -> str:
    """Return substantive words said alongside an explicit language request.

    A pure request returns an empty string. Strong clause boundaries are used
    first so free-text values remain byte-for-byte intact; a phrase-level
    fallback handles compact forms such as "yes please speak Hindi".
    """

    original = str(text or "").strip()
    if not original or not requested_language:
        return original

    clauses = [
        clause.strip(" \t,;.!?।॥")
        for clause in _LANGUAGE_REQUEST_SPLIT_RE.split(original)
        if clause.strip(" \t,;.!?।॥")
    ]
    kept = [
        clause
        for clause in clauses
        if detect_requested_language_intent(clause) != requested_language
    ]
    if kept and len(kept) < len(clauses):
        return ", ".join(kept).strip()
    if not kept and len(clauses) > 1:
        return ""

    stripped = _LANGUAGE_REQUEST_PHRASE_RE.sub(" ", original)
    stripped = re.sub(
        r"^\s*(?:but|however|and|लेकिन|परंतु|मगर|और)\b[\s,;:-]*",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(
        r"[\s,;:-]*(?:but|however|and|लेकिन|परंतु|मगर|और)\s*$",
        "",
        stripped,
        flags=re.IGNORECASE,
    )
    stripped = re.sub(r"\s+", " ", stripped).strip(" \t,;.!?।॥")
    # Detection said this was a request but no known phrase could be removed.
    # Re-asking is safer than storing the request itself as an address/answer.
    return "" if stripped == original.strip(" \t,;.!?।॥") else stripped


def safe_terminal_stage(
    config: Dict[str, Any],
    preferred: Sequence[str] = (),
) -> Optional[str]:
    """Find a valid, non-transfer end stage without relying on its name."""

    stages = config.get("stages") or {}
    for name in preferred:
        stage = stages.get(name)
        if isinstance(stage, dict) and (
            stage.get("end") is True or stage.get("action") == "end_call"
        ):
            return str(name)
    for name, stage in stages.items():
        if not isinstance(stage, dict) or stage.get("transfer"):
            continue
        normalized_name = str(name).strip().lower()
        if any(
            marker in normalized_name
            for marker in ("wrong_person", "wrong_number", "stop_dnc", "do_not_call")
        ):
            continue
        if stage.get("end") is True or stage.get("action") == "end_call":
            return str(name)
    return None


def normalize_short_confirmation(text: str) -> str:
    """Fold frequent short STT variants without changing longer utterances."""

    value = clean_text(text)
    tokens = value.split()
    if len(tokens) > 8:
        return value
    aliases = {
        "yas": "yes",
        "yah": "yes",
        "u": "you",
        "tel": "tell",
        "mi": "me",
        # STT writes the noun for the adjective: "बिल्कुल असंतोष" was the
        # caller's "बिल्कुल असंतुष्ट" on LOCAL-11ffb9a9eb49 (2026-10-09).
        "संतोष": "संतुष्ट",
        "असंतोष": "असंतुष्ट",
        "सन्तुष्ट": "संतुष्ट",
        "असन्तुष्ट": "असंतुष्ट",
    }
    # "ya" is a confirmation only when it is the whole utterance. In Hindi it
    # means "or" and separates the options in every menu question ("portal
    # par, jan seva kendra me, ya zila adhikari ke paas?"), so folding it
    # mid-phrase rewrote the district_officer phrase "block ya zila officer"
    # into "block yes zila officer" -- which donated the token "yes" to that
    # bucket and made every affirmation at the stage answer
    # district_officer (Lavanya, 2026-09-07).
    if tokens == ["ya"]:
        return "yes"
    return " ".join(aliases.get(token, token) for token in tokens)


# Exact-match routing for one-word confused fragments (see the lookup in
# detect_common_intent). Keys must be post-clean_text: lowercase, no danda,
# no punctuation. "क्या"/"कौन सा" ask for a repetition of what was said;
# the "कौन" family asks who is calling; "हूं"/"बोल रहा" are echo-form yes
# to "क्या मेरी बात X जी से हो रही है?"; "बोलो" grants permission to
# continue exactly like the listed "बोलिए"/"बताइए".
_SHORT_FRAGMENT_EXACT: Dict[str, str] = {
    # who? -> identity line + stage resume
    "कौन": "bot_identity",
    "कौन है": "bot_identity",
    "कौन हैं": "bot_identity",
    "कौन जी": "bot_identity",
    "किसका": "bot_identity",
    "किसका फोन": "bot_identity",
    "क्यों": "bot_identity",
    "kaun": "bot_identity",
    "kaun hai": "bot_identity",
    "kiska": "bot_identity",
    # what? / which one? -> say that again
    "क्या": "repeat",
    "क्या बोले": "repeat",
    "क्या कहा": "repeat",
    "कौन सा": "repeat",
    "कौन सी": "repeat",
    "kya": "repeat",
    "ఏమిటి": "repeat",
    "ఏంటి": "repeat",
    # echo-form yes ("(I) am (speaking)") and speak-permission
    "हूं": "affirm",
    "हूँ": "affirm",
    "जी हूं": "affirm",
    "जी हूँ": "affirm",
    "बोल रहा": "affirm",
    "बोल रही": "affirm",
    # echo of "क्या मेरी बात X जी से हो रही है?" — "(हाँ,) हो रही है"
    # confirms identity. Question forms ("किससे बात हो रही है") are longer
    # strings and never hit this exact-match table.
    "हो रही है": "affirm",
    "हो रही": "affirm",
    "तो हो रही है": "affirm",
    "हां हो रही है": "affirm",
    "हाँ हो रही है": "affirm",
    "बात हो रही है": "affirm",
    "जी हो रही है": "affirm",
    "हां सर": "affirm",
    "हाँ सर": "affirm",
    "जी सर": "affirm",
    "जी जी": "affirm",
    # clean_text keeps hyphens, so doubled forms arrive hyphenated.
    "जी-जी": "affirm",
    "हां-हां": "affirm",
    "हाँ-हाँ": "affirm",
    "बोलो": "affirm",
    "बोलो भाई": "affirm",
    "हां बोलो": "affirm",
    "हाँ बोलो": "affirm",
    "bolo": "affirm",
    # "सुनाओ" ("let's hear it") and the softening "...ना" tag on any of
    # these imperatives: "अरे, सुनाओ ना" to "may I ask you a few questions"
    # was heard as a no on the "ना" (LOCAL-8a8bb022a25a, 2026-10-15).
    "सुनाओ": "affirm",
    "सुनाइए": "affirm",
    "सुनाइये": "affirm",
    "सुनाओ ना": "affirm",
    "अरे सुनाओ ना": "affirm",
    "अरे सुनाओ": "affirm",
    "हां सुनाओ": "affirm",
    "हाँ सुनाओ": "affirm",
    "बोलो ना": "affirm",
    "अरे बोलो ना": "affirm",
    "हां बोलो ना": "affirm",
    "हाँ बोलो ना": "affirm",
    "बताओ": "affirm",
    "बताओ ना": "affirm",
    "हां बताओ": "affirm",
    "हाँ बताओ": "affirm",
    "पूछो": "affirm",
    "पूछो ना": "affirm",
    "sunao": "affirm",
    "sunao na": "affirm",
    "bolo na": "affirm",
    "batao": "affirm",
    "batao na": "affirm",
}


_AFFIRM_THEN_WHO_RE = re.compile(
    r"^(?:हां|हाँ|हा|हूँ|जी|हां जी|हाँ जी|जी हां|जी हाँ|yes|haan|han|ha|ji)"
    r"(?:\s+(?:जी|sir|सर))?"
    r"\s+(?:कौन|कोन|kaun|kon|who)"
    r"(?:\s+(?:बोल|बोल रहे|बोल रहे हैं|बोल रहा|बोल रहा है|बोल रही|बोल रही है|"
    r"है|हैं|साहब|जी|bol rahe|bol raha|is this|is it|are you|are u))*$"
)


def detect_common_intent(text: str) -> Dict[str, Any]:
    """
    Detect universal conversation intents locally.

    Short YES/NO replies are handled with exact normalized matching.
    This keeps normal conversational replies fast while preventing
    sentences such as:

        "yes but what is the interest rate"

    from being reduced to a plain affirmative intent.
    """
    value = clean_text(text)

    if not value:
        return {
            "intent": "unknown",
            "confidence": 0.0,
            "priority": 0,
            "source": "universal_intent",
            "matched_phrase": "",
        }

    # "नमस्कार जी" is a greeting, not a confirmation of identity, but it
    # missed the exact-match set and then matched affirm on the bare "जी"
    # token, so callers who merely said hello were recorded as confirming
    # they were the right person. Strip trailing honorifics first.
    greeting_value = value
    for _honorific in ("जी", "सर", "मैडम", "ji", "sir", "madam"):
        if greeting_value.endswith(" " + _honorific):
            greeting_value = greeting_value[: -(len(_honorific) + 1)].strip()

    if value in SOCIAL_GREETING_EXACT or greeting_value in SOCIAL_GREETING_EXACT:
        return {
            "intent": "social_greeting",
            "confidence": 0.99,
            "priority": 90,
            "source": "universal_intent",
            "matched_phrase": value,
        }

    if value in GOODBYE_EXACT:
        return {
            "intent": "goodbye",
            "confidence": 0.99,
            "priority": 100,
            "source": "universal_intent",
            "matched_phrase": value,
        }

    # One-word confused fragments, matched EXACTLY (never as substrings:
    # "क्या" appears inside every Hindi question). On the 2026-09-01
    # 500-call batch these were the largest Gemini category -- 137 of 201
    # grounded answers happened at the greeting for fragments like "कौन?"
    # (5x), "बोलो।" (4x) and "हूं।" (4x), each paying ~1.4s and LLM cost for
    # what is deterministically an identity line, a re-prompt, or a yes.
    fragment_intent = _SHORT_FRAGMENT_EXACT.get(value)
    if fragment_intent:
        return {
            "intent": fragment_intent,
            "confidence": 0.95,
            "priority": 85,
            "source": "universal_intent",
            "matched_phrase": value,
        }

    # Conservative normalization for short noisy STT confirmations only.
    # Examples:
    #   "yas tel mi"       -> "yes tell me"
    #   "ya u can speak"   -> "yes you can speak"
    #   "yas u can continue" -> "yes you can continue"
    fast_value = normalize_short_confirmation(value)

    # ------------------------------------------------------------------
    # GLOBAL FAST AFFIRM
    # ------------------------------------------------------------------
    affirm_exact = {
        # English short replies
        "yes",
        "yeah",
        "yea",
        "yep",
        "yup",
        "ya",
        "yah",
        "yas",
        "sure",
        "okay",
        "ok",
        "correct",
        "right",
        "hmm",
        "hm",
        "hmmm",
        "mhm",
        "mm hmm",
        "uh huh",
        "uh-huh",

        # Repeated short STT variants
        "yes yes",
        "yeah yeah",
        "ya ya",
        "yah yah",
        "yas yas",
        "yep yep",
        "yes yeah",
        "yeah yes",
        "yes yep",
        "okay yes",
        "ok yes",

        # Identity confirmation
        "speaking",
        "yes speaking",
        "yeah speaking",
        "yes i am",
        "yeah i am",
        "ya i am",
        "yah i am",
        "yas i am",
        "i am",
        "i am speaking",
        "yes i am speaking",
        "yeah i am speaking",
        "this is me",
        "yes this is me",
        "yeah this is me",
        "that is me",
        "yes that is me",
        "thats me",
        "yes thats me",
        "that is correct",
        "yes that is correct",
        "thats correct",
        "yes thats correct",

        # Permission / continue
        "go ahead",
        "please go ahead",
        "you can speak",
        "u can speak",
        "yes you can speak",
        "yeah you can speak",
        "ya you can speak",
        "yah you can speak",
        "yas you can speak",
        "yes u can speak",
        "yeah u can speak",
        "you may speak",
        "please speak",
        "tell me",
        "yes tell me",
        "yeah tell me",
        "ya tell me",
        "yah tell me",
        "yes please tell me",
        "yeah please tell me",
        "yes yes you can speak",
        "yes yes u can speak",
        "continue",
        "please continue",
        "you can continue",
        "u can continue",
        "yes you can continue",
        "yes continue",
        "yeah continue",
        "sure go ahead",
        "yes sure",
        "yeah sure",

        # Hindi / Hinglish
        "haan",
        "han",
        "haan ji",
        "han ji",
        "ji",
        "ji haan",
        "ji han",
        "haan haan",
        "han han",

        # Devanagari / common STT variants
        "हाँ",
        "हां",
        "जी",
        "जी हाँ",
        "जी हां",
        "हाँ जी",
        "हां जी",
        "हाँ हाँ",
        "हां हां",
        "यस",
        "येस",
        "हम्म",

        # "That's right" confirmations. 2026-09-01 batch: "सही है।" on the
        # greeting identity question fell to Gemini (2.4s boilerplate).
        # The ACK_NOT_ANSWER guard keeps these from swallowing answers on
        # stages that expect a spoken value. "ठीक (है)" stays out: it is a
        # real answer to "was the process easy?".
        "सही है",
        "सही",
        "एकदम सही",
        "बिल्कुल",
        "बिलकुल",
        "बिल्कुल सही",
        "जरूर",
        "ज़रूर",
        "sahi hai",
        "bilkul",
        "bilkul sahi",

        # Echo-form yes to the greeting "क्या मेरी बात X जी से हो रही है?" --
        # Hindi answers the verb, mirroring the Telugu "ఉంది" echo forms.
        "हो रही है",
        "हाँ हो रही है",
        "हां हो रही है",
        "बात हो रही है",
        "हाँ बात हो रही है",
        "हां बात हो रही है",
        "बोल रहा हूँ",
        "बोल रहा हूं",
        "बोल रही हूँ",
        "बोल रही हूं",
        "मैं बोल रहा हूँ",
        "मैं बोल रहा हूं",
        "मैं बोल रही हूँ",
        "मैं बोल रही हूं",
        "मैं ही हूँ",
        "मैं ही हूं",
        "मैं ही बोल रहा हूं",
        "मैं ही बोल रही हूं",
        "वही बोल रहा हूं",
        "वही बोल रही हूं",
        "ho rahi hai",
        "haan ho rahi hai",
        "bol raha hun",
        "bol raha hoon",
        "bol rahi hun",
        "bol rahi hoon",
        "main hi hun",
        "main hi hoon",
        "main bol raha hoon",
        "main bol rahi hoon",
        # Echo-form yes to the consent line "...क्या दो मिनट बात हो सकती
        # है?" -- the same verb-answer as above. Without these, "हो सकती
        # है" was a three-token slice of the bot's own sentence and the
        # live echo filter threw it away; the caller heard silence and
        # then a presence check (production logs, 2026-10-17).
        "हो सकती है",
        "हो सकता है",
        "हाँ हो सकती है",
        "हां हो सकती है",
        "बात हो सकती है",
        "हाँ बात हो सकती है",
        "हां बात हो सकती है",
        "बिल्कुल हो सकती है",
        "ho sakti hai",
        "haan ho sakti hai",
        "baat ho sakti hai",
        "haan baat ho sakti hai",
        "येस टेल मी",
        "यस टेल मी",
        "येस यू कैन स्पीक",
        "यस यू कैन स्पीक",
        "येस प्लीज टेल मी",
        "यस प्लीज टेल मी",
        "बताइए",
        "बोलिए",
        "बोलिये",
        "कंटिन्यू",
        "यू कैन कंटिन्यू",

        # Telugu (ECI). Without these every Telugu "yes" fell through to
        # Gemini, whose grounded answer restated the greeting -- heard as
        # "the greeting is looping" on all three 2026-08-31 test calls.
        # మాట్లాడవచ్చు/మాట్లాడొచ్చు ("you may speak") is the natural echo
        # answer to the permission question and appeared on every call.
        "అవును",
        "అవునండి",
        "సరే",
        "సరేనండి",
        "హా",
        "చెప్పండి",
        "మాట్లాడండి",
        "మాట్లాడవచ్చు",
        "మాట్లాడొచ్చు",
        "మాట్లాడచ్చు",
        "కొనసాగించండి",
        # Awareness-question yes: "I know" / "I have heard". Plural forms
        # included: callers answer for the household ("విన్నాము").
        "తెలుసు",
        "తెలుసండి",
        "విన్నాను",
        "విన్నాము",
        "విన్నాం",
        "తెలుసము",
        # Echo-form yes to "...ఉందా?" questions ("is it there/registered?"):
        # Telugu answers the verb, not "yes". Live call 2026-08-31 12:23:
        # the caller said "ఉంది" twice to the voter-registration question
        # and looped on Gemini re-asks both times.
        "ఉంది",
        "ఉందండి",
        "నమోదు అయి ఉంది",
        "నమోదు అయింది",
    }

    if fast_value in affirm_exact:
        return {
            "intent": "affirm",
            "confidence": 0.99,
            "priority": 90,
            "source": "global_local_affirm_fast_path",
            "matched_phrase": fast_value,
        }

    # "हां, कौन?" is a yes followed by "who is this": the caller confirmed
    # and wants to know who is calling. It used to go to the model as a
    # question, which answered with the identity line and asked the name
    # again (LOCAL-0b8cc48ab836, 2026-10-17). The next stage's line already
    # introduces the bot, so the yes is what to act on.
    if _AFFIRM_THEN_WHO_RE.match(fast_value):
        return {
            "intent": "affirm",
            "confidence": 0.97,
            "priority": 90,
            "source": "global_local_affirm_then_who",
            "matched_phrase": fast_value,
        }

    # Allow short combinations made ONLY from affirmative tokens.
    # Example:
    #   yes yeah
    #   yas yes
    #   haan ji
    #
    # Arbitrary extra words are deliberately not accepted here.
    affirm_tokens = {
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
        "hmm",
        "hm",
        "hmmm",
        "mhm",
        "haan",
        "han",
        "ji",
        "हाँ",
        "हां",
        "जी",
        "यस",
        "येस",
        "हम्म",
        # "हाँ जी" is the commonest yes on these calls and matches above as
        # two affirmative tokens -- but only when the recognizer puts the
        # space in. Written as one word it matched nothing at all: not the
        # exact list, not the token list, and not binary_polarity, so the
        # turn went to the model and cost ~1.8s instead of ~10ms.
        "हांजी",
        "हाँजी",
        "जीहां",
        "जीहाँ",
        "haanji",
        "hanji",
        "haanjee",
        "hanjee",
        "jihaan",
        "jihan",
        "येस टेल मी",
        "यस टेल मी",
        "येस यू कैन स्पीक",
        "यस यू कैन स्पीक",
        "येस प्लीज टेल मी",
        "यस प्लीज टेल मी",
        # Telugu affirmative tokens, so combinations such as
        # "అవును మాట్లాడవచ్చు" and "మాట్లాడొచ్చు సరే" match locally.
        "అవును",
        "అవునండి",
        "సరే",
        "సరేనండి",
        "హా",
        "చెప్పండి",
        "మాట్లాడండి",
        "మాట్లాడవచ్చు",
        "మాట్లాడొచ్చు",
        "మాట్లాడచ్చు",
        "తెలుసు",
        "విన్నాను",
        "ఉంది",
        "ఉందండి",
    }

    tokens = fast_value.split()

    if (
        1 <= len(tokens) <= 4
        and all(token in affirm_tokens for token in tokens)
    ):
        return {
            "intent": "affirm",
            "confidence": 0.99,
            "priority": 90,
            "source": "global_local_affirm_fast_path",
            "matched_phrase": value,
        }

    # ------------------------------------------------------------------
    # GLOBAL FAST NEGATE
    # ------------------------------------------------------------------
    negate_exact = {
        "no",
        "nope",
        "nah",
        "na",
        "no no",
        "nope nope",
        "nah nah",

        "nahi",
        "nahin",
        "nahi ji",
        "nahin ji",
        # Politeness-first order. "जी नहीं!" on LOCAL-32a8e828456b
        # (2026-09-09) scored unknown because only the नहीं-first forms
        # were listed, and a binary stage then discarded the refusal as
        # noise -- the caller said no and the pitch played on regardless.
        "ji nahi",
        "ji nahin",

        "नहीं",
        "नही",
        "ना",
        "नहीं जी",
        "नही जी",
        "जी नहीं",
        "जी नही",

        # Telugu (ECI)
        "కాదు",
        "కాదండి",
        "లేదు",
        "లేదండి",
        "వద్దు",
        "కాదు కాదు",
        "లేదు లేదు",
        # Awareness-question no: "don't know" / "haven't heard". The ECI
        # info branch exists exactly for these callers.
        "తెలియదు",
        "తెలీదు",
        "వినలేదు",
    }

    if value in negate_exact:
        return {
            "intent": "negate",
            "confidence": 0.99,
            "priority": 90,
            "source": "global_local_negate_fast_path",
            "matched_phrase": value,
        }

    # ------------------------------------------------------------------
    # OTHER UNIVERSAL INTENTS
    #
    # affirm/negate are intentionally skipped here because substring or
    # token matching for a short "yes" or "no" could swallow a customer's
    # real question or objection.
    # ------------------------------------------------------------------
    best: Optional[Dict[str, Any]] = None

    for intent, markers in COMMON_INTENT_RULES:

        if canonical_intent(intent) in {"affirm", "negate"}:
            continue

        for marker in markers:
            if (
                marker in _SHORT_ONLY_CONFUSION
                and len(value.split()) > _SHORT_ONLY_CONFUSION_MAX_TOKENS
            ):
                continue
            if (
                marker in _IMPERSONAL_CONFUSION
                and not _impersonal_confusion_is_first_person(value)
            ):
                continue
            if (
                marker in _ABSENCE_WRONG_PERSON
                and not _absence_is_about_the_named_person(value)
            ):
                continue
            if has_phrase(value, marker):
                candidate = {
                    "intent": intent,
                    "confidence": 0.95,
                    "priority": (
                        100
                        if intent in SAFETY_INTENTS
                        else 60
                    ),
                    "source": "universal_intent",
                    "matched_phrase": marker,
                }

                if best is None or (
                    candidate["priority"],
                    len(clean_text(marker)),
                ) > (
                    best["priority"],
                    len(
                        clean_text(
                            best.get(
                                "matched_phrase",
                                "",
                            )
                        )
                    ),
                ):
                    best = candidate

    return best or {
        "intent": "unknown",
        "confidence": 0.0,
        "priority": 0,
        "source": "universal_intent",
        "matched_phrase": "",
    }


_HOLD_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "ek": 1,
    "do": 2,
    "teen": 3,
    "char": 4,
    "panch": 5,
    "chhe": 6,
    "saat": 7,
    "aath": 8,
    "nau": 9,
    "das": 10,
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
}


def requested_hold_seconds(text: str) -> float:
    """Requested wait duration, bounded for live-call safety."""

    value = clean_text(text)
    if not value:
        return max(0.0, min(HOLD_DEFAULT_SECONDS, HOLD_MAX_SECONDS))

    number_pattern = (
        r"(?P<number>\d+(?:\.\d+)?|"
        + "|".join(re.escape(word) for word in _HOLD_NUMBER_WORDS)
        + r")"
    )
    units = (
        (r"(?:मिनट|minutes?|mins?)", 60.0),
        (r"(?:सेकंड|seconds?|secs?)", 1.0),
    )
    seconds = 0.0
    for unit_pattern, multiplier in units:
        match = re.search(
            rf"(?:^|\s){number_pattern}\s*{unit_pattern}(?:\s|$)",
            value,
        )
        if not match:
            continue
        raw_number = match.group("number")
        amount = (
            float(raw_number)
            if re.fullmatch(r"\d+(?:\.\d+)?", raw_number)
            else float(_HOLD_NUMBER_WORDS.get(raw_number, 0))
        )
        seconds = amount * multiplier
        break

    if seconds <= 0:
        seconds = HOLD_DEFAULT_SECONDS
    return max(0.0, min(seconds, HOLD_MAX_SECONDS))




_SENTENCE_SPLIT_RE = re.compile(r"[.!?।॥]+")


def _ends_with_question(text: str) -> bool:
    stripped = str(text or "").strip().rstrip("\"'”’)]}")
    return stripped.endswith("?") or stripped.endswith("？")


def _final_sentence(text: str) -> str:
    parts = [
        part
        for part in _SENTENCE_SPLIT_RE.split(str(text or ""))
        if part.strip()
    ]
    return clean_text(parts[-1]) if parts else ""


def _should_append_pending_prompt(
    spoken_text: str,
    resume_prompt: str,
) -> bool:
    """
    Prevent the bot from asking the same pending stage question twice.

    Example blocked:
      "Just to confirm, am I speaking with Lavanya?"
      +
      "Hello, am I speaking with Lavanya?"

    Example allowed:
      "The interest rate is 11.5%."
      +
      "Would you like me to continue?"
    """
    spoken = str(spoken_text or "").strip()
    resume = str(resume_prompt or "").strip()

    if not resume:
        return False

    if not spoken:
        return True

    spoken_norm = clean_text(spoken)
    resume_norm = clean_text(resume)

    if not resume_norm:
        return False

    # Exact duplicate / already contained.
    if resume_norm in spoken_norm:
        return False

    if spoken_norm in resume_norm:
        return False

    # One question per turn. When the answer already ends by asking something,
    # appending the stage question stacks two questions in a single breath and
    # the caller cannot tell which one to answer.
    if _ends_with_question(spoken):
        return False

    # A stage prompt normally closes with its check-in question. If the answer
    # already carries that closing sentence, appending the prompt replays the
    # whole pitch verbatim behind it.
    resume_tail = _final_sentence(resume)
    if resume_tail and resume_tail in spoken_norm:
        return False

    spoken_tokens = set(spoken_norm.split())
    resume_tokens = set(resume_norm.split())

    # Strong word overlap = likely paraphrase of same question.
    if len(resume_tokens) >= 4:
        overlap = (
            len(spoken_tokens & resume_tokens)
            / len(resume_tokens)
        )

        if overlap >= 0.75:
            return False

    # Known conversational stage-question families.
    question_families = [
        (
            "am i speaking",
            "speaking with",
            "talking to",
            "speaking to",
        ),
        (
            "convenient time",
            "time to speak",
            "good time to speak",
            "couple of minutes",
            "few minutes",
        ),
        (
            "would you like me to continue",
            "would you like to continue",
            "shall i continue",
            "can i continue",
            "may i continue",
        ),
    ]

    for family in question_families:
        spoken_same_family = any(
            phrase in spoken_norm
            for phrase in family
        )

        resume_same_family = any(
            phrase in resume_norm
            for phrase in family
        )

        if spoken_same_family and resume_same_family:
            return False

    return True


def localized_local_intent_answer(
    intent_def: Dict[str, Any],
    language: str,
    fallback_language: str = "en-IN",
) -> str:
    """
    Return an approved local-intent answer without calling Gemini.
    """
    if not isinstance(
        intent_def,
        dict,
    ):
        return ""

    answers = (
        intent_def.get(
            "answer_by_language"
        )
        or {}
    )

    if isinstance(answers, dict):
        candidates = [
            language,
            str(language or "").replace(
                "_",
                "-",
            ),
            fallback_language,
            "en-IN",
        ]

        for candidate in candidates:
            value = str(
                answers.get(candidate)
                or ""
            ).strip()

            if value:
                return value

        for value in answers.values():
            value = str(
                value
                or ""
            ).strip()

            if value:
                return value

    return str(
        intent_def.get("answer")
        or ""
    ).strip()


def detect_campaign_intent(
    config: Dict[str, Any],
    text: str,
) -> Dict[str, Any]:
    """
    Match campaign-local intents.

    match_mode:
      exact  -> entire normalized utterance must match
      phrase -> normal phrase/token matching

    Universal intents are handled before this function and never participate
    in campaign sense matching.
    """
    matches: List[Dict[str, Any]] = []

    normalized_text = clean_text(text)

    for intent_name, intent_def in (
        config.get("local_intents") or {}
    ).items():

        if not isinstance(intent_def, dict):
            continue

        canonical_name = canonical_intent(
            intent_name
        )

        priority = int(
            intent_def.get(
                "priority",
                70,
            )
            or 70
        )

        match_mode = str(
            intent_def.get(
                "match_mode",
                "phrase",
            )
            or "phrase"
        ).strip().lower()

        phrases = (
            intent_def.get("phrases")
            or intent_def.get("keywords")
            or intent_def.get("examples")
            or []
        )

        for phrase in phrases:

            phrase_text = clean_text(
                str(phrase)
            )

            if not phrase_text:
                continue

            if match_mode == "exact":
                matched = (
                    normalized_text
                    == phrase_text
                )
            else:
                matched = has_phrase(
                    normalized_text,
                    phrase_text,
                )

            if not matched:
                continue

            matches.append({
                "intent": canonical_name,
                "confidence": (
                    0.99
                    if match_mode == "exact"
                    else 0.92
                ),
                "priority": priority,
                "source": (
                    "campaign_local_exact_intent"
                    if match_mode == "exact"
                    else "campaign_local_intent"
                ),
                "matched_phrase": str(phrase),
            })

    exact_result = (
        max(
            matches,
            key=lambda item: (
                item["priority"],
                len(clean_text(item.get("matched_phrase", ""))),
            ),
        )
        if matches
        else None
    )

    sense_result: Optional[Dict[str, Any]] = None
    if VOXA_SENSE_SHADOW or VOXA_SENSE_LIVE:
        sense_result = sense_match(
            text,
            config.get("local_intents") or {},
            min_score=VOXA_SENSE_MIN_SCORE,
            min_margin=VOXA_SENSE_MIN_MARGIN,
            min_matched_tokens=VOXA_SENSE_MIN_MATCHED_TOKENS,
            single_token_min_margin=VOXA_SENSE_SINGLE_TOKEN_MIN_MARGIN,
        )
        logger.info(
            "SENSE_MATCH mode=%s exact=%s candidate=%s accepted=%s "
            "score=%.4f margin=%.4f matched_tokens=%s runner_up=%s",
            "live" if VOXA_SENSE_LIVE else "shadow",
            exact_result.get("intent") if exact_result else "unknown",
            sense_result.get("candidate", "unknown"),
            sense_result.get("accepted", False),
            sense_result.get("score", 0.0),
            sense_result.get("margin", 0.0),
            sense_result.get("matched_tokens", 0),
            sense_result.get("runner_up", ""),
        )

    if exact_result:
        return exact_result

    if VOXA_SENSE_LIVE and sense_result and sense_result["accepted"]:
        return {
            "intent": canonical_intent(sense_result["intent"]),
            "confidence": sense_result["score"],
            "priority": 65,
            "source": "campaign_sense_intent",
            "matched_phrase": sense_result["matched_phrase"],
            "sense_margin": sense_result["margin"],
        }

    return {
        "intent": "unknown",
        "confidence": 0.0,
        "priority": 0,
        "source": "campaign_local_intent",
        "matched_phrase": "",
    }



def _is_binary_tag_only(sentence: str) -> bool:
    """True when a sentence carries nothing but a yes/no tag."""

    stripped = (
        str(sentence or "")
        .strip()
        .strip("?？।!.,;: ")
        .strip()
        .lower()
    )
    if not stripped:
        return False
    return stripped in {tag.strip().lower() for tag in _BINARY_TAGS}


def stage_question_reask(text: str) -> str:
    """The stage's question sentence alone, for re-asks after side turns.

    Replaying the full stage script after every hello/side question made the
    bot re-introduce itself many times in one call. The question sentence is
    what the caller actually needs again; intro sentences are only spoken the
    first time the stage is delivered.
    """

    raw = str(text or "").strip()
    if not raw:
        return raw
    parts = re.split(r"(?<=[?？।!.])\s+", raw)
    questions = [p.strip() for p in parts if p.strip().endswith(("?", "？"))]
    if not questions:
        return raw
    # "...समाधान से संतुष्ट हैं? हाँ या नहीं?" is one question plus its
    # yes/no tag, not two questions. Taking only the last sentence made the
    # bot say a bare "हाँ या नहीं?" after every side answer -- the client MD
    # heard three of them on the 2026-09-04 call and could not tell what was
    # being asked. A trailing tag keeps the question it belongs to.
    if _is_binary_tag_only(questions[-1]):
        if len(questions) >= 2:
            return f"{questions[-2]} {questions[-1]}".strip()
        return raw
    return questions[-1]


_EXPLICIT_WRONG_PERSON_RE = re.compile(
    r"(?:गलत|ग़लत|रॉन्ग|रोंग|wrong)\s*(?:नंबर|नम्बर|number|आदमी|व्यक्ति)"
    r"|(?:वो|वह|ये|यह|उनका|वे)\s+(?:नहीं|नही)\s+(?:हैं|है|हूँ|हूं|रहते|रहती|रहता)"
    r"|(?:नहीं|नही)\s+(?:हैं|है)\s+(?:यहाँ|यहां|घर)"
    r"|(?:ऐसा|इस नाम का|इस नाम के)\s+कोई\s+(?:नहीं|नही)"
    r"|(?:कोई|कोइ)\s+\S+\s+(?:नहीं|नही)\s+(?:रहता|रहती|रहते|है|हैं)"
    r"|(?:^|\s)(?:मैं|मै|हम)\s.{0,24}?(?:^|\s)(?:नहीं|नही)\s+(?:हूँ|हूं|हैं|बोल)"
    r"|(?:बाहर|खेत|काम पे|काम पर|दुकान)\s+(?:गए|गया|गयी|गई|हैं)"
    r"|(?:उनकी|उनका|इनकी|इनका)\s+(?:पत्नी|बेटा|बेटी|भाई|बहन|पति|माँ|मां|पिता)"
    r"|(?:हस्बैंड|हसबैंड|हज़बैंड|हजबैंड|husband|पति|वाइफ|wife|पत्नी)\s+(?:बोल|speaking|bol)"
    r"|(?:not|isn't|is not)\s+(?:here|him|her|me)"
    r"|(?:मेरा|हमारा)\s+(?:नाम)\s+\S+\s+(?:नहीं|नही)",
    re.IGNORECASE,
)


def explicit_wrong_person(text: str) -> bool:
    """The caller said in words that the named person is not on the line.

    2026-10-16, 17:04 batch: 17 calls ended as wrong_person at the greeting
    and in 11 the caller then said हाँ/हेलो into the goodbye. The triggers
    were "कोई बात नहीं" (no problem), "मुजरा ना" (an STT garble) and a
    sentence to someone in the room. None of those name the person or the
    number; a negative that does is the only one worth hanging up on.
    """

    return bool(_EXPLICIT_WRONG_PERSON_RE.search(clean_text(text)))


def stage_resume_prompt(
    stage_def: Dict[str, Any],
    language: str,
    variables: Dict[str, Any],
    fallback_language: str = "en-IN",
) -> str:
    """Localized short prompt after an FAQ/side answer, with safe fallbacks."""

    requested = normalize_dialogue_language(language)
    fallback = normalize_dialogue_language(fallback_language)
    by_language = stage_def.get("short_resume_prompt_by_language") or {}
    short = ""
    if isinstance(by_language, dict):
        localized_short = (
            by_language.get(requested)
            or by_language.get(fallback)
            or by_language.get("en-IN")
            or ""
        )
        short = str(localized_short).strip()
    if not short:
        short = str(stage_def.get("short_resume_prompt") or "").strip()
    if not short and isinstance(by_language, dict):
        short = str(next(iter(by_language.values()), "")).strip()
    if short:
        return safe_format(short, variables).strip()
    full = safe_format(
        localized_stage_text(
            stage_def,
            language,
            fallback_language=fallback_language,
        ),
        variables,
    )
    return stage_question_reask(full).strip()


def compose_reply_with_prompt(
    answer: str,
    resume_prompt: str,
) -> Tuple[str, List[str]]:
    """
    Join an answer with the pending stage prompt, keeping the parts.

    The concatenation is not a cacheable unit: pre-recorded audio is stored per
    answer and per stage prompt, so the audio layer needs the individual parts
    to serve a static reply from cache instead of re-synthesising it.
    """

    spoken = str(answer or "").strip()
    resume = str(resume_prompt or "").strip()

    if resume and _should_append_pending_prompt(spoken, resume):
        joined = (spoken + " " + resume).strip()
        return joined, [part for part in (spoken, resume) if part]

    return spoken, [spoken] if spoken else []


def _normalize_choice_phrases(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, dict):
        return _as_string_list(
            value.get("phrases")
            or value.get("keywords")
            or value.get("examples")
            or value.get("labels")
        )
    return []


_QUESTION_WORDS = {
    "what", "how", "when", "which", "who", "why", "where",
    "kya", "kaise", "kab", "kaun", "kitna", "kitni", "kyun", "kyu",
    "क्या", "कैसे", "कब", "कौन", "कितना", "कितनी", "क्यों", "कहाँ",
}

# A stage choice is a reply to the stage question, so the matched phrase must
# be nearly the whole utterance. Anything longer is a sentence that merely
# contains the word, e.g. "क्या कवर नहीं होता?" is a question, not a refusal.
_STAGE_CHOICE_SINGLE_WORD_MAX_TOKENS = 3
_STAGE_CHOICE_EXTRA_TOKENS = 3

# A yes/no match this short carries no meaning of its own beyond its
# polarity, so an opposing word anywhere else in the reply contradicts it.
_POLARITY_VETO_MAX_PHRASE_TOKENS = 2


def is_question_utterance(text: str) -> bool:
    return bool(_QUESTION_WORDS & set(clean_text(text).split()))


_AFFIRM_LEAD_TOKENS = {
    "yes", "yeah", "yep", "sure", "ok", "okay", "correct", "right",
    "haan", "han", "ha", "haa", "hanji", "haanji", "ji",
    "हाँ", "हां", "जी", "यस", "येस",
    # STT writes the commonest polite yes as ONE Devanagari token about as
    # often as two. The Latin joined forms were already here; the
    # Devanagari ones were not, so "हांजी" at a yes/no question paid a
    # ~1.2s model hop while "hanji" resolved locally in 10ms (probed
    # 2026-09-12 while reviewing Lalit's calls).
    "हांजी", "हाँजी", "जीहां", "जीहाँ",
}

# A reply that opens with a clear affirmation and is not a question is an affirm
# even when it carries a few trailing words ("yes I would like to", "yes
# speaking, I'm Lavanya"). The budget keeps genuine questions and objections
# ("yes but what is covered?") on the grounded LLM path.
#
# Six tokens was an English budget. Hindi says the same thing in more words:
# "हाँ जी, मैं ही बोल रहा हूँ" is the ordinary polite answer to "am I speaking
# with X?" and runs to seven, so it missed by one and fell through to the LLM.
# On the PM-KISAN UAT batch 28 of 42 calls never got past the greeting stage.
# The budget is now generous enough for natural Hindi, and the polarity veto
# below carries the weight the short budget used to.
# Rollback: set VOXA_AFFIRM_LEAD_MATCH=false to require whole-reply affirms only.
_AFFIRM_LEAD_MAX_TOKENS = int(
    os.getenv("VOXA_AFFIRM_LEAD_MAX_TOKENS", "10")
)

# A longer budget only stays safe if a reply that opens with "yes" and then
# turns around is still refused. "हाँ लेकिन मुझे नहीं चाहिए" opens exactly like
# an acceptance and means the opposite; the question veto alone would not catch
# it because it asks nothing.
_NEGATION_TOKENS = {
    "no", "not", "dont", "don't", "never",
    "nahi", "nahin", "nai", "mat", "na",
    # The single "न" carries "neither…nor" ("न अच्छा न बुरा") and belongs
    # here just as its romanization "na" already does. Its absence let the
    # samanya bucket's phrase "माहौल औसत है न अच्छा न" donate "अच्छा" as
    # a distinctive keyword: on LOCAL-fc17882f1ade (2026-09-19) "रक्षा का
    # व्यवस्था अच्छा है" -- law and order is GOOD -- was recorded as
    # law_and_order_perception=samanya on that stolen word.
    "नहीं", "नही", "ना", "न", "मत", "नाहीं",
}

# Asking what happens next is consent, not an objection. "haan, bataiye kya
# karna hai" opens with yes and asks the bot to carry on, but it carries the
# question word "kya", so the plain question veto below used to reject it and
# drop the caller onto the yes/no/callback menu. A contrastive reply ("yes but
# what is covered?") is a real question and still belongs on the LLM path.
_PROCEED_CUES = {
    "bataiye", "bataye", "bataiyay", "batao", "bataao", "bata",
    "boliye", "boliyay", "bolo", "batana",
    "continue", "proceed", "ahead", "aage", "age",
    "बताइए", "बताईए", "बताइये", "बताओ", "बोलिए", "बोलिये", "बोलो", "आगे",
}
_CONTRAST_MARKERS = {
    "but", "however", "although", "though",
    "lekin", "magar", "bt",
    "लेकिन", "मगर", "बट",
}


def _is_proceed_request(tokens: List[str]) -> bool:
    token_set = set(tokens)
    if _CONTRAST_MARKERS & token_set:
        return False
    return bool(_PROCEED_CUES & token_set)


# Emphatic agreement that carries no other meaning, so it can sit inside the
# opening run below. Kept to words that only ever agree: "ठीक" is excluded
# because "ठीक था" is a real answer to "was the process easy or difficult?".
_AGREEMENT_PARTICLES = {
    "बिल्कुल", "बिलकुल", "जरूर", "ज़रूर", "श्योर",
    "bilkul", "bilqul", "zaroor", "zarur", "jarur",
    "absolutely", "definitely", "exactly", "certainly",
}

# Agreement words that agree to nothing on their own. "जी" is the Hindi polite
# particle and precedes anything at all, including bad news ("जी रमेश तो बाहर
# गए हुए हैं"), so an opening run made only of these is politeness rather than
# an answer. Every other token in _AFFIRM_LEAD_TOKENS says yes outright.
_WEAK_AGREEMENT_TOKENS = {"जी", "ji", "जीजी"}

# What the rest of a जी-opened reply must contain before the जी counts as a
# yes. The insight above ("जी precedes anything at all") only guarded replies
# longer than the token budget; under it, "जी" plus ANY tail passed. On
# LOCAL-5b9feb0dbbc5 (2026-09-19) streaming STT heard nothing and the batch
# net transcribed the noisy opening as "जी, मार्च का जो है। आपका" -- garbage
# with a polite particle in front -- and the greeting recorded the caller as
# identity-confirmed. A जी-opened reply of three or more tokens now needs one
# of: a real yes anywhere ("जी हां..."), an emphatic ("जी बिल्कुल"), a
# proceed cue ("जी बताइए"), an okay ("जी ठीक है"), or a self-identification
# ("जी मैं ही बोल रहा हूं"). Two-token forms ("जी सर", "जी जी") are left
# alone: they are complete polite yeses, not a particle plus a tail.
_WEAK_LEAD_CORROBORATION = (
    (_AFFIRM_LEAD_TOKENS - _WEAK_AGREEMENT_TOKENS)
    | _AGREEMENT_PARTICLES
    | _PROCEED_CUES
    | {
        "ठीक", "theek", "thik",
        # Self-identification: the ordinary reply to "am I speaking with X?"
        "मैं", "main", "बोल", "bol", "बोलता", "बोलती", "speaking",
        "हूं", "हूँ", "hun", "hoon", "खुद", "khud", "myself",
    }
)


def _opens_with_pure_agreement(
    text: str,
    lead_tokens: Set[str],
    extra_tokens: Set[str] = frozenset(),
) -> bool:
    """Whether the reply opens with agreement and then elaborates.

    A token budget on the whole reply cannot express what it is trying to
    express, and it has now been wrong twice in the same way. At six tokens
    the ordinary Hindi answer to "am I speaking with X?" -- "हाँ जी, मैं ही
    बोल रहा हूँ" -- missed by one, and 28 of 42 PM-KISAN calls never got past
    the greeting. Raised to ten, the equally ordinary "जी हां, मैं ही बोल रहा
    हूं, बताइए क्या बात है" misses by one and does the same: the load run on
    2026-09-09 put it at the greeting of five campaigns and the call spent
    four model round trips and five re-asks there before closing with nothing
    recorded. Raising the number a third time would only move the cliff,
    because how long a caller's sentence runs is not evidence about whether
    it agreed.

    Where the agreement sits is evidence. People say yes and then elaborate:
    "हां जी" and then who they are, or what they want to know. So a reply
    that opens with a run of pure agreement and keeps going is an agreement
    that elaborates, at any length.

    Counted as a run from the first word rather than found anywhere, and the
    run has to contain a word that actually says yes: a lone "जी" is
    politeness, and "जी रमेश तो बाहर गए हुए हैं" opens with it while meaning
    the person is not available. "हां, ऐसा ही चल रहा है यहां पर कई महीनों
    से" needs no second agreement word, because the first one is not
    ambiguous.

    Replies at or under the budget are untouched, so nothing that resolves
    today stops resolving.

    The whole-reply vetoes (negation, contrast, an unrescued question) still
    apply either way, and they are what carries the safety here: "जी हां, यह
    गलत नंबर है, मैं रमेश नहीं हूं" opens with two agreement words and is
    still refused, on the नहीं.
    """

    tokens = clean_text(text).split()
    vocabulary = set(lead_tokens) | set(extra_tokens)
    run = []
    for token in tokens:
        if token not in vocabulary:
            break
        run.append(token)
    if not run:
        return False
    # A reply that is *only* agreement has nothing to elaborate on, and the
    # budget already accepts it.
    if len(run) >= len(tokens):
        return False
    return any(token not in _WEAK_AGREEMENT_TOKENS for token in run)


def is_leading_affirmation(text: str) -> bool:
    if os.getenv("VOXA_AFFIRM_LEAD_MATCH", "true").strip().lower() != "true":
        return False
    tokens = clean_text(text).split()
    if not tokens:
        return False
    if tokens[0] not in _AFFIRM_LEAD_TOKENS:
        return False
    if (
        len(tokens) > _AFFIRM_LEAD_MAX_TOKENS
        and not _opens_with_pure_agreement(
            text, _AFFIRM_LEAD_TOKENS, _AGREEMENT_PARTICLES
        )
    ):
        return False
    if is_question_utterance(text) and not _is_proceed_request(tokens):
        return False

    # Only the opening token is known to be an affirmation. Anything after it
    # that reverses or qualifies the reply belongs to the LLM, which can read
    # the whole sentence, rather than to a menu that would hear only the "yes".
    rest = set(tokens[1:])
    if _NEGATION_TOKENS & rest:
        return False
    if _CONTRAST_MARKERS & rest and not _is_proceed_request(tokens):
        return False

    # A polite "जी" only carries a tail that corroborates it (see
    # _WEAK_LEAD_CORROBORATION). "जी" plus unrelated words is politeness in
    # front of something else -- or, on a noisy line, in front of garbage.
    if weak_ji_uncorroborated(tokens):
        return False

    return True


def weak_ji_uncorroborated(tokens: List[str]) -> bool:
    """A जी-opened reply whose tail never actually agrees to anything.

    Shared by is_leading_affirmation and the semantic veto below: the local
    grammar's verdict on a जी-opened reply encodes measured false positives
    ("जी रमेश तो बाहर गए हुए हैं"), so the model may not overrule it either.
    """

    return bool(
        tokens
        and tokens[0] in _WEAK_AGREEMENT_TOKENS
        and len(tokens) >= 3
        and not (_WEAK_LEAD_CORROBORATION & set(tokens[1:]))
    )


def is_bare_weak_agreement(text: str) -> bool:
    """A reply made ONLY of polite particles ("जी", "जी जी"), no real yes.

    Distinct from is_leading_affirmation: "जी" opens an affirmation but does
    not, by itself, commit to a SUBSTANTIVE menu option. To a genuine yes/no
    consent ("can we talk for two minutes?") a bare "जी" is a yes; to "have
    you decided whom to vote for?" it is an acknowledgement, and recording
    the yes-flavored option haan_tay_hai from it fabricates a decision the
    caller never stated (Lalit, LOCAL-ae66930ce7d6, 2026-09-19).
    """

    tokens = clean_text(text).split()
    return bool(tokens) and all(
        token in _WEAK_AGREEMENT_TOKENS for token in tokens
    )


_GO_ON_VERBS = frozenset({
    "बोलिए", "बोलिये", "बोलो", "बोलें", "बताइए", "बताइये", "बताओ", "बताएं",
    "बताएँ", "कहिए", "कहिये", "कहो", "पूछिए", "पूछिये", "पूछो", "पूछें",
    "सुनाओ", "सुनाइए", "सुनाइये",
    "boliye", "bolo", "bataiye", "batao", "puchiye", "pucho", "sunao",
})
_GO_ON_FILLER = frozenset({
    "हां", "हाँ", "हा", "जी", "हांजी", "हाँजी", "आप", "अब", "तो", "अच्छा",
    "ठीक", "है", "haan", "han", "ji", "aap", "ok", "okay", "yes",
    # The softening tag and the attention-getter: "अरे, बोलो ना".
    "ना", "na", "अरे", "arre", "are",
})


def is_go_on_request(text: str) -> bool:
    """"हां जी हां जी, आप बोलिए" -- an invitation to continue, not an answer.

    It opens with हां, so a menu whose yes-flavored option is "हाँ तय कर
    लिया है" took it as that option: on the 2026-10-09 batch the caller
    said it over the voting question and was recorded as already decided.
    """

    tokens = clean_text(text).split()
    return bool(_GO_ON_VERBS & set(tokens)) and all(
        token in _GO_ON_VERBS or token in _GO_ON_FILLER for token in tokens
    )


def offered_choice(
    stage_def: Dict[str, Any], bot_text: str,
) -> Optional[Dict[str, Any]]:
    """The one option a "माफ़ कीजिए, बिल्कुल असंतुष्ट?" check offered back.

    A yes to it is that option. LOCAL-86b113e38830 (2026-10-10) said "जी"
    to exactly that line, had the whole question read out again, and her
    answer was never stored.
    """

    text = str(bot_text or "").strip()
    if not text.endswith("?"):
        return None
    tail = re.split(r"[,।:]", text)[-1].strip(" ?")
    tokens = clean_text(tail).split()
    if not tokens or len(tokens) > 4 or {"या", "or", "ya"} & set(tokens):
        return None
    return detect_stage_choice(stage_def, tail)


_YES_NO_CHOICES = {"affirm", "negate", "callback"}
_BACKCHANNEL_TOKENS = {"हम्म", "हम", "हूं", "हूँ", "हुं", "hmm", "hm", "mm"}


def is_plain_yes(text: str) -> bool:
    """A real yes ("हां", "बोलिए", "हां, हो रही है") -- not a backchannel.

    Said over the bot, "हम्म" or a lone "जी" only acknowledges that someone
    is talking, so neither counts.
    """

    tokens = clean_text(text).split()
    return (
        bool(tokens)
        and detect_common_intent(text).get("intent") == "affirm"
        and not is_bare_weak_agreement(text)
        and not set(tokens) <= _BACKCHANNEL_TOKENS
    )


# The mirror of _AFFIRM_LEAD_TOKENS. "no" and "nahi" are already in
# _NEGATION_TOKENS, but that set is only ever read as a veto, so a refusal that
# carried trailing words had no matcher at all: "nahi hua tha" is the ordinary
# answer to "did you receive a grievance number?" and scored unknown, exactly
# as "han hua tha" did on the affirm side (Lavanya, 2026-09-07). "mat" is
# excluded because it negates an imperative ("mat bhejo" -- don't send), which
# is an instruction rather than a no.
_NEGATE_LEAD_TOKENS = {
    token for token in _NEGATION_TOKENS if token not in {"mat", "मत"}
} | {"nope", "nah"}


def is_leading_negation(text: str) -> bool:
    """A reply that opens with a refusal and never turns back around.

    Deliberately symmetric with is_leading_affirmation, including the
    question and contrast vetoes: "no, but what does it cover?" is a
    question the model should read whole, and "nahi, haan mila tha" reverses
    itself, so neither is a clean no.
    """

    if os.getenv("VOXA_AFFIRM_LEAD_MATCH", "true").strip().lower() != "true":
        return False
    tokens = clean_text(text).split()
    # "जी नहीं" is the ordinary polite Hindi no, and the politeness particle
    # is not the answer -- the नहीं after it is. On LOCAL-32a8e828456b
    # (2026-09-09) the caller's "जी नहीं!" at consent scored unknown, which
    # made it "noise" at a binary stage, so the refusal was discarded and
    # the survey pitch played on. The affirm side already reads जी this way;
    # skipping the same particles here restores the symmetry.
    while tokens and tokens[0] in _WEAK_AGREEMENT_TOKENS:
        tokens = tokens[1:]
    if not tokens:
        return False
    if tokens[0] not in _NEGATE_LEAD_TOKENS:
        return False
    # Symmetric with the affirm side: "नहीं जी, हमें कुछ नहीं मिला अभी तक
    # इसीलिए तो परेशान हैं" is a refusal that elaborates.
    if (
        len(tokens) > _AFFIRM_LEAD_MAX_TOKENS
        and not _opens_with_pure_agreement(
            text, _NEGATE_LEAD_TOKENS, _WEAK_AGREEMENT_TOKENS
        )
    ):
        return False
    # No proceed-cue exemption here: "carry on" after a refusal does not make
    # the refusal cleaner, and a refusal that asks something is a question.
    if is_question_utterance(text):
        return False

    rest = set(tokens[1:])
    if _AFFIRM_LEAD_TOKENS & rest:
        return False
    if _CONTRAST_MARKERS & rest:
        return False

    return True


def _stage_phrase_match(utterance: str, phrase: str) -> bool:
    """Match a stage choice only when the phrase carries the whole reply."""

    value = clean_text(utterance)
    candidate = clean_text(phrase)

    if not value or not candidate:
        return False

    if value == candidate:
        return True

    if is_question_utterance(value) and not is_question_utterance(candidate):
        return False

    tokens = value.split()
    phrase_tokens = candidate.split()

    if len(phrase_tokens) == 1:
        return (
            phrase_tokens[0] in tokens
            and len(tokens) <= _STAGE_CHOICE_SINGLE_WORD_MAX_TOKENS
        )

    return (
        candidate in value
        and len(tokens) - len(phrase_tokens) <= _STAGE_CHOICE_EXTRA_TOKENS
    )


# English questions often carry no wh-word: "Should I go there?" opens with
# an auxiliary instead. Used by the relaxed stage-choice match only, where a
# missed question would store the option it mentions as the caller's answer.
_AUX_QUESTION_LEADS = {
    "should", "shall", "can", "could", "would", "will",
    "do", "does", "did", "is", "are", "am", "was", "were",
    "have", "has", "had",
}


# "I don't know" carries a negation token and refuses nothing. Storing it as
# a "no" would be a wrong answer rather than a missing one, which is the one
# failure mode the client cannot detect in their results.
_UNKNOWING_CUES = {
    "pata", "pta", "maloom", "malum", "yaad", "yad", "idea",
    "पता", "मालूम", "याद",
}


def binary_polarity(text: str) -> str:
    """Read yes/no from anywhere in a short reply to a yes/no question.

    is_leading_affirmation and is_leading_negation only fire when the
    polarity is the opening token, so a negation carried mid-sentence went
    to the model: "अभी तक नहीं मिला है" ("haven't received it yet") is the
    natural answer to "did you receive a grievance number?" and scored
    unknown, so the model answered it, said out loud that it had recorded
    the answer, and then re-asked the same question
    (LOCAL-24bb505cd2a0, 2026-09-07).

    Deliberately restricted to binary stages by the caller: a fixed yes/no
    answer space is what makes a bare polarity token safe to read. Returns
    "" for anything mixed, questioning, unknowing or too long to be a plain
    answer, all of which stay on the model path.
    """

    tokens = clean_text(text).split()
    if not tokens or len(tokens) > _RELAXED_MATCH_MAX_TOKENS:
        return ""
    if is_question_utterance(text):
        return ""

    token_set = set(tokens)
    if _UNKNOWING_CUES & token_set:
        return ""
    if _CONTRAST_MARKERS & token_set:
        return ""

    affirm = bool(_AFFIRM_LEAD_TOKENS & token_set)
    negate = bool(_NEGATION_TOKENS & token_set)
    if affirm == negate:
        # Neither polarity, or both ("nahi, haan mila tha"): not a plain
        # yes/no either way.
        return ""
    return "affirm" if affirm else "negate"


def is_dont_know(text: str) -> bool:
    """Whether a reply declines to know rather than answering.

    "मुझे याद नहीं" is not a no and not an option on a three-way menu, so it
    scores unknown and the stage asks again -- correctly, the first time: on
    2026-09-08 a caller answered "shayad hua tha, yaad nahin", was asked
    again, and gave a clean yes. What has no ending is the caller who does
    not know either time; PM-KISAN's channel menu offers portal, seva kendra
    and district officer with no bucket for not remembering.
    """

    if is_question_utterance(text):
        return False

    # A caller who says WHY they do not know runs past the token cap, and the
    # cap alone used to decide this. The client's UP survey, 2026-09-08,
    # LOCAL-9b0c573c17e8: at 'stage_past_vote' ("which party did you vote for
    # last time?") the caller said "याद नहीं मुझे", then "मैं पहली बार वोट दे
    # रहा हूं, मुझे याद नहीं है", then "फर्स्ट टाइम वोटर हूं मैं". Only the
    # first was read as not-knowing -- the second carries the same "याद नहीं"
    # but is eleven tokens, one over the cap -- so the not-known counter never
    # reached two, the stage never advanced, and the same question was put
    # five times, each turn costing a ~1.3s round trip to the model.
    #
    # The signal is the cue sitting directly on the negation ("याद नहीं",
    # "पता नहीं"), which is a fixed collocation and does not become less
    # certain because the sentence around it is longer. So the collocation is
    # matched as a phrase at any length, while the looser cue-plus-negation
    # -anywhere test keeps its cap: that one needs brevity to be safe, since
    # the two halves may be unrelated in a long sentence.
    if any(has_phrase(text, phrase) for phrase in _DONT_KNOW_PHRASES):
        return True

    tokens = clean_text(text).split()
    if not tokens or len(tokens) > _RELAXED_MATCH_MAX_TOKENS:
        return False
    token_set = set(tokens)
    if not (_UNKNOWING_CUES & token_set):
        return False
    return bool(_NEGATION_TOKENS & token_set)


# Cue directly on the negation. Kept to fixed collocations that mean only
# this, so they are safe to match inside a longer sentence.
_DONT_KNOW_PHRASES = (
    "याद नहीं",
    "याद नही",
    "पता नहीं",
    "पता नही",
    "मालूम नहीं",
    "मालूम नही",
    "yaad nahi",
    "yaad nahin",
    "yad nahi",
    "pata nahi",
    "pata nahin",
    "maloom nahi",
    "malum nahi",
    "dont know",
    "don't know",
    "do not know",
    "dont remember",
    "don't remember",
    "do not remember",
    "no idea",
)


_DONT_KNOW_BUCKET_MARKERS = (
    "dont know", "do not know", "not known", "dont remember",
    "not remember", "unsure", "no answer", "not applicable",
    "unknown", "not filed", "never filed", "na",
)


def dont_know_bucket_name(stage_def: Dict[str, Any]) -> Optional[str]:
    """The stage's own not-known option, if it has one.

    Only a choice can be returned, not a route: the caller's answer has to be
    stored in a bucket, and a bare route name is somewhere to go rather than
    something to record.

    Matched on whole words: "na" as a bare substring would claim that
    "channel" or "renewal" is a not-known bucket.
    """

    for name in (stage_def.get("choices") or {}):
        padded = " " + re.sub(r"[^a-z]+", " ", str(name).lower()).strip() + " "
        if any(f" {marker} " in padded for marker in
               _DONT_KNOW_BUCKET_MARKERS):
            return str(name)
    return None


def stage_has_dont_know_bucket(stage_def: Dict[str, Any]) -> bool:
    """Whether the campaign gave this question its own not-known option.

    A route counts here even though dont_know_bucket_name ignores it: this
    answers "does the caller have a way out of this question", and a route
    is one, while that answers "where do I record the answer".
    """

    if dont_know_bucket_name(stage_def):
        return True
    for name in (stage_def.get("routes") or {}):
        padded = " " + re.sub(r"[^a-z]+", " ", str(name).lower()).strip() + " "
        if any(f" {marker} " in padded for marker in
               _DONT_KNOW_BUCKET_MARKERS):
            return True
    return False


def is_not_applicable(text: str) -> bool:
    """Whether the reply says the question's premise does not hold.

    Not the same as is_dont_know, and the difference decides what happens
    next. Not knowing is a failure to recall, so asking once more can work,
    and it did on 2026-09-08 when a caller answered "shayad hua tha, yaad
    nahin" and then gave a clean yes. This is a fact about the caller: a
    first-time voter has no last vote to report, and no number of re-asks
    will produce one.

    The client's UP survey, LOCAL-9b0c573c17e8: at 'stage_past_vote' the
    caller said "फर्स्ट टाइम वोटर हूं मैं" and the question was put five
    times, because the stage's buckets are the parties plus not-remembering
    and none of them means "I have never voted". Each turn cost a ~1.3s round
    trip to the model, which recited the survey's purpose and re-appended the
    same question.

    Recorded as its own value rather than folded into not-known: never having
    voted is a segment the client wants to see, and "declined to remember" is
    a different finding.
    """

    if is_question_utterance(text):
        return False
    # Hindi asks with क्या, which the check above knows. English can ask with
    # nothing but an auxiliary and the intonation -- "is this the first
    # time?" carries no question word at all -- so a leading auxiliary or a
    # surviving question mark vetoes too. Asking whether the premise applies
    # is not the same as saying it does not.
    if "?" in str(text or ""):
        return False
    tokens = clean_text(text).split()
    if tokens and tokens[0] in _AUX_QUESTION_LEADS:
        return False
    return any(
        has_phrase(text, phrase) for phrase in _NOT_APPLICABLE_PHRASES
    )


# Kept to phrases that state first-time or never-done status outright. Single
# words are deliberately absent: a bare "never" is the natural no to "did you
# receive an SMS?", and binary_polarity must keep that one.
_NOT_APPLICABLE_PHRASES = (
    "पहली बार", "पहली दफा", "फर्स्ट टाइम", "नया वोटर", "नई वोटर",
    # STT drops the unstressed opening word: the live call transcribed
    # "फर्स्ट टाइम वोटर हूं मैं" as "टाइम वोटर हूं मैं".
    "टाइम वोटर",
    "कभी नहीं", "कभी नही", "कभी वोट नहीं", "कभी शिकायत नहीं",
    "कनेक्शन नहीं", "कनेक्शन नही",
    "pehli baar", "pehli bar", "pahli baar", "pehli dafa",
    "first time", "first-time", "naya voter", "new voter",
    "kabhi nahi", "kabhi nahin", "kabhi vote nahi",
    "never voted", "never filed", "never registered", "never applied",
    "no connection", "connection nahi",
    "does not apply", "doesnt apply", "not applicable",
)


def is_all_well(text: str) -> bool:
    """Whether the reply says there is nothing to complain about.

    The menu-question sibling of is_not_applicable. On LOCAL-895ebc5d37d4
    (2026-09-09) "what is the biggest electoral issue: A, B, C or D?" was
    answered "बढ़िया चल रही।" -- things are running fine -- and then, after
    the same menu was read again, "व्यवस्थाएं अच्छी चल रही". No bucket can
    match that, so each turn went to the model, which acknowledged and
    re-asked. Three readings of the same menu later the caller was still
    being asked to pick a problem she had just said she does not have.

    Menu stages only. On a binary question "सब ठीक है" is a plain yes and
    binary_polarity must keep it; the caller of this helper enforces that.
    """

    if is_question_utterance(text):
        return False
    if "?" in str(text or ""):
        return False
    tokens = clean_text(text).split()
    if tokens and tokens[0] in _AUX_QUESTION_LEADS:
        return False
    # "पहले सब ठीक था, अब..." praises the past to set up a complaint, and
    # "बाकी सब ठीक लेकिन सड़क खराब" carries its complaint after the praise.
    # Past tense, contrast markers and open complaints all veto.
    if any(token in _ALL_WELL_VETO_TOKENS for token in tokens):
        return False
    return any(has_phrase(text, phrase) for phrase in _ALL_WELL_PHRASES)


_PROBLEM_QUESTION_MARKERS = (
    "मुद्दा", "मुद्दे", "समस्या", "दिक्कत", "परेशानी", "शिकायत",
    "issue", "problem", "complaint",
)


def stage_asks_about_problems(stage_def: Dict[str, Any]) -> bool:
    """Whether the question asks the caller to name a problem.

    is_all_well's "no problem" answers that question and no other. At "how
    has development been: better, same as before, or worse?" the caller's
    "कोई दिक्कत नहीं है" was stored as no_issue, a value outside the
    question's own options (LOCAL-4acc09427860, 2026-10-09).
    """

    texts = [str(stage_def.get("bot") or "")]
    texts.extend(str(t) for t in (stage_def.get("bot_by_language") or {}).values())
    lowered = " ".join(texts).lower()
    return any(marker in lowered for marker in _PROBLEM_QUESTION_MARKERS)


_ALL_WELL_PHRASES = (
    "कोई समस्या नहीं", "कोई समस्या नही", "कोई दिक्कत नहीं", "कोई दिक्कत नही",
    "कोई परेशानी नहीं", "कोई परेशानी नही", "कोई मुद्दा नहीं",
    "कोई शिकायत नहीं", "कोई प्रॉब्लम नहीं",
    "सब ठीक", "सब कुछ ठीक", "सब बढ़िया", "सब अच्छा", "सब सही",
    "बढ़िया चल रही", "बढ़िया चल रहा", "अच्छी चल रही", "अच्छा चल रहा",
    "अच्छे से चल रही", "अच्छे से चल रहा",
    "ठीक चल रही", "ठीक चल रहा", "सही चल रही", "सही चल रहा",
    "koi samasya nahi", "koi samasya nahin", "koi dikkat nahi",
    "koi dikkat nahin", "koi pareshani nahi", "koi problem nahi",
    "sab theek", "sab thik", "sab badhiya", "sab accha", "sab sahi",
    "badhiya chal rahi", "badhiya chal raha", "theek chal rahi",
    "thik chal rahi",
    "no problem", "no issue", "no issues", "no complaints",
    "everything is fine", "everything fine", "all good", "all fine",
    "nothing wrong",
)


# Transliterated "थे" would be "the", which is too common an English word
# to veto on, so only the Devanagari form is listed.
_ALL_WELL_VETO_TOKENS = frozenset({
    "था", "थी", "थे", "tha", "thi",
    "लेकिन", "मगर", "किंतु", "परंतु", "lekin", "magar", "but",
    "पहले", "pehle", "pahle",
    "खराब", "kharab",
})


# A bucket the campaign wrote for exactly this. Preferred over the engine's
# own value when present, so the answer routes the way the campaign intended.
_NOT_APPLICABLE_BUCKET_MARKERS = (
    "not applicable", "does not apply", "doesnt apply", "not apply",
    "never voted", "never filed", "never", "not filed",
    "first time", "first time voter", "no connection", "none",
)


def not_applicable_bucket_name(stage_def: Dict[str, Any]) -> Optional[str]:
    """The stage's own does-not-apply option, if the campaign wrote one.

    Whole-word matched the way dont_know_bucket_name is, so a bucket merely
    containing the letters does not qualify.
    """

    for name in (stage_def.get("choices") or {}):
        padded = " " + re.sub(r"[^a-z]+", " ", str(name).lower()).strip() + " "
        if any(f" {marker} " in padded for marker in
               _NOT_APPLICABLE_BUCKET_MARKERS):
            return str(name)
    return None


def survey_advance_stage(stage_def: Dict[str, Any]) -> Optional[str]:
    """Where this question goes when it is answered normally.

    Used to carry a caller past a question they cannot answer. Callback,
    transfer and exit buckets are skipped: they are escapes from the survey,
    not the way through it.
    """

    explicit = str(stage_def.get("next") or "").strip()
    if explicit:
        return explicit

    routes = stage_def.get("routes") or {}
    counts: Dict[str, int] = {}
    for bucket, target in routes.items():
        name = str(bucket).lower()
        if any(
            skip in name
            for skip in ("callback", "transfer", "dnc", "not_interested",
                         "wrong", "close", "end")
        ):
            continue
        target_name = str(target or "").strip()
        if target_name:
            counts[target_name] = counts.get(target_name, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: item[1])[0]


# How many questions a caller may leave unanswered before the call closes
# anyway. Without a ceiling a caller who stops responding but stays connected
# would be read all nineteen questions in turn, at ~54s of idle waiting each.
# One: a caller who sat out a whole re-prompt ladder gets one more question;
# a second unanswered ladder is a line that has been put down. At three,
# LOCAL-8a8bb022a25a (2026-10-15) was read four questions over three minutes
# after the caller stopped answering.
NO_ANSWER_MAX_ADVANCES = int(
    os.getenv("VOXA_NO_ANSWER_MAX_ADVANCES", "1")
)


def advance_on_no_answer(
    session: Any,
    config: Dict[str, Any],
) -> Optional[Tuple[str, str]]:
    """The next question to put when this one was never answered.

    Returns (next_stage, spoken_text), or None when the call should close as
    it did before.

    A survey question the caller cannot or will not answer used to spend the
    whole re-prompt budget re-asking the same thing and then hang up, so one
    awkward question cost every answer after it. The client asked for the
    opposite -- "if caller not able to answer any question ... move to the
    next question" (2026-09-08) -- and recording it as unanswered and moving
    on is also what the data needs: a blank slot reads as "never asked".

    This mirrors the DONT_KNOW_ADVANCE path, which already does exactly this
    when the caller *says* they do not know; silence had no equivalent.

    Deliberately not applied when the caller has never spoken at all: that is
    a voicemail or a pocket answer, and reading it the remaining questions
    would burn the whole survey on nobody. main.py owns that check.
    """

    if str(config.get("campaign_type") or "").lower() not in {
        "survey",
        "grievance_feedback",
    }:
        return None

    stages = config.get("stages") or {}
    current = stages.get(getattr(session, "stage", "")) or {}
    if not isinstance(current, dict):
        return None

    next_stage = survey_advance_stage(current)
    if not next_stage or next_stage not in stages:
        return None

    capture_key = str(current.get("capture") or "").strip()
    if capture_key:
        # "no_answer" rather than blank, so the client can tell a question
        # that was asked and not answered from one never reached.
        session.answers[capture_key] = "no_answer"

    session.stage = next_stage
    text = localized_stage_text(
        stages[next_stage],
        getattr(session, "preferred_language", "") or "",
        fallback_language=str(config.get("default_language") or "en-IN"),
    )
    return next_stage, text


def _campaign_bucket_for_intent(
    stage_def: Dict[str, Any], intent: str
) -> Optional[str]:
    """The stage's own bucket name for a canonical yes/no intent, if any."""

    for bucket in (stage_def.get("choices") or {}):
        name = str(bucket)
        if name in {"affirm", "negate"}:
            continue
        if canonical_intent(name) == intent:
            return name
    return None


# Keyword matching applies only to short replies: past this length a
# sentence can mention an option without being an answer to it. The whole
# relaxed matcher stops at 10 tokens for the same reason, sized to the real
# answers it exists for ("Yeah, I have done with the district officer" is 8).
_KEYWORD_MATCH_MAX_TOKENS = 8
_RELAXED_MATCH_MAX_TOKENS = 10


# Grammar, not content: postpositions, auxiliaries, pronouns, conjunctions
# and fillers. A phrase bank cannot avoid them, and a bucket must never be
# chosen because the caller happened to use one. Both scripts, since the
# phrase banks are written in both.
_FUNCTION_WORD_TOKENS = frozenset({
    # Devanagari postpositions and case markers.
    "पर", "से", "को", "का", "की", "के", "में", "तक", "लिए", "साथ", "बाद",
    # Auxiliaries and copulas.
    "है", "हैं", "हूं", "हूँ", "हो", "था", "थी", "थे", "रहा", "रही", "रहे",
    "करना", "होना", "चाहिए", "गया", "गई",
    # Pronouns and determiners.
    "मैं", "मुझे", "हम", "हमें", "आप", "आपको", "यह", "वह", "ये", "वे",
    "कोई", "कुछ", "इस", "उस",
    # Conjunctions, particles, fillers.
    "और", "भी", "ही", "तो", "कि", "जो", "पर्", "अभी", "बहुत", "जी",
    # Romanized equivalents, which the ASCII length rule lets through at
    # three characters or more.
    "par", "se", "ko", "ka", "ki", "ke", "mein", "tak", "liye", "saath",
    "baad", "hai", "hain", "hoon", "hun", "tha", "thi", "the", "raha",
    "rahi", "rahe", "chahiye", "karna", "hona", "main", "mujhe", "hum",
    "aap", "yah", "vah", "koi", "kuch", "aur", "bhi", "hi", "to", "jo",
    "abhi", "bahut",
    # English grammar words long enough to clear the length rule.
    "the", "and", "for", "with", "that", "this", "was", "were", "our",
    "your", "very", "have", "has", "not", "should", "would", "there",
    "here", "some", "any", "are", "his", "her", "them", "they",
})


# The tone words the engine itself understands, used to keep a topic noun
# from answering a polarized question. Small on purpose: a word not listed
# here gives a tone of "" and vetoes nothing.
_POSITIVE_TONE_TOKENS = frozenset({
    "सही", "ठीक", "अच्छा", "अच्छी", "अच्छे", "बढ़िया", "बेहतर", "खुश",
    "संतुष्ट", "सुधार", "सुधरी", "बेहतरीन",
    "sahi", "theek", "thik", "accha", "achha", "acchi", "badhiya",
    "behtar", "khush", "santusht", "sudhaar", "sudhar",
    "good", "fine", "better", "improved", "satisfied", "happy", "great",
})
_NEGATIVE_TONE_TOKENS = frozenset({
    "खराब", "बुरा", "बुरी", "बदतर", "बेकार", "असंतुष्ट", "नाराज", "बिगड़",
    "बिगड़ी", "दुर्गति", "बर्बाद", "निकम्मी",
    "kharab", "bura", "buri", "badtar", "bekaar", "bekar", "asantusht",
    "naraz", "barbaad",
    "worse", "bad", "poor", "dissatisfied", "unhappy", "terrible",
})


def _tone_of(tokens: List[str]) -> str:
    """"pos", "neg", or "" when mixed or silent on tone."""

    has_pos = any(t in _POSITIVE_TONE_TOKENS for t in tokens)
    has_neg = any(t in _NEGATIVE_TONE_TOKENS for t in tokens)
    if has_pos and not has_neg:
        return "pos"
    if has_neg and not has_pos:
        return "neg"
    return ""


def _bucket_tone(raw_def: Any) -> str:
    """The prevailing tone of a bucket's own phrase bank."""

    pos = neg = 0
    for phrase in _normalize_choice_phrases(raw_def):
        for token in clean_text(phrase).split():
            if token in _POSITIVE_TONE_TOKENS:
                pos += 1
            elif token in _NEGATIVE_TONE_TOKENS:
                neg += 1
    if pos > neg:
        return "pos"
    if neg > pos:
        return "neg"
    return ""


# NOTE (2026-09-19): a gender-folding tier (अच्छा/अच्छी judged on a shared
# stem) was tried here for LOCAL-fc17882f1ade and reverted the same day: it
# made the lone discourse "अच्छा" ("okay...") an answer and turned generic
# verb inflections ("करना"/"करनी") into distinctive keywords. The incident's
# actual damage -- "अच्छा" being captured as samanya -- is prevented by "न"
# in _NEGATION_TOKENS instead; an off-gender reply now finds no local owner
# and flows to the semantic path, which can weigh the whole sentence.
def _distinctive_keyword_hits(
    choices: Dict[str, Any], tokens: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Buckets identified by a keyword no other bucket uses.

    Callers wrap the option word in qualifiers the phrase bank cannot
    enumerate: "Yeah, it was quite easy" broke the contiguous match on
    "it was easy" over the single inserted "quite" (live call,
    2026-09-04 18:56), and "yeah it is easy" swaps a copula. The word
    "easy" appears in exactly one bucket of the stage, so a short,
    non-negated, non-question reply containing it can only mean that
    bucket. Tokens shared between buckets ("it", "was", "process")
    identify nothing and are ignored; universal-style buckets are
    excluded because their vocabulary ("call", "later") appears in
    ordinary sentences.
    """

    if len(tokens) > _KEYWORD_MATCH_MAX_TOKENS:
        return {}

    excluded = {"callback", "transfer_request", "affirm", "negate"}
    token_owners: Dict[str, set] = {}
    # Tokens of an option's short name (<= 2 words). A word of the stage's
    # own question may only act as a keyword when it is also the option's
    # name: menu prompts enumerate their options ("...बेहतर, पहले जैसा, या
    # खराब?"), so "बेहतर" stays a keyword, while "मुख्यमंत्री" -- a topic
    # word living in one bucket's example sentence -- may not. On
    # LOCAL-882da99f79d6 (2026-09-09) "अगला मुख्यमंत्री तो शायद!" (maybe!)
    # was recorded as योगी आदित्यनाथ on that word alone. Uniqueness is
    # still judged over the full bank, or banning a common word from long
    # phrases would hand its short-phrase bucket a monopoly it never had
    # ("पहले" is in all three buckets' sentences and answers nothing).
    name_tokens: Dict[str, set] = {}
    for raw_choice, raw_def in choices.items():
        if str(raw_choice) in excluded:
            continue
        for phrase in [str(raw_choice)] + list(
            _normalize_choice_phrases(raw_def)
        ):
            phrase_tokens = clean_text(
                normalize_short_confirmation(phrase)
            ).split()
            # A negated phrase ("बिल्कुल भी आसान नहीं था" under the
            # DIFFICULT bucket) must not donate its positive words: it
            # made "आसान" ambiguous between easy and difficult, so the
            # plain "यह आसान था" matched nothing.
            if _NEGATION_TOKENS & set(phrase_tokens):
                continue
            for token in phrase_tokens:
                # Short latin tokens ("it", "he") are too common to own.
                if token.isascii() and len(token) < 3:
                    continue
                # Nor may a function word, in any script. The guard above is
                # ASCII-only and length-based, so it never applied to
                # Devanagari: "पर" is two characters and not ASCII, so it
                # owned a bucket outright, and romanized "par" is three so
                # it passed on length.
                #
                # The client's UP survey, LOCAL-9b0c573c17e8, 2026-09-08:
                # asked which local issue mattered most, the caller said
                # "संजय लाइन पर हूं" -- he was telling us who was on the
                # line -- and the only token it shared with any bucket was
                # "पर", from the law-and-order phrase "गुंडागर्दी पर रोक
                # लगनी चाहिए". His biggest election issue was recorded as
                # law and order. The survey completed and the client has no
                # way to tell that answer from a real one.
                #
                # A stoplist rather than a length rule for Devanagari,
                # because real two-character keywords exist there ("जल",
                # "कर", "घर") and would be lost.
                if token in _FUNCTION_WORD_TOKENS:
                    continue
                token_owners.setdefault(token, set()).add(str(raw_choice))
                if len(phrase_tokens) <= 2:
                    name_tokens.setdefault(token, set()).add(
                        str(raw_choice)
                    )

    hits: Dict[str, Dict[str, Any]] = {}
    for token in tokens:
        owners = token_owners.get(token)
        if not owners or len(owners) != 1:
            continue
        # Only a word of the option's short name identifies it. A word that
        # lives solely in a long example sentence is incidental to it, and
        # callers use those words for anything. 2026-10-09 batch: "दोनों
        # चीजें" was filed as mehangai on "चीजें" (from "चीजें बहुत ज्यादा
        # महंगी हो गई"), "...इन्होंने तो जातिवाद के रखा" as thode_santusht on
        # "इन्होंने", and "व्यवस्था सही नहीं है, ठीक है" as samanya on
        # "ठीक" (from "ठीक ठाक है"). Unclaimed replies go to the classifier.
        # This also covers question words, which used to be the only
        # long-sentence tokens refused.
        if token not in name_tokens:
            continue
        # A bare yes/no identifies no option, however unique the token looks
        # in the phrase bank. This is the semantic-menu veto applied to the
        # keyword tier: one stray "yes" donated by a bucket phrase was
        # enough to answer a three-option question for every caller who
        # simply agreed. Cheap here -- tokens is capped at
        # _KEYWORD_MATCH_MAX_TOKENS, so this is a handful of lookups a turn.
        if detect_common_intent(token).get("intent") in {"affirm", "negate"}:
            continue
        owner = next(iter(owners))
        raw_def = choices.get(owner)
        # A topic noun may not overrule the caller's own tone. On
        # LOCAL-1b559e082381 (2026-09-09) "की सरकार में कामकाज सही है" --
        # the government's work is FINE -- was recorded as विकास खराब,
        # because "कामकाज" happens to appear in exactly one bucket of that
        # stage: a kharab example sentence. The keyword itself is neutral;
        # the sentence around it said the opposite of the bucket it named.
        # A reply whose tone contradicts the bucket's tone is not answered
        # by that bucket, whatever vocabulary they share.
        reply_tone = _tone_of(tokens)
        if reply_tone:
            bucket_tone = _bucket_tone(raw_def)
            if bucket_tone and bucket_tone != reply_tone:
                continue
        route = None
        if isinstance(raw_def, dict):
            route = raw_def.get("next") or raw_def.get("route")
        hits[owner] = {"phrase": token, "route": route}
    return hits


def _relaxed_choice_match(
    choices: Dict[str, Any], utterance: str,
) -> Optional[Dict[str, Any]]:
    """A whole bucket phrase inside a longer, unambiguous answer.

    "Yeah, I have done with the district officer" carries the bucket phrase
    "district officer" verbatim, but at 6 extra tokens it failed the strict
    budget on a real call (2026-09-04): the turn fell to Gemini, which
    acknowledged the answer in words while capturing nothing, the question
    was re-asked, and the caller hung up. A multi-word phrase from the
    stage's own bucket is specific enough to accept inside filler when
    nothing negates it, the reply is not a question, and no other bucket
    also matches. Single-word phrases stay strict: they are the ones that
    appear in passing.

    The negation guard is directional, not global. It used to refuse any
    reply containing a नहीं, and on LOCAL-882da99f79d6 (2026-09-09) that
    threw away "नहीं, बेहतर है। पहले से तो बेहतर है।" -- the leading नहीं
    is a discourse marker answering the previous bot line, not a rejection
    of बेहतर -- so a caller who named the option twice was recorded as
    no_answer. _choice_is_negated only vetoes when the negator is attached
    to the matched words themselves ("बेहतर नहीं है" still refuses).
    """

    if not isinstance(choices, dict):
        return None
    # is_question_utterance only knows wh-words; a relaxed containment match
    # must also refuse auxiliary-led questions ("Should I have gone to the
    # district officer?") and anything STT closed with a question mark.
    # The caller must pass RAW text here: clean_text strips the "?", so a
    # pre-cleaned string would make the question-mark check unfalsifiable
    # and record "जिला अधिकारी के पास?" (a question) as an answer.
    raw = str(utterance or "").strip()
    if raw.endswith(("?", "？")) or is_question_utterance(raw):
        return None
    value = clean_text(normalize_short_confirmation(raw))
    if not value:
        return None
    tokens = value.split()
    # Short replies are answers; long deliberations ("let me think about the
    # whole process and tell you if it was easy") merely mention an option
    # inside a subordinate clause and belong to the grounded path.
    if len(tokens) > _RELAXED_MATCH_MAX_TOKENS:
        return None
    if tokens[0] in _AUX_QUESTION_LEADS:
        return None
    # A contrast marker reverses meaning at any distance ("पोर्टल पर तो
    # गया लेकिन कुछ नहीं हुआ"), so it stays a global refusal.
    if _CONTRAST_MARKERS & set(tokens):
        return None

    hits: Dict[str, Dict[str, Any]] = {}
    for raw_choice, raw_def in choices.items():
        for phrase in _normalize_choice_phrases(raw_def):
            candidate = clean_text(normalize_short_confirmation(phrase))
            if len(candidate.split()) < 2 or candidate not in value:
                continue
            best = hits.get(str(raw_choice))
            if best is None or len(candidate) > len(best["phrase"]):
                route = None
                if isinstance(raw_def, dict):
                    route = raw_def.get("next") or raw_def.get("route")
                hits[str(raw_choice)] = {
                    "phrase": candidate,
                    "route": route,
                }

    keyword_tier = False
    if not hits:
        hits = _distinctive_keyword_hits(choices, tokens)
        keyword_tier = True
    hits = {
        owner: hit
        for owner, hit in hits.items()
        if not _negated_in_clause(raw, hit["phrase"])
    }
    if len(hits) != 1:
        return None

    if keyword_tier:
        # A single non-prompt synonym must not outvote the caller's own
        # echo of a DIFFERENT option's wording. The distinctive-keyword
        # tier discards prompt words as evidence, and when the question
        # names its options (voting stage: "हाँ तय कर लिया है, या अभी तय
        # करना बाकी है?") that throws away exactly the words the caller
        # echoes. On LOCAL-d257bafb39dc (2026-09-16) "अभी फैसला करना वोट
        # के लिए" -- still deciding, in the undecided option's own words
        # -- was captured as haan_tay_hai because "फैसला" appears only in
        # that bucket's elaborated phrases. If any other bucket's phrase
        # shares two or more content tokens with the reply (prompt words
        # count here: an echo IS the evidence), the reply is ambiguous
        # and the clarification path must take it.
        winner = next(iter(hits))
        # Tokens the winner's own bank also uses are support FOR the winner,
        # not evidence against it: "नहीं, पहले से तो बेहतर है" shares
        # "पहले"/"से" with the पहले-जैसा bucket only because behtar's own
        # phrases say "पहले से बेहतर", and "Yeah, it was quite easy" shares
        # "it"/"was" with every English bucket. Counting those as ambiguity
        # broke both (suite, 2026-09-16). Only tokens foreign to the
        # winner's bank can testify for a rival option.
        winner_tokens = {
            tok
            for phrase in _normalize_choice_phrases(choices.get(winner))
            for tok in clean_text(
                normalize_short_confirmation(phrase)
            ).split()
        }
        token_set = {
            tok for tok in tokens
            if tok not in _TRAILING_POSTPOSITIONS
            and len(tok) >= 2
            and tok not in winner_tokens
        }
        for other_choice, other_def in choices.items():
            if str(other_choice) == winner:
                continue
            for phrase in _normalize_choice_phrases(other_def):
                phrase_tokens = {
                    tok
                    for tok in clean_text(
                        normalize_short_confirmation(phrase)
                    ).split()
                    if tok not in _TRAILING_POSTPOSITIONS and len(tok) >= 2
                }
                if len(token_set & phrase_tokens) >= 2:
                    return None

    raw_choice, hit = next(iter(hits.items()))
    choice = _safe_name(raw_choice, raw_choice)
    return {
        "choice": choice,
        "intent": choice,
        "confidence": 0.9,
        "source": "stage_choice_relaxed",
        "matched_phrase": hit["phrase"],
        "route": (
            _safe_name(hit["route"], str(hit["route"]))
            if hit["route"] else None
        ),
    }


_TRAILING_POSTPOSITIONS = {
    "में", "पर", "पे", "से", "को", "का", "की", "के", "तक",
    "मे", "par", "pe", "se", "me", "mein", "ko", "ka", "ki", "tak",
}


def _find_whole_words(haystack: str, needle: str) -> int:
    """Where needle appears as whole words, or -1."""

    start = 0
    while True:
        position = haystack.find(needle, start)
        if position < 0:
            return -1
        ends = position + len(needle)
        if ((position == 0 or haystack[position - 1] == " ")
                and (ends == len(haystack) or haystack[ends] == " ")):
            return position
        start = position + 1


def _phrase_variants(candidate: str) -> List[str]:
    """The phrase as written, and without its trailing postposition.

    A phrase bank is written with whichever postposition suited its author --
    "जन सेवा केंद्र में" -- but a caller uses the one their own sentence needs:
    "जन सेवा केंद्र से करवाया". Insisting on the author's choice throws away an
    option the caller named in full. Only stripped when two words survive, so
    the result is still a phrase rather than a bare noun.
    """

    tokens = candidate.split()
    if len(tokens) > 2 and tokens[-1] in _TRAILING_POSTPOSITIONS:
        return [candidate, " ".join(tokens[:-1])]
    return [candidate]


def _roman_skeleton(token: str) -> str:
    """A spelling-insensitive key for one romanized-Hindi word.

    Hindi written in Latin script has no canonical spelling: the same
    caller-word arrives as "mahangai" or "mehangai", "berojgari" or
    "berozgari", "bijali" or "bijli" depending on the STT's mood. Exact
    comparison therefore misses options the caller plainly named -- on
    LOCAL-8113ec74adb1 (2026-09-09) "mahangai berojgari aur bijali" matched
    nothing in a bank spelled "mehangai / berozgari / bijli". Folding to a
    consonant skeleton (vowels dropped, j/z and v/w merged, doubles
    collapsed) makes those spellings equal without equating different words.
    Only defined for ASCII tokens of four letters or more; short tokens keep
    too little skeleton to stay distinctive.
    """

    if not token.isascii() or len(token) < 4:
        return ""
    folded = token.lower().replace("z", "j").replace("w", "v")
    kept = [ch for i, ch in enumerate(folded)
            if ch not in "aeiou" or i == 0]
    skeleton = []
    for ch in kept:
        if not skeleton or skeleton[-1] != ch:
            skeleton.append(ch)
    return "".join(skeleton)


def _find_words_roman_tolerant(haystack: str, needle: str) -> int:
    """_find_whole_words, then a roman-skeleton pass for ASCII needles.

    Exact match always wins. The skeleton pass compares word-by-word, so it
    still requires the phrase's words in order as whole words -- only their
    spelling is forgiven.
    """

    exact = _find_whole_words(haystack, needle)
    if exact >= 0:
        return exact

    needle_tokens = needle.split()
    if not needle_tokens or not all(t.isascii() for t in needle_tokens):
        return -1
    needle_keys = [_roman_skeleton(t) for t in needle_tokens]
    if not all(needle_keys):
        return -1

    hay_tokens = haystack.split()
    width = len(needle_tokens)
    for i in range(len(hay_tokens) - width + 1):
        window = hay_tokens[i:i + width]
        if [_roman_skeleton(t) for t in window] == needle_keys:
            return len(" ".join(hay_tokens[:i])) + (1 if i else 0)
    return -1


def _answer_with_elaboration(
    choices: Dict[str, Any],
    text: str,
) -> Optional[Dict[str, Any]]:
    """One option, named in full, with the caller's own words after it.

    _stage_phrase_match requires the phrase to be nearly the whole reply --
    three spare words -- which is right for a single word like "portal" but
    throws away an ordinary sentence. On the 2026-09-09 run a caller said
    "गाँव के CSC सेंटर से करवाया, ऐसा ही चल रहा है यहाँ पिछले कई महीनों से"
    eight times in a row, named the channel every time, and the survey
    recorded nothing; 78 of 2,100 callers ended a call with no answers at
    all for this reason alone.

    Loosening the budget outright is what turned "संजय लाइन पर हूं" into a
    law-and-order complaint, so the tail is only allowed when the reply
    cannot mean anything else:

      - the phrase is multi-word, so it is the option named rather than a
        word the option happens to contain;
      - exactly one bucket is named, so there is nothing to choose between;
      - no negator is attached to the named option itself, which is what
        separates "पोर्टल पर किया था" from "पोर्टल पर नहीं, केंद्र गया था".
        The veto used to be global -- any नहीं anywhere in the reply -- and
        on LOCAL-882da99f79d6 (2026-09-09) that refused "सबसे ज्यादा था
        कानून व्यवस्था यहां का गड़बड़ है... कोई काम हो नहीं रहा है": the
        caller named the option in his fourth word and a नहीं three clauses
        later, complaining about the courts, threw the answer away. The
        directional check (_choice_is_negated) keeps the real protection;
      - no contrast marker anywhere, still global: "सड़क ठीक लेकिन..."
        reverses meaning at a distance;
      - the option leads, because an answer comes before its elaboration and
        a passing mention comes after.

    Questions are already refused by the caller of this function.
    """

    value = clean_text(text)
    if not value or not isinstance(choices, dict):
        return None

    tokens = set(value.split())
    if _CONTRAST_MARKERS & tokens:
        return None
    if is_question_utterance(value):
        return None

    # Ambiguity is judged over the whole reply, before position is
    # considered: "I tried the pm kisan portal and then the district officer
    # place" names two options, and dropping the later one for being late
    # would turn a reply that chooses nothing into a confident answer.
    hits: Dict[str, Tuple[str, int]] = {}
    for raw_choice, raw_def in choices.items():
        # A yes/no bucket never matches here: "जी हां" is multi-word but
        # carries no content, so anything after it may retract it ("जी हां,
        # यह गलत नंबर है"). Those replies belong to is_leading_affirmation,
        # which has its own contradiction guard.
        if canonical_intent(_safe_name(raw_choice, str(raw_choice))) in {
            "affirm", "negate",
        }:
            continue
        for phrase in _normalize_choice_phrases(raw_def):
            candidate = clean_text(normalize_short_confirmation(phrase))
            if len(candidate.split()) < 2:
                continue
            for variant in _phrase_variants(candidate):
                position = _find_whole_words(value, variant)
                if position < 0:
                    continue
                if len(variant) > len(hits.get(raw_choice, ("", 0))[0]):
                    hits[raw_choice] = (variant, position)
                break

    if len(hits) != 1:
        return None

    raw_choice, (phrase, position) = next(iter(hits.items()))
    # An answer comes before its elaboration; a passing mention comes after.
    if position > len(value) // 2:
        return None
    # A negator in the same clause rejects the option it names.
    if _negated_in_clause(text, phrase):
        return None

    raw_def = choices.get(raw_choice)
    route = None
    if isinstance(raw_def, dict):
        route = raw_def.get("next") or raw_def.get("route")
    choice = _safe_name(raw_choice, str(raw_choice))
    return {
        "choice": choice,
        "intent": choice,
        "confidence": 0.92,
        "source": "stage_choice_elaborated",
        "matched_phrase": phrase,
        "route": _safe_name(route, str(route)) if route else None,
    }


# Buckets whose meaning is a conversation control, not a menu option. A
# reply naming "callback" vocabulary alongside a real option is not a caller
# torn between two menu choices.
_NON_MENU_INTENTS = frozenset({
    "affirm", "negate", "callback", "transfer_request", "not_interested",
    "repeat", "bot_identity", "wrong_person", "stop_dnc",
})


def detect_named_options(
    stage_def: Dict[str, Any],
    text: str,
) -> List[Dict[str, Any]]:
    """Every menu option the reply names, in the order it names them.

    Exists for the caller who answers a pick-one question with a list.
    "मैडम, महंगाई, बेरोजगारी और शिक्षा" (LOCAL-b53486471999, 2026-09-09)
    names two of the four options; the ambiguity guards rightly refuse to
    pick one, but what followed was worse than picking: the model said it
    had understood and the full menu was read again, twice. Naming the tie
    lets the engine ask the one question a human would: "इनमें से कोई एक?"

    Returns [] unless at least two distinct menu options are named, none of
    them negated, with no contrast marker or question anywhere in the reply.

    Negation is judged per option, directionally, not by the presence of a
    negator anywhere: on LOCAL-8113ec74adb1 (2026-09-09) "mahangai
    berojgari aur bijali vyavastha kuchh bhi sahi nahin hai" names three
    options and then complains that nothing is right -- the nahin belongs
    to "sahi", not to the options, but a global veto silenced the
    tie-break and the classifier silently recorded just the first option.
    "ना मायावती ना अखिलेश" stays excluded: there every named option is
    itself negated, so the filter below removes both.
    """

    value = clean_text(normalize_short_confirmation(text))
    if not value:
        return []
    tokens = set(value.split())
    if _CONTRAST_MARKERS & tokens:
        return []
    if str(text or "").strip().endswith(("?", "？")):
        return []
    if is_question_utterance(value):
        return []

    choices = stage_def.get("choices") or {}
    if not isinstance(choices, dict):
        return []

    named: Dict[str, Tuple[str, int]] = {}
    for raw_choice, raw_def in choices.items():
        if canonical_intent(str(raw_choice)) in _NON_MENU_INTENTS:
            continue
        best: Optional[Tuple[str, int]] = None
        for phrase in _normalize_choice_phrases(raw_def):
            candidate = clean_text(normalize_short_confirmation(phrase))
            if not candidate:
                continue
            words = candidate.split()
            # A single word must be able to own a bucket on its own:
            # function words and short latin tokens appear in passing.
            if len(words) == 1:
                if candidate in _FUNCTION_WORD_TOKENS:
                    continue
                if candidate.isascii() and len(candidate) < 4:
                    continue
            for variant in _phrase_variants(candidate):
                # Roman-tolerant: "mahangai" must find "mehangai". Feeds
                # only the tie-break QUESTION, never a recorded answer, so
                # a forgiving spelling match is safe here.
                position = _find_words_roman_tolerant(value, variant)
                if position < 0:
                    continue
                if best is None or len(variant) > len(best[0]):
                    best = (variant, position)
                break
        if best:
            named[str(raw_choice)] = best

    # An option the caller names only to reject it is not a candidate.
    _dismissed = dismissed_problem_options(stage_def, text)
    named = {
        raw_choice: (phrase, position)
        for raw_choice, (phrase, position) in named.items()
        if not _choice_is_negated(value, [phrase])
        and raw_choice not in _dismissed
    }

    if len(named) < 2:
        return []

    return [
        {"choice": raw_choice, "phrase": phrase, "position": position}
        for raw_choice, (phrase, position) in sorted(
            named.items(), key=lambda item: item[1][1]
        )
    ]


def pick_one_line(language: Any, phrases: List[str]) -> str:
    """The question a human asks when given two answers to a pick-one."""

    names = list(phrases)[:3]
    requested = normalize_dialogue_language(language)
    if requested == "hi-IN":
        return (
            "आपने एक से ज़्यादा बताए। कृपया इनमें से कोई एक बताइए: "
            + " या ".join(names) + "?"
        )
    if requested == "te-IN":
        return (
            "మీరు ఒకటి కంటే ఎక్కువ చెప్పారు. దయచేసి వీటిలో ఒక్కటే చెప్పండి: "
            + " లేదా ".join(names) + "?"
        )
    return (
        "You mentioned more than one. Please pick just one: "
        + " or ".join(names) + "?"
    )


def stage_allows_multiple(stage_def: Dict[str, Any]) -> bool:
    """Whether a menu stage records every option the caller names.

    Set per stage in the campaign ("multi_capture": true). A caller who
    says "महंगाई बेरोजगारी दोनों है" to "which problem" has answered; a
    human interviewer notes both and moves on (client, 2026-10-16,
    LOCAL-0b656fc5f83e). Exclusive scales (satisfied / dissatisfied) keep
    the tie-break question.
    """

    value = (stage_def or {}).get("multi_capture")
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def multi_capture_ack_line(language: Any, phrases: List[str]) -> str:
    """Short acknowledgement that every named option was noted."""

    names = list(phrases)[:3]
    requested = normalize_dialogue_language(language)
    if requested == "hi-IN":
        return "जी, " + " और ".join(names) + ", दोनों नोट कर लिए।" if len(
            names
        ) == 2 else "जी, " + ", ".join(names) + ", सब नोट कर लिए।"
    if requested == "te-IN":
        return "సరే, " + ", ".join(names) + " అన్నీ నోట్ చేసుకున్నాను."
    return "Noted, " + " and ".join(names) + "."


# How a caller addresses the surveyor mid-sentence. Stripped only from the
# END of a reply, and only to rescue an exact option echo: "कोई और मैडम?"
# is the option "कोई और" plus an address and uptalk, not a question.
_TRAILING_VOCATIVES = frozenset({
    "मैडम", "मैम", "सर", "जी", "भैया", "दीदी", "बहन", "साहब",
    "madam", "maam", "sir", "ji", "bhaiya", "didi", "sahab",
})


def _option_opens_affirmative(raw_def: Any, raw_choice: Any) -> bool:
    """This option's bank or name OPENS with an affirmation token."""

    candidates = list(_normalize_choice_phrases(raw_def))
    candidates.append(str(raw_choice).replace("_", " "))
    for phrase in candidates:
        tokens = clean_text(phrase).split()
        if tokens and tokens[0] in _AFFIRM_LEAD_TOKENS:
            return True
    return False


def _choice_is_affirmative(choices: Any, choice_intent: str) -> bool:
    """The chosen option itself MEANS yes, so a bare yes does name it.

    The bare-affirmation veto assumes a yes carries no menu content. That
    is true for "महंगाई / बेरोज़गारी / सड़क" menus and false for decision
    stages: on LOCAL-46f0e48996f6 (2026-09-10) "क्या आपने तय कर लिया है..."
    offered "हाँ तय कर लिया है / अभी तय करना बाकी है", the caller said
    "Han ji han ji han ji.", Gemini correctly picked haan_tay_hai -- and
    the veto refused it, so the bot asked him to repeat what he had just
    answered (in English, thanks to a separate mirror bug). An option
    whose phrase bank or name OPENS with an affirmation token is a
    yes-option, and a bare yes legitimately picks it.
    """

    if not isinstance(choices, dict) or not choice_intent:
        return False
    for raw_choice, raw_def in choices.items():
        if canonical_intent(str(raw_choice)) != choice_intent:
            continue
        candidates = list(_normalize_choice_phrases(raw_def))
        candidates.append(str(raw_choice).replace("_", " "))
        for phrase in candidates:
            tokens = clean_text(phrase).split()
            if tokens and tokens[0] in _AFFIRM_LEAD_TOKENS:
                return True
    return False


def _claim_rests_on_bare_affirmation(
    stage_def: Dict[str, Any],
    claim: Optional[Dict[str, Any]],
    text: str,
) -> bool:
    """The stage claimed this reply only because it OPENS with a yes.

    _choice_is_affirmative lets a bare yes pick an option that means yes,
    which is right when the caller is answering. It is wrong when the yes
    is the opening of a presence announcement: Lalit, LOCAL-0be6452165ba,
    2026-09-18, said "हां जी, मैं लाइन पर हूं, मैंने कहा खड़ा हो" into the
    idle nudge, the leading "हां" picked "हाँ तय कर लिया है", and the
    survey recorded that he had decided whom to vote for. Nothing flagged
    it: the match was local and confident, so audio arbitration never saw
    the turn.

    Pure affirm/negate buckets are excluded. At consent_check the "हां जी"
    IS the consent -- that is the whole reason the stage gets first refusal
    over a presence check -- and only a bucket carrying content beyond the
    agreement itself can be claimed by accident this way.
    """

    if not isinstance(claim, dict):
        return False
    intent = str(claim.get("intent") or claim.get("choice") or "")
    if intent in ("", "affirm", "negate"):
        return False
    if not is_leading_affirmation(text):
        return False
    choices = stage_def.get("choices") or {}
    if _utterance_names_semantic_choice(choices, intent, text):
        return False
    return _choice_is_affirmative(choices, intent)


def _utterance_names_semantic_choice(
    choices: Any,
    choice_intent: str,
    text: str,
) -> bool:
    """The reply carries a content token of the option the model picked.

    SEMANTIC_MENU_VETO exists for BARE affirmations ("यस, आई एम देयर"
    classified as "difficult", 2026-09-05): a yes cannot pick one of three
    options. But on LOCAL-819af1ca99c7 and LOCAL-5ee89ebd1a49 (2026-09-10)
    it also vetoed "Yeah, here the electricity problem is more" (choice
    sadak_aur_bijli) and "Yes, I'm here. BJP is better." (choice bjp) --
    answers that NAME their option after a polite yes -- and both callers
    had to repeat themselves. If a 3+ character token from the chosen
    option's phrase bank (or its name) appears in the reply, the model's
    pick is grounded in the caller's own words and the veto stands down.
    """

    if not isinstance(choices, dict) or not choice_intent:
        return False
    tokens = set(clean_text(text).split())
    if not tokens:
        return False
    for raw_choice, raw_def in choices.items():
        if canonical_intent(str(raw_choice)) != choice_intent:
            continue
        candidates = list(_normalize_choice_phrases(raw_def))
        candidates.append(str(raw_choice).replace("_", " "))
        for phrase in candidates:
            for tok in clean_text(phrase).split():
                # Digits carry meaning at 2 chars ("18", "30", "50"):
                # without them "Yes, 18 to 30" stayed vetoed at the age
                # stage because every content token of age_18_30 is a
                # number (final review, 2026-09-10).
                meaningful = len(tok) >= 3 or (
                    len(tok) >= 2 and tok.isdigit()
                )
                if meaningful and tok in tokens:
                    return True
    return False


def _exact_option_echo(
    choices: Any,
    core: str,
) -> Optional[Dict[str, Any]]:
    """The reply, minus address words, IS one option verbatim -- or nothing."""

    if not core or not isinstance(choices, dict):
        return None

    hits: Dict[str, str] = {}
    for raw_choice, raw_def in choices.items():
        for phrase in _normalize_choice_phrases(raw_def):
            candidate = clean_text(normalize_short_confirmation(phrase))
            if candidate and candidate == core:
                hits[str(raw_choice)] = candidate
                break

    if len(hits) != 1:
        return None

    raw_choice = next(iter(hits))
    raw_def = choices.get(raw_choice)
    route = None
    if isinstance(raw_def, dict):
        route = raw_def.get("next") or raw_def.get("route")
    choice = _safe_name(raw_choice, str(raw_choice))
    return {
        "choice": choice,
        "intent": choice,
        "confidence": 0.95,
        "source": "stage_choice_vocative_echo",
        "matched_phrase": core,
        "route": _safe_name(route, str(route)) if route else None,
    }


def answers_another_question(
    config: Dict[str, Any],
    stage_name: str,
    text: str,
) -> bool:
    """The reply is verbatim an option of a different question, not this one.

    At the CM question "बीजेपी बीजेपी बीजेपी" names a party, and the model
    turned it into cm_preference=yogi_adityanath (2026-10-08 classifier
    benchmark, 3.8- and 3.5-flash): an inference stored as the caller's
    answer. Repeated words are collapsed first, so an insistent caller
    reads the same as a terse one.
    """

    words = clean_text(normalize_short_confirmation(text)).split()
    core = " ".join(
        word for i, word in enumerate(words) if i == 0 or word != words[i - 1]
    )
    if not core:
        return False
    stages = config.get("stages") or {}
    current = stages.get(stage_name) or {}
    if _exact_option_echo(current.get("choices") or {}, core):
        return False
    return any(
        name != stage_name
        and isinstance(stage, dict)
        and _exact_option_echo(stage.get("choices") or {}, core)
        for name, stage in stages.items()
    )


def detect_stage_choice(stage_def: Dict[str, Any], text: str) -> Optional[Dict[str, Any]]:
    # A reply that ends as a question is the caller asking, not answering:
    # "जिला अधिकारी के पास?" is "should I have gone to the district
    # officer?", and clean_text strips the "?" so the strict path would
    # otherwise record it as the answer. Checked here on the RAW text, once,
    # for both the strict and relaxed paths; the worst case for a genuine
    # answer that STT decorated with "?" is one polite re-ask, while a
    # question stored as an answer is wrong data the client cannot detect.
    #
    # One narrow rescue first: an option echoed verbatim with an address
    # word and uptalk. On LOCAL-b53486471999 (2026-09-09) "Koi Aur madam"
    # was captured and "कोई और मैडम?" -- same caller, same answer, politer
    # punctuation -- was refused, so the same menu was read again. The
    # address word is the evidence: a caller saying "मैडम" is talking TO
    # the surveyor. Without one ("जिला अधिकारी के पास?"), the veto stands.
    if str(text or "").strip().endswith(("?", "？")):
        words = clean_text(normalize_short_confirmation(text)).split()
        stripped_vocative = False
        while words and words[-1] in _TRAILING_VOCATIVES:
            words.pop()
            stripped_vocative = True
        if stripped_vocative and words:
            echoed = _exact_option_echo(
                stage_def.get("choices") or {}, " ".join(words)
            )
            if echoed:
                return echoed
        return None

    # "मुझे पता नहीं" refuses to know; it does not answer no. The phrase bank
    # matches it as a no anyway because it carries a negation token, and on
    # the client's live PM-KISAN survey that turned "I don't remember" into
    # "did not receive a grievance number" and, worse, turned "I don't know"
    # into "not satisfied with the resolution" -- manufacturing
    # dissatisfaction and routing the caller into the review branch
    # (2026-09-08). binary_polarity already refuses these; this path did not,
    # and it runs first. A stage that offers its own not-known option is left
    # alone, so the match below can select it.
    dont_know_fallback = ""
    if is_dont_know(text):
        # No bucket to put it in means there is nothing to select, so the
        # veto stands and the reply resolves to nothing.
        bucket = dont_know_bucket_name(stage_def)
        if not bucket:
            return None
        # A bucket exists, so hold it as a fallback and let the phrase match
        # below run first. It cannot be applied here, ahead of the match: on
        # an AWARENESS question the campaign deliberately files "नहीं पता था"
        # ("I did not know that") under its own `no` bucket, because not
        # having known IS the answer to "were you aware", not a refusal to
        # answer. Selecting the not-known bucket up front overrode the
        # campaign's own phrase bank on 12 such phrases across the client's
        # Digital Banking Safety survey. Whatever the campaign enumerated
        # explicitly wins; this only catches what no bucket claimed.
        dont_know_fallback = bucket

    choices = stage_def.get("choices") or {}
    normalized_text = normalize_short_confirmation(text)

    # "कानून व्यवस्था तो ठीक है" at a which-problem question rules that
    # option out; it must not be the one the matchers below pick.
    if isinstance(choices, dict):
        _dismissed = dismissed_problem_options(stage_def, text)
        if _dismissed:
            choices = {
                k: v for k, v in choices.items() if str(k) not in _dismissed
            }
            stage_def = {**stage_def, "choices": choices}

    if isinstance(choices, list):
        normalized: Dict[str, Any] = {}
        for index, item in enumerate(choices, start=1):
            if isinstance(item, dict):
                key = str(
                    item.get("value")
                    or item.get("key")
                    or item.get("name")
                    or f"choice_{index}"
                )
                normalized[key] = item
            else:
                normalized[str(item)] = [str(item)]
        choices = normalized

    if not isinstance(choices, dict):
        choices = {}

    # Universal yes/no/callback vocabulary is applied here, at match time, from a
    # single application-layer bank rather than being copied into every compiled
    # campaign. The compiler is free to author campaign-specific phrasing in the
    # stage's own choices; both are matched together below.
    universal = universal_route_phrases(stage_def)

    route_keys = set(choices) | set(universal)
    if not route_keys:
        return None

    matches: List[Dict[str, Any]] = []

    # A yes/no-SHAPED menu whose buckets aren't named affirm/negate:
    # "क्या आपने तय कर लिया है... हाँ तय कर लिया है, या अभी तय करना बाकी
    # है?" offers exactly one option that MEANS yes and exactly one
    # substantive alternative. On the 2026-09-11 morning calls
    # (LOCAL-148a711b6e5a) "जी नहीं!" and "नहीं!" at that stage drew two
    # clarifications before "नहीं तय कर पाए" finally landed -- a no to a
    # yes/no question is the other option, and it must match locally just
    # as a bare yes matches the yes-option. Ambiguous menus (zero or 2+
    # yes-flavored options, or several alternatives) keep the old
    # behaviour: bare yes/no proves nothing there.
    _affirm_flavored = [
        rc for rc in choices
        if _option_opens_affirmative(choices.get(rc), rc)
    ]
    _negation_target = None
    if len(_affirm_flavored) == 1:
        _others = [
            rc for rc in choices
            if rc not in _affirm_flavored
            and canonical_intent(str(rc)) not in (
                "dont_know", "other", "repeat", "callback",
                "affirm", "transfer_request",
            )
        ]
        if len(_others) == 1:
            _negation_target = _others[0]

    go_on = is_go_on_request(normalized_text)
    for raw_choice in route_keys:
        if go_on and canonical_intent(raw_choice) == "negate":
            # The "ना" that softens "बोलो ना" is not a no; letting the
            # universal no-bank claim it made "अरे, सुनाओ ना" ambiguous.
            continue
        raw_def = choices.get(raw_choice)
        choice = _safe_name(raw_choice, str(raw_choice))
        phrases = _normalize_choice_phrases(raw_def)
        phrases = list(
            dict.fromkeys(
                [
                    str(raw_choice),
                    *phrases,
                    *universal.get(canonical_intent(raw_choice), ()),
                ]
            )
        )

        matched_here = False
        for phrase in phrases:
            normalized_phrase = normalize_short_confirmation(phrase)
            if _stage_phrase_match(normalized_text, normalized_phrase):
                route = None
                if isinstance(raw_def, dict):
                    route = raw_def.get("next") or raw_def.get("route")

                matches.append({
                    "choice": choice,
                    "intent": choice,
                    "confidence": 0.98,
                    "source": "stage_choice",
                    "matched_phrase": phrase,
                    "route": _safe_name(route, str(route)) if route else None,
                })
                matched_here = True

        # A reply that opens with a clear affirmation still means "yes" to the
        # stage question even with trailing words the phrase list cannot cover
        # ("yes I would like to", "yes speaking, I'm Lavanya"). Without this the
        # turn falls to Gemini and costs 3-4s.
        # Keyed on what the bucket *means*, not on what it is called. Both
        # fallbacks used to require a choice named literally "affirm" or
        # "negate", so a stage whose compiler named its buckets "yes"/"no"
        # got no local yes/no matching at all and paid a 3-4s model hop on
        # every plain answer. LOCAL-24bb505cd2a0 (2026-09-07) hit this at
        # dissatisfaction_review: "Han de dijiye" satisfied
        # is_leading_affirmation and still went to Gemini, which acknowledged
        # it and then re-asked the same question.
        choice_intent = canonical_intent(choice)

        if (
            not matched_here
            and (
                choice_intent == "affirm"
                # The single yes-flavored option of a yes/no-shaped menu:
                # a bare yes names it (see _affirm_flavored above).
                or _affirm_flavored == [raw_choice]
            )
            and (
                is_leading_affirmation(normalized_text)
                # "पूछिए" / "अरे, सुनाओ ना" to "may I ask you a few
                # questions" is consent without a हाँ in front. Only for a
                # genuine yes bucket: at a substantive question it is
                # still "go on", not an option (see below).
                or (choice_intent == "affirm" and go_on)
            )
            # A bare politeness particle commits to a genuine yes/no consent
            # (choice_intent == "affirm") but not to a SUBSTANTIVE option
            # that merely opens affirmatively: "जी" to "have you decided
            # whom to vote for?" is acknowledgement, not haan_tay_hai
            # (LOCAL-ae66930ce7d6, 2026-09-19). Such a reply falls through
            # to the clarification ladder and is asked again.
            and not (
                choice_intent != "affirm"
                and (
                    is_bare_weak_agreement(normalized_text)
                    or is_go_on_request(normalized_text)
                )
            )
        ):
            route = None
            if isinstance(raw_def, dict):
                route = raw_def.get("next") or raw_def.get("route")
            matches.append({
                "choice": choice,
                "intent": choice_intent,
                "confidence": 0.9,
                "source": "stage_choice",
                # A go-on request IS the yes, whole: recording only its
                # first word ("अरे") let the softening "ना" at the end
                # read as a negated option (see the negate fallback).
                "matched_phrase": (
                    normalized_text if go_on else normalized_text.split()[0]
                ),
                "route": _safe_name(route, str(route)) if route else None,
            })

        # The same courtesy for a refusal. Only the affirm side had this, so
        # "nahi hua tha" went to the model while "haan hua tha" was matched
        # locally -- a yes/no question that could only hear the yes.
        if (
            not matched_here
            and (
                choice_intent == "negate"
                # The lone substantive alternative to the yes-option: a
                # bare no to a yes/no question picks it.
                or (
                    _negation_target is not None
                    and raw_choice == _negation_target
                )
            )
            and is_leading_negation(normalized_text)
        ):
            route = None
            if isinstance(raw_def, dict):
                route = raw_def.get("next") or raw_def.get("route")
            matches.append({
                "choice": choice,
                "intent": choice_intent,
                "confidence": 0.9,
                "source": "stage_choice",
                # The WHOLE reply, not its first token: "जी नहीं" with
                # matched_phrase "जी" reads to _choice_is_negated as the
                # option "जी" followed by a negator -- the caller
                # "rejecting" it -- and the polite no was vetoed into a
                # clarification. A match this fallback produced IS the
                # negation; it cannot also be a negated option name.
                "matched_phrase": normalized_text,
                "route": _safe_name(route, str(route)) if route else None,
            })

    # A named option with a negator attached is the caller rejecting it,
    # not choosing it. On LOCAL-681a72025365 (2026-09-09) "ना मायावती ना
    # अखिलेश यादव" -- NEITHER of them -- was recorded as akhilesh_yadav at
    # 0.98 confidence, inverting the caller's stated preference in the
    # survey data. Direction matters in Hindi: ना negates the name after
    # it, नहीं the name before it, so the correction "मायावती नहीं,
    # अखिलेश यादव" still records अखिलेश. A vetoed match falls through to
    # the clarification ladder rather than being reinterpreted.
    phrases_by_choice: Dict[str, List[str]] = {}
    for m in matches:
        phrases_by_choice.setdefault(m["choice"], []).append(
            m["matched_phrase"]
        )
    vetoed = {
        choice
        for choice, phrases in phrases_by_choice.items()
        if _choice_is_negated(normalized_text, phrases)
    }
    matches = [m for m in matches if m["choice"] not in vetoed]

    if not matches:
        # Strict matching heard nothing; the stage's own buckets get one
        # relaxed look before the turn is surrendered to Gemini. Universal
        # yes/no phrases are excluded: their strictness is what keeps a
        # stray "haan" inside a longer sentence from answering a question.
        # RAW text, not normalized_text: the relaxed matcher's question-mark
        # guard needs the punctuation clean_text strips.
        if dont_know_fallback:
            # Ahead of the relaxed matcher, not after it. The reply is a
            # refusal to know, so a single stray keyword inside it means
            # nothing, and letting the relaxed path have it is how "संजय
            # लाइन पर हूं" became "law and order" on the same call.
            #
            # The bucket existed and the caller answered it; only the
            # contiguous phrase match could not reach it, because the bank
            # stores "मुझे याद नहीं है" and he said "याद नहीं मुझे". The
            # relaxed path cannot rescue that either -- negated phrases are
            # barred from donating tokens, necessarily, or "याद" would claim
            # the bucket from any sentence. So nothing could pick the right
            # bucket, the turn went to the model, and stage_past_vote was
            # asked five times on LOCAL-9b0c573c17e8 (2026-09-08) until a
            # self-declared first-time voter said "बीजेपी" to end it. That
            # was stored as his last vote. Badgering does not produce
            # missing data, it produces confident wrong data.
            raw_def = (
                choices.get(dont_know_fallback)
                if isinstance(choices, dict)
                else None
            )
            route = None
            if isinstance(raw_def, dict):
                route = raw_def.get("next") or raw_def.get("route")
            return {
                "choice": dont_know_fallback,
                "intent": dont_know_fallback,
                "confidence": 0.9,
                "source": "stage_choice_dont_know",
                "matched_phrase": text,
                "route": _safe_name(route, str(route)) if route else None,
            }

        elaborated = _answer_with_elaboration(
            choices if isinstance(choices, dict) else {}, text
        )
        if elaborated:
            return elaborated

        antonym_text = _negation_as_antonym(
            choices if isinstance(choices, dict) else {}, normalized_text
        )
        if antonym_text:
            antonym = detect_stage_choice(stage_def, antonym_text)
            if antonym:
                return {**antonym, "matched_phrase": text}

        relaxed = _relaxed_choice_match(
            choices if isinstance(choices, dict) else {}, text,
        )
        if relaxed:
            return relaxed
        numeric = _numeric_range_match(
            choices if isinstance(choices, dict) else {}, normalized_text
        )
        if numeric:
            return numeric
        read_back = _numeric_range_read_back(
            choices if isinstance(choices, dict) else {}, normalized_text
        )
        if read_back:
            return read_back
        # Last rung: one VOWEL of tolerance against the stage's own
        # buckets (थोड़ा for थोड़े). Deliberately after every strict layer
        # and before the model, so a unique near-miss stays a local match
        # -- and so the presence-check guard in handle_turn, which asks
        # this function whether the reply carries an answer, now sees
        # "मैं थोड़ा संतुष्ट हूं" for what it is (LOCAL-d37a01c8285c).
        fuzzy = _fuzzy_choice_match(
            choices if isinstance(choices, dict) else {}, normalized_text
        )
        if fuzzy:
            return fuzzy
        return None

    if _reply_contradicts_itself(matches, normalized_text):
        return None
    if _names_several_options(matches):
        return None

    winner = max(
        matches, key=lambda item: len(clean_text(item["matched_phrase"]))
    )
    if _another_option_named_beside(
        choices if isinstance(choices, dict) else {}, normalized_text, winner,
    ):
        return None
    return winner


# A caller answering a numeric-range menu with the number itself.
# On LOCAL-8fba13818cac (2026-09-11) "50।" at the age question found no
# local match (banks say "18 to 30", "31 se 50", "above 50" -- never a
# bare number), went to Gemini, and was filed under 50-से-ऊपर; the same
# caller's "50 साल!" on LOCAL-46f0e48996f6 landed in 31-50. The menu
# itself says "31 से 50 साल", so 50 belongs there -- deterministically,
# not per model mood. The ranges come from the campaign's own phrases, so
# this works for any numeric menu, not just age. Deliberately narrow:
# only a lone number plus neutral filler words qualifies -- anything
# relational ("50 से ऊपर", "50 plus", "under 30") carries direction the
# bare number lacks and is left to the phrase banks and Gemini.
_NUMERIC_RANGE_BETWEEN_RE = re.compile(
    r"(\d+)\s*(?:to|se|से|-|–)\s*(\d+)"
)
_NUMERIC_RANGE_ABOVE_RE = re.compile(
    r"(?:above|over|more\s+than)\s+(\d+)"
    r"|(\d+)\s*(?:se|से|के)?\s*(?:upar|ऊपर|zyada|ज्यादा|ज़्यादा|paar|पार)"
    r"|(\d+)\s*\+"
)

# The only words allowed to accompany the number. Anything else means the
# reply carries more than a bare number and this matcher must stand down.
_NUMERIC_REPLY_FILLERS = frozenset({
    "साल", "sal", "saal", "years", "year", "yrs", "उम्र", "umar", "umra",
    "age", "मेरी", "meri", "मेरा", "mera", "मैं", "main", "hoon", "hun",
    "हूँ", "हूं", "ka", "ki", "का", "की", "ji", "जी", "है", "hai", "ho",
    "i", "am", "my", "is", "को", "ko", "अभी", "abhi",
})


def _choice_numeric_ranges(
    choices: Dict[str, Any],
) -> Dict[Any, Tuple[str, int, Optional[int]]]:
    """Numeric ranges each option's own phrases declare."""

    ranges: Dict[Any, Tuple[str, int, Optional[int]]] = {}
    for raw_choice, raw_def in choices.items():
        lo: Optional[int] = None
        hi: Optional[int] = None
        above: Optional[int] = None
        for phrase in _normalize_choice_phrases(raw_def):
            lowered = str(phrase).lower()
            for m in _NUMERIC_RANGE_BETWEEN_RE.finditer(lowered):
                a, b = int(m.group(1)), int(m.group(2))
                if a > b:
                    continue
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
            for m in _NUMERIC_RANGE_ABOVE_RE.finditer(lowered):
                bound = int(next(g for g in m.groups() if g))
                above = bound if above is None else min(above, bound)
        if lo is not None and hi is not None:
            ranges[raw_choice] = ("between", lo, hi)
        elif above is not None:
            ranges[raw_choice] = ("above", above, None)
    return ranges


def numeric_boundary_choices(
    choices: Dict[str, Any], text: str,
) -> List[str]:
    """[range option, above option] when a bare number is the shared bound.

    "पचास से ऊपर" reached STT as "₹50" on LOCAL-ec676127ba21 (2026-10-10)
    and was filed under 31-50; a bare boundary number cannot tell the two
    apart once STT drops the direction words.
    """

    if not isinstance(choices, dict):
        return []
    tokens = clean_text(normalize_short_confirmation(text)).split()
    digits = {t for t in tokens if t.isdigit()}
    if len(digits) != 1 or any(
        t not in _NUMERIC_REPLY_FILLERS for t in tokens if not t.isdigit()
    ):
        return []
    value = int(next(iter(digits)))
    ranges = _choice_numeric_ranges(choices)
    above = [c for c, (kind, a, _) in ranges.items() if kind == "above" and a == value]
    between = [c for c, (kind, a, b) in ranges.items()
               if kind == "between" and b == value]
    if len(above) == 1 and len(between) == 1:
        return [str(between[0]), str(above[0])]
    return []


def _numeric_range_match(
    choices: Dict[str, Any], normalized_text: str
) -> Optional[Dict[str, Any]]:
    """A bare number picks the single option whose range contains it."""

    if not isinstance(choices, dict) or not choices:
        return None
    tokens = clean_text(normalized_text).split()
    digit_tokens = [t for t in tokens if t.isdigit()]
    # Callers repeat themselves for emphasis or against bad lines: "50 50।"
    # on LOCAL-48b48f2b5a22 (2026-09-11) was the caller's third attempt at
    # the age question and this matcher stood down over the duplicate,
    # closing the call as unmatched. Identical repeated numbers are ONE
    # answer. Distinct numbers ("18 30") still stand down -- that reply is
    # genuinely ambiguous.
    if len(set(digit_tokens)) == 1 and len(digit_tokens) > 1:
        digit_tokens = digit_tokens[:1]
    if len(digit_tokens) != 1:
        return None
    if any(
        t not in _NUMERIC_REPLY_FILLERS
        for t in tokens
        if not t.isdigit()
    ):
        return None
    value = int(digit_tokens[0])
    # STT garble guard: "50 से ऊपर" was transcribed "500 से ऊपर" on
    # LOCAL-3ac0f7c25f51 -- a trailing-zero inflation. No human age or
    # menu range runs past 120, so shed trailing zeros until plausible.
    while value > 120 and value % 10 == 0:
        value //= 10
    if value <= 0 or value > 120:
        return None
    ranges = _choice_numeric_ranges(choices)
    # A real numeric menu declares at least two ranges; one lone range is
    # not enough context to claim a bare number.
    if len(ranges) < 2:
        return None
    hits = [
        raw_choice
        for raw_choice, (kind, a, b) in ranges.items()
        if (kind == "between" and a <= value <= b)
        or (kind == "above" and value > a)
    ]
    if len(hits) != 1:
        return None
    if numeric_boundary_choices(choices, normalized_text):
        return None
    raw_choice = hits[0]
    raw_def = choices.get(raw_choice)
    route = None
    if isinstance(raw_def, dict):
        route = raw_def.get("next") or raw_def.get("route")
    return {
        "choice": _safe_name(raw_choice, str(raw_choice)),
        "intent": canonical_intent(str(raw_choice)),
        "confidence": 0.95,
        "source": "stage_choice_numeric",
        "matched_phrase": digit_tokens[0],
        "route": _safe_name(route, str(route)) if route else None,
    }


# A range read back the way the bot listed it: "31 से 50", "18 to 30".
_NUMERIC_RANGE_READ_BACK_RE = re.compile(
    r"^(\d+)\s*(?:to|se|से|-|–)\s*(\d+)$"
)


def _numeric_range_read_back(
    choices: Dict[str, Any], normalized_text: str
) -> Optional[Dict[str, Any]]:
    """A stated range picks the single option that declares that range.

    Banks hold the age buckets romanized ("31 se 50") while STT writes
    the caller's read-back in Devanagari ("31 से 50"), and nothing folds
    one script onto the other, so the commonest form of the answer
    matched no phrase. Worse, as a verbatim slice of the bot's own
    question it was then discarded by the live echo filter and the
    caller heard a presence check instead (production logs, 2026-10-17).
    The ranges come from the campaign's own phrases, as for a bare
    number above, so any numeric menu benefits.
    """

    if not isinstance(choices, dict) or not choices:
        return None
    tokens = [
        t for t in clean_text(normalized_text).split()
        if t not in _NUMERIC_REPLY_FILLERS
    ]
    m = _NUMERIC_RANGE_READ_BACK_RE.match(" ".join(tokens))
    if not m:
        return None
    lo, hi = int(m.group(1)), int(m.group(2))
    hits = [
        raw_choice
        for raw_choice, (kind, a, b) in _choice_numeric_ranges(choices).items()
        if kind == "between" and a == lo and b == hi
    ]
    if len(hits) != 1:
        return None
    raw_choice = hits[0]
    raw_def = choices.get(raw_choice)
    route = None
    if isinstance(raw_def, dict):
        route = raw_def.get("next") or raw_def.get("route")
    return {
        "choice": _safe_name(raw_choice, str(raw_choice)),
        "intent": canonical_intent(str(raw_choice)),
        "confidence": 0.95,
        "source": "stage_choice_numeric_read_back",
        "matched_phrase": m.group(0),
        "route": _safe_name(route, str(route)) if route else None,
    }


# Direction is the whole point. Preposed ना ("ना मायावती") rejects the name
# it precedes; postposed ना is a tag particle ("सुन लीजिए ना") and must not
# veto. Postposed नहीं ("अखिलेश नहीं") rejects the name it follows; preposed
# नहीं usually closes the previous clause ("मायावती नहीं, अखिलेश") and is
# left alone so corrections still record.
# "न" rejects what follows exactly like "ना" ("न अच्छा न बुरा"), and is never
# the discourse-opening "नहीं," that the first-clause exemption is for.
_PRE_NEGATORS = frozenset({"ना", "न", "na", "not", "no"})
_POST_NEGATORS = frozenset({"नहीं", "नही", "nahi", "nahin"})


def _choice_is_negated(
    normalized_text: str, matched_phrases: List[str]
) -> bool:
    """Whether every mention of this bucket in the reply is negated.

    Judged on the longest located spans, because a bucket often matches
    both "अखिलेश यादव" and the bare "अखिलेश" on the same words: in
    "अखिलेश यादव नहीं" the short phrase's right-hand neighbour is "यादव",
    which would hide the नहीं that plainly rejects the full name. A span
    contained inside a longer span of the same bucket is the same mention,
    so only the maximal spans are consulted. Phrases that cannot be located
    (fuzzy matches) do not veto: this guard only speaks where it can see
    the negator.
    """

    tokens = clean_text(normalized_text).split()
    if not tokens:
        return False

    spans: List[Tuple[int, int]] = []
    for phrase in matched_phrases:
        ptoks = clean_text(normalize_short_confirmation(phrase)).split()
        width = len(ptoks)
        if not width:
            continue
        spans.extend(
            (i, i + width)
            for i in range(len(tokens) - width + 1)
            if tokens[i:i + width] == ptoks
        )
    if not spans:
        return False

    maximal = [
        (start, end)
        for start, end in spans
        if not any(
            (o_start <= start and end <= o_end)
            and (o_start, o_end) != (start, end)
            for o_start, o_end in spans
        )
    ]
    for start, end in maximal:
        before = tokens[start - 1] if start > 0 else ""
        after = tokens[end] if end < len(tokens) else ""
        if before not in _PRE_NEGATORS and after not in _POST_NEGATORS:
            return False
    return True


_CLAUSE_SPLIT_RE = re.compile(r"[,;।.!?？|]+")

# Negators that operate at clause level, wherever they sit in the clause:
# English negation attaches to the verb ("I never WENT to the district
# officer"), so adjacency to the option phrase proves nothing there.
_CLAUSE_NEGATORS = (
    _PRE_NEGATORS
    | _POST_NEGATORS
    | frozenset({
        "never", "didnt", "dont", "didn't", "don't", "मत", "mat",
    })
)


def _negated_in_clause(raw_text: str, phrase: str) -> bool:
    """Whether every clause that names this phrase also negates it.

    The relaxed and elaboration tiers used to refuse any reply containing
    a negator anywhere. On LOCAL-882da99f79d6 (2026-09-09) that threw away
    "सबसे ज्यादा था कानून व्यवस्था यहां का गड़बड़ है। ... कोई काम हो नहीं
    रहा है।" -- the option named in the first clause, a नहीं two clauses
    later complaining about the courts -- and "नहीं, बेहतर है। पहले से तो
    बेहतर है।", where the leading नहीं answers the previous bot line, not
    the option. Both callers were recorded as no_answer.

    A negator's reach is its own clause: "पोर्टल पर नहीं किया था, जन सेवा
    केंद्र गया था" negates the portal and affirms the केंद्र. One
    exemption: a नहीं-family negator that opens the whole reply is
    discourse ("नहीं, बेहतर है" -- "no [on the contrary], it's better");
    ना/no/not open a rejection of what follows ("ना मायावती...") and are
    never exempt. Clauses are split on the RAW text, because clean_text
    strips the punctuation the boundaries live in; with no punctuation the
    whole reply is one clause and the guard stays as strict as before.
    """

    ptoks = clean_text(normalize_short_confirmation(phrase)).split()
    width = len(ptoks)
    if not width:
        return False
    clauses = [
        c for c in _CLAUSE_SPLIT_RE.split(str(raw_text or "")) if c.strip()
    ]
    if not clauses:
        return False
    named = False
    for index, clause in enumerate(clauses):
        ctoks = clean_text(normalize_short_confirmation(clause)).split()
        if not any(
            ctoks[i:i + width] == ptoks
            for i in range(len(ctoks) - width + 1)
        ):
            continue
        named = True
        negators = [
            pos for pos, tok in enumerate(ctoks)
            if tok in _CLAUSE_NEGATORS
        ]
        if index == 0:
            negators = [
                pos for pos in negators
                if not (pos == 0 and ctoks[pos] in _POST_NEGATORS)
            ]
        if not negators:
            # Affirmed in at least one clause: the mention stands.
            return False
    return named


# A "which problem" question whose option is named only to say it is fine.
# On LOCAL-959734fb0038 (2026-10-16) "कानून व्यवस्था तो ठीक है, मैडम। बिजली
# भी सही है। महंगाई तो ... बढ़ेगा ही" recorded kanoon_vyavastha: the caller
# dismissed two options and named the third. Dismissal is only meaningful
# where the options are problems -- "बीजेपी ठीक है" at a party question is
# praise -- so the stage must ask about a मुद्दा/समस्या/problem.
_PROBLEM_QUESTION_MARKERS = (
    "मुद्दा", "समस्या", "परेशानी", "दिक्कत", "problem", "issue",
    "mudda", "samasya", "pareshani",
)
_NEGATOR_AHEAD = r"(?!\s+(?:नहीं|नही|ना|nahi|nahin|na)(?:\s|$))"
_DISMISSAL_RE = re.compile(
    r"(?:^|\s)(?:ठीक(?:-ठाक)?|ठीक\s+ठाक|सही|अच्छ[ाीे]|बढ़िया|बढिया|"
    r"theek|thik|sahi|accha|achha|badhiya)"
    r"(?:\s+(?:ही|तो|भी|hi|to|bhi))?" + _NEGATOR_AHEAD
    + r"(?:\s+(?:है|हैं|हे|hai|hain))?" + _NEGATOR_AHEAD + r"(?=\s|$)"
    r"|(?:कोई\s+)?(?:दिक्कत|समस्या|परेशानी|dikkat|samasya)\s+(?:नहीं|nahi)"
)
# The verdict must sit next to the option: "सड़क तो ठीक है" dismisses the
# roads; a "ठीक है" five clauses later is about something else.
_DISMISSAL_REACH_TOKENS = 4


def stage_asks_for_problem(stage_def: Dict[str, Any]) -> bool:
    if not isinstance(stage_def, dict):
        return False
    blob = json.dumps(
        {k: v for k, v in stage_def.items() if k != "choices"},
        ensure_ascii=False,
    ).lower()
    return any(marker in blob for marker in _PROBLEM_QUESTION_MARKERS)


def dismissed_problem_options(
    stage_def: Dict[str, Any], text: str
) -> Set[str]:
    """Option keys the caller named only to say they are fine."""

    if not stage_asks_for_problem(stage_def):
        return set()
    choices = stage_def.get("choices") or {}
    if not isinstance(choices, dict):
        return set()
    clauses = [
        c for c in _CLAUSE_SPLIT_RE.split(str(text or "")) if c.strip()
    ]
    if not clauses:
        return set()
    dismissed: Set[str] = set()
    for raw_choice, raw_def in choices.items():
        if canonical_intent(str(raw_choice)) in _NON_MENU_INTENTS:
            continue
        phrase_tokens = []
        for phrase in _normalize_choice_phrases(raw_def):
            ptoks = clean_text(normalize_short_confirmation(phrase)).split()
            if not ptoks or (
                len(ptoks) == 1 and ptoks[0] in _FUNCTION_WORD_TOKENS
            ):
                continue
            phrase_tokens.append(ptoks)
        named_anywhere = False
        affirmed = False
        for clause in clauses:
            ctoks = clean_text(normalize_short_confirmation(clause)).split()
            hit_end = -1
            for ptoks in phrase_tokens:
                width = len(ptoks)
                for i in range(len(ctoks) - width + 1):
                    if ctoks[i:i + width] == ptoks:
                        hit_end = max(hit_end, i + width)
                        break
            if hit_end < 0:
                continue
            named_anywhere = True
            tail = " ".join(ctoks[hit_end:])
            verdict = _DISMISSAL_RE.search(tail)
            if (
                verdict is None
                or tail[:verdict.start()].count(" ")
                >= _DISMISSAL_REACH_TOKENS
            ):
                affirmed = True
                break
        if named_anywhere and not affirmed:
            dismissed.add(str(raw_choice))
    return dismissed


# The last rung of local matching: one VOWEL of tolerance. Every layer above
# requires the bank's tokens verbatim, and Hindi morphology plus STT make
# one-character deviations the single most common near-miss. On
# LOCAL-d37a01c8285c (2026-09-12) Lalit said "मैं थोड़ा संतुष्ट हूं" against
# a bank that stores "थोड़े संतुष्ट": no layer matched, the presence-check
# handler claimed the turn instead, and the answer sitting in the sentence
# was discarded. थोड़ा/थोड़े, अच्छा/अच्छी, बिलकुल/बिल्कुल -- gender, number
# and conjunct spelling all live in the final code point.
#
# Tolerance is dangerous in exactly one way -- capturing the wrong option --
# so every rule here trades recall for that guarantee:
#   - the single edit may only touch vowel-class characters. Consonants are
#     the skeleton of a word: "पैसा लिया" (took money) is one consonant from
#     "पैसा दिया" (gave money) and records the OPPOSITE direction, कहना is
#     one from करना, and in transliteration teen (3) is one from tees (30).
#     Matras, halant and anusvara are where morphology and STT actually
#     wobble (थोड़ा/थोड़े, बिलकुल/बिल्कुल, हूं/हू); those are forgiven, the
#     skeleton never is. "it was eazy" (z/s) is deliberately sacrificed to
#     the model rather than open the consonant door;
#   - a fuzzy pair may not differ by a leading अ/a: संतुष्ट is one edit
#     from असंतुष्ट and means its opposite. That is the only privative the
#     edit distance can reach -- un-/ना-/बे- are two code points or more;
#   - digits are never fuzzy (50 is not 500), short tokens are never fuzzy
#     (हां is one edit from ना);
#   - a question, a hedge, advice, refusal, negation or contrast anywhere
#     stands the whole layer down. The block list is COMPOSED from the
#     shared negation/contrast sets rather than hand-rolled: the first cut
#     forgot "never" and captured "I never went to the district officer at
#     all" as district_officer, an English scar those sets had already
#     learned. Refusal framing ("जाने से मना कर दिया") names an option
#     precisely because it was NOT chosen;
#   - affirm/negate buckets are never fuzzy-matched. "जी हां" is made
#     entirely of discourse tokens, and bag-matching it promoted the
#     mid-sentence "हां जी" of "देखिए जी, सच बताऊं तो हां जी बस इतना ही
#     कहना था" to a greeting-stage yes. Polarity belongs to
#     is_leading_affirmation and friends, which carry the turn-around
#     guards this layer cannot (the same exclusion
#     _answer_with_elaboration makes);
#   - a multi-token phrase must appear as a contiguous in-order window of a
#     reply no longer than the relaxed tier's ten tokens. Bag coverage let
#     "it was easy" -- one content word wearing two function words -- win
#     "well let me think about the whole process and tell you if it was
#     easy", and scattered tokens ("संतुष्ट लोग थोड़ा कम बोलते यहां") are a
#     sentence about the option, not the option;
#   - the winner must be unique across every bucket. Two kinds of near-miss
#     count against uniqueness without being able to win: a Rule A phrase
#     bag-covered without a window ("थोड़ा बहुत संतुष्ट" covers both थोड़े
#     and बहुत), and any bucket owning a phrase token equal-or-fuzzy to the
#     reply token a Rule B hit was built on ("haathi ko vote diya tha" is
#     one vowel from congress's haath and exactly BSP's elephant -- the
#     rightful owner vetoes the near-miss).
_FUZZY_MIN_TOKEN_CPS = 4

# Words that are conversation lubricant before they are answers. A bare
# "अच्छा।" is acknowledgement, not the अच्छी option of a menu.
_FUZZY_DISCOURSE_TOKENS = frozenset({
    "अच्छा", "अच्छे", "accha", "achha", "acha", "ठीक", "theek", "thik",
    "ok", "okay", "हां", "हाँ", "haan", "han", "जी", "ji", "है", "hai",
    "हूं", "हूँ", "hoon", "hun", "तो", "to", "बस", "bas", "अरे", "are",
    "arey", "यार", "yaar", "भाई", "bhai", "मैं", "main", "मेरा", "mera",
    "मेरी", "meri", "और", "aur", "बताओ", "बताइए", "batao", "bataiye",
    "बोलो", "बोलिए", "bolo", "boliye", "sir", "सर", "madam", "मैडम",
    "मेम", "mem", "ha", "साल", "sal", "saal",
})

# Any of these anywhere in the reply and this layer refuses to guess:
# negation flips meaning, contrast reverses it at a distance, and deontic
# or hedging words describe what might or should happen, not what did.
# Composed from the shared sets so a scar recorded there protects this rung
# automatically -- a hand-rolled copy is how "never" was missed.
_FUZZY_BLOCK_TOKENS = (
    frozenset(_NEGATION_TOKENS)
    | frozenset(_CONTRAST_MARKERS)
    | frozenset(_CLAUSE_NEGATORS)
    | frozenset({
        # Variants the shared sets lack.
        "न", "nhi",
        # Contrast. पर is also the postposition "on", and blocking it costs
        # recall on "पोर्टल पर ..." replies -- accepted: a false stand-down
        # is one Gemini hop, a false accept is wrong survey data, and the
        # strict tiers own the postposition reading.
        "पर", "par", "परंतु", "किंतु",
        # Privation: "जिला अधिकारी के पास गए बिना ही काम हो गया" names the
        # officer while saying he was never visited.
        "बिना", "bina", "without",
        # English contracted negation. clean_text preserves apostrophes,
        # so both spellings arrive.
        "wont", "won't", "cant", "can't", "couldnt", "couldn't",
        "wasnt", "wasn't", "isnt", "isn't", "doesnt", "doesn't",
        "neither", "nor",
        # Deontic and hedging: "जिला अधिकारी के पास जाना चाहिए" is advice
        # about what SHOULD happen, "शायद थोड़ा संतुष्ट" commits to nothing.
        "चाहिए", "chahiye", "should",
        "शायद", "shayad", "maybe", "perhaps",
        # Refusal: "जिले अधिकारी के पास जाने से मना कर दिया" (they REFUSED
        # to let me go) was fuzzy-captured as district_officer through the
        # जिला->जिले vowel wobble -- refusal framing means the named option
        # was NOT chosen. मना is also a verb stem ("मनाया"), but as a
        # standalone token it is overwhelmingly the refusal word; the
        # recall cost is accepted.
        "मना", "mana", "इनकार", "इन्कार", "inkaar", "inkar",
        "refuse", "refused",
        # Deliberation announced is an answer deferred: "well let me THINK
        # about the whole process and tell you if it was easy",
        # "जाने की सोच रहा हूं".
        "think", "सोचना", "sochna", "सोचूंगा", "सोचूंगी", "सोच", "soch",
    })
)

# Wh-forms STT actually emits that _QUESTION_WORDS lacks: it knows only the
# chandrabindu कहाँ and no Latin kahan at all. Kept local to this layer --
# widening the shared set changes every tier's question behaviour and needs
# its own review. "kaha" stays out: it is कहा ("said") far more often than
# कहाँ ("where").
_FUZZY_QUESTION_TOKENS = frozenset({
    "कहां", "kahan", "किसे", "kise", "kyon",
})

# Grammar and lubricant cannot carry an answer on their own; the same
# judgment the keyword tier makes with _FUNCTION_WORD_TOKENS.
_FUZZY_NONCONTENT_TOKENS = (
    frozenset(_FUZZY_DISCOURSE_TOKENS) | frozenset(_FUNCTION_WORD_TOKENS)
)


def _within_one_edit(a: str, b: str) -> bool:
    """Levenshtein distance 0 or 1, without building the matrix."""

    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = 0
    # Walk the common prefix.
    while i < la and a[i] == b[i]:
        i += 1
    if la == lb:
        # One substitution: the tails after it must agree.
        return a[i + 1:] == b[i + 1:]
    # One insertion into the shorter string.
    return a[i:] == b[i + 1:]


def _one_edit_chars(a: str, b: str) -> Optional[Tuple[str, str]]:
    """The characters the single edit touches, or None beyond one edit.

    _within_one_edit answers whether; this answers WHAT moved, so the
    caller can judge the edit itself: ("ा", "े") for a substitution,
    ("", "्") for an insertion or deletion. Equal strings return ("", "").
    """

    if a == b:
        return ("", "")
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return None
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    if la == lb:
        if a[i + 1:] != b[i + 1:]:
            return None
        return (a[i], b[i])
    if a[i:] != b[i + 1:]:
        return None
    return ("", b[i])


def _is_fuzzy_vowel_char(ch: str) -> bool:
    """Whether one character belongs to the class the single edit may touch.

    Devanagari: the dependent vowel signs (U+093E-U+094C), the virama
    (U+094D) whose loss turns बिल्कुल into बिलकुल, the nukta (U+093C),
    chandrabindu/anusvara/visarga (U+0901-U+0903), the independent vowels
    (U+0904-U+0914) and candra A (U+0972). Latin: aeiou. Everything else is
    the consonant skeleton of the word and may not move: द/ल is the whole
    difference between पैसा दिया and पैसा लिया.
    """

    if len(ch) != 1:
        return False
    if ch in "aeiou":
        return True
    cp = ord(ch)
    return (
        0x0901 <= cp <= 0x0903
        or cp == 0x093C
        or 0x093E <= cp <= 0x094D
        or 0x0904 <= cp <= 0x0914
        or cp == 0x0972
    )


def _fuzzy_token_eq(reply_token: str, phrase_token: str) -> bool:
    if reply_token == phrase_token:
        return True
    if reply_token.isdigit() or phrase_token.isdigit():
        return False
    if min(len(reply_token), len(phrase_token)) < _FUZZY_MIN_TOKEN_CPS:
        return False
    # The privative prefix: असंतुष्ट is NOT one edit away from संतुष्ट in
    # meaning, whatever the code points say. Checked before the vowel rule
    # because अ is itself an independent vowel and would pass it.
    longer, shorter = (
        (reply_token, phrase_token)
        if len(reply_token) > len(phrase_token)
        else (phrase_token, reply_token)
    )
    if longer in (f"अ{shorter}", f"a{shorter}"):
        return False
    edit = _one_edit_chars(reply_token, phrase_token)
    if edit is None:
        return False
    changed_a, changed_b = edit
    if changed_a and changed_b:
        # Substitution: both sides must be vowel-class. थोड़ा/थोड़े (ा/े)
        # passes; दिया/लिया (द/ल), कहना/करना (ह/र) and teen/tees (n/s) are
        # different words that happen to rhyme in code points.
        return (
            _is_fuzzy_vowel_char(changed_a)
            and _is_fuzzy_vowel_char(changed_b)
        )
    # Insertion or deletion: the character that appeared or vanished must
    # be vowel-class (बिल्कुल's halant, खराबे's tail matra, हूं's anusvara).
    return _is_fuzzy_vowel_char(changed_a or changed_b)


def _fuzzy_content_token(token: str) -> bool:
    """A token that could carry an answer on its own.

    Function words and discourse lubricant cannot: "it was easy" is one
    content word wearing two function words, and giving coverage credit for
    'it' and 'was' is how a fifteen-token deliberation was captured as
    easy. Short Latin fragments (it, ok, csc) appear in passing -- the same
    ASCII-under-four rule detect_named_options applies to single-word
    bucket ownership -- while digits stay content: a number is informative
    and _fuzzy_token_eq already refuses to fuzz it.
    """

    if token in _FUZZY_NONCONTENT_TOKENS:
        return False
    if len(token) < 2:
        return False
    if token.isascii() and len(token) < 4 and not token.isdigit():
        return False
    return True


def _fuzzy_choice_match(
    choices: Dict[str, Any], normalized_text: str
) -> Optional[Dict[str, Any]]:
    """A near-miss of exactly one option, one vowel of tolerance."""

    if not isinstance(choices, dict) or not choices:
        return None
    # A question is the caller asking, not answering. Every other tier
    # refuses questions and this rung must too: "जिला अधिकारी के पास जाना
    # चाहिए क्या" arrived WITHOUT the trailing "?" the detect_stage_choice
    # guard needs, and only the wh-word says what it was. Aux-led English
    # questions ("Have you gone to the district officer") carry no wh-word
    # at all -- the same first-token guard the relaxed tier uses.
    if is_question_utterance(normalized_text):
        return None
    raw = clean_text(normalized_text).split()
    if not raw:
        return None
    if raw[0] in _AUX_QUESTION_LEADS:
        return None
    if _FUZZY_QUESTION_TOKENS & set(raw):
        return None
    if any(t in _FUZZY_BLOCK_TOKENS for t in raw):
        return None

    # Repetition is emphasis, not new information ("खराबे खराबे!"), so the
    # dedupe feeds Rule B's counting only. Rule A windows run on the RAW
    # order: deduping first would delete the repeated थोड़ा of "थोड़ा मैं
    # थोड़ा संतुष्ट" and destroy the adjacency the window needs.
    reply = list(dict.fromkeys(raw))
    content = [t for t in reply if _fuzzy_content_token(t)]

    hits: Dict[Any, str] = {}
    contenders: Set[Any] = set()
    # The reply tokens Rule B hits were built on, kept for the ownership
    # sweep below: a token that fuzzy-named one bucket may be ANOTHER
    # bucket's vocabulary verbatim.
    rule_b_hit_tokens: Set[str] = set()
    for raw_choice, raw_def in choices.items():
        # Yes/no is never fuzzy-matched (see the doctrine comment above):
        # polarity belongs to the layers with turn-around guards.
        if canonical_intent(
            _safe_name(raw_choice, str(raw_choice))
        ) in {"affirm", "negate"}:
            continue
        for phrase in _normalize_choice_phrases(raw_def):
            ptoks = clean_text(
                normalize_short_confirmation(str(phrase))
            ).split()
            if not ptoks:
                continue
            if len(ptoks) >= 2:
                # Rule A: the full phrase as a contiguous in-order window
                # of a short reply -- "थोड़े संतुष्ट" inside "आज मैं लाइन
                # पे हूं, मैं थोड़ा संतुष्ट हूं". The ten-token budget is
                # the relaxed tier's own: long deliberations belong to the
                # grounded path.
                if len(raw) > _RELAXED_MATCH_MAX_TOKENS:
                    continue
                if not any(_fuzzy_content_token(pt) for pt in ptoks):
                    continue
                width = len(ptoks)
                if any(
                    all(
                        _fuzzy_token_eq(raw[i + j], ptoks[j])
                        for j in range(width)
                    )
                    for i in range(len(raw) - width + 1)
                ):
                    hits.setdefault(raw_choice, str(phrase))
                    break
                # Covered as a bag but not as a window is not a match --
                # but it IS evidence the reply brushes this bucket, so it
                # counts against uniqueness below. "थोड़ा बहुत संतुष्ट"
                # windows बहुत संतुष्ट and bag-covers थोड़े संतुष्ट: two
                # buckets touched, nothing returned.
                if all(
                    any(_fuzzy_token_eq(rt, pt) for rt in reply)
                    for pt in ptoks
                ):
                    contenders.add(raw_choice)
            else:
                # Rule B: a single content-bearing token claims only a
                # short reply, and a discourse or function word never
                # claims anything: "अच्छा बताओ" (just "okay, go on") must
                # not become अच्छी. The raw cap closes the padding hole
                # where eleven filler words shrank to one content token
                # and "अच्छा ठीक है जी हां तो बस यार भाई सर संतुष्ट"
                # became an answer. Residual risk, accepted: a vowel-only
                # edit can still cross into a DIFFERENT word -- the
                # derivation संतुष्टि ("बात संतुष्टि की है") passes the
                # vowel rule exactly as the inflection खराबे does, and so
                # do lemma pairs like सुना/सूना or जाना/जीना. Edit distance
                # cannot tell morphology from meaning; the standing
                # defense is that inflection pairs spread across MULTIPLE
                # buckets, where the contender machinery (including the
                # ownership sweep below) vetoes, and what slips through is
                # rare in answers -- the old behaviour, Gemini, guesses
                # too.
                pt = ptoks[0]
                if not _fuzzy_content_token(pt):
                    continue
                if len(raw) > _RELAXED_MATCH_MAX_TOKENS:
                    continue
                if len(content) > _STAGE_CHOICE_SINGLE_WORD_MAX_TOKENS:
                    continue
                matched_ct = next(
                    (ct for ct in content if _fuzzy_token_eq(ct, pt)),
                    None,
                )
                if matched_ct is not None:
                    hits.setdefault(raw_choice, str(phrase))
                    rule_b_hit_tokens.add(matched_ct)
                    break

    # Rule B ownership sweep: the reply token a fuzzy hit was built on may
    # be another bucket's word verbatim (or one vowel from it). On the real
    # stage_past_vote, "haathi ko vote diya tha" is BSP's elephant, exactly
    # -- but Latin haathi is one vowel insertion from congress's haath, and
    # when BSP's own multi-token phrases fail both window and bag, congress
    # stood alone and a BSP vote was recorded as congress. हाथ/हाथी is
    # floor-protected at 3 code points; the transliteration is not. Any
    # bucket owning a phrase token equal-or-fuzzy to the hit token counts
    # against uniqueness: the other owner may veto, never win.
    if rule_b_hit_tokens:
        for raw_choice, raw_def in choices.items():
            if raw_choice in hits or raw_choice in contenders:
                continue
            if canonical_intent(
                _safe_name(raw_choice, str(raw_choice))
            ) in {"affirm", "negate"}:
                continue
            claimed = False
            for phrase in _normalize_choice_phrases(raw_def):
                ptoks = clean_text(
                    normalize_short_confirmation(str(phrase))
                ).split()
                if any(
                    _fuzzy_token_eq(hit_token, ptok)
                    for hit_token in rule_b_hit_tokens
                    for ptok in ptoks
                ):
                    claimed = True
                    break
            if claimed:
                contenders.add(raw_choice)

    involved = set(hits) | contenders
    if len(involved) != 1 or not hits:
        return None
    raw_choice, phrase = next(iter(hits.items()))
    raw_def = choices.get(raw_choice)
    route = None
    if isinstance(raw_def, dict):
        route = raw_def.get("next") or raw_def.get("route")
    return {
        "choice": _safe_name(raw_choice, str(raw_choice)),
        "intent": canonical_intent(str(raw_choice)),
        "confidence": 0.85,
        "source": "stage_choice_fuzzy",
        "matched_phrase": phrase,
        "route": _safe_name(route, str(route)) if route else None,
    }


_PARTIAL_NEGATION_TOKENS = frozenset({
    "पूरे", "पूरी", "पूरा", "पूर्ण", "ज्यादा", "ज़्यादा", "बहुत", "इतना",
    "इतने", "इतनी", "उतना", "उतने", "खास", "ख़ास", "fully", "very", "that",
})


def _negation_as_antonym(choices: Dict[str, Any], normalized_text: str) -> str:
    """"नहीं संतुष्ट हैं" rewritten as "असंतुष्ट हैं" when an option has it.

    A plain negated word is its अ-antonym. LOCAL-a35cf0f3ca18 (2026-10-10)
    said "नहीं संतुष्ट हैं" to the satisfaction scale and was stored as no
    answer. "पूरे संतुष्ट नहीं" (not FULLY satisfied) is a partial negation,
    not बिल्कुल असंतुष्ट, and is left alone.
    """

    tokens = normalized_text.split()
    if _PARTIAL_NEGATION_TOKENS & set(tokens):
        return ""
    option_tokens = {
        token
        for raw_def in choices.values()
        for phrase in _normalize_choice_phrases(raw_def)
        for token in clean_text(normalize_short_confirmation(phrase)).split()
    }
    for i, token in enumerate(tokens):
        if token not in _NEGATION_TOKENS:
            continue
        for j in (i + 1, i - 1):
            if 0 <= j < len(tokens) and f"अ{tokens[j]}" in option_tokens:
                rewritten = list(tokens)
                rewritten[j] = f"अ{tokens[j]}"
                del rewritten[i]
                return " ".join(rewritten)
    return ""


_SAID_SO_TAIL_TOKENS = frozenset({"बोला", "बोले", "कहा", "तो", "ना", "न"})


def option_read_back(
    stage_def: Dict[str, Any], text: str, bot_text: str,
) -> Optional[Dict[str, Any]]:
    """The reply is, word for word, an option the bot just read out.

    STT ends a repeated option with "?" when the caller's pitch rises, and
    the question veto in detect_stage_choice then refuses it. On
    LOCAL-ec676127ba21 (2026-10-10) "किसी और को?" and "किसी और को बोला तो?"
    to "...कांग्रेस, या किसी और को?" were refused four times, and Lalit was
    asked whether he was still on the line.
    """

    words = clean_text(normalize_short_confirmation(text)).split()
    while words and (
        words[-1] in _TRAILING_VOCATIVES or words[-1] in _SAID_SO_TAIL_TOKENS
    ):
        words.pop()
    if not words:
        return None
    spoken = clean_text(normalize_short_confirmation(bot_text)).split()
    width = len(words)
    if not any(
        spoken[index:index + width] == words
        for index in range(len(spoken) - width + 1)
    ):
        return None
    return _exact_option_echo(stage_def.get("choices") or {}, " ".join(words))


_OFFER_CONFIRM_FILLER = frozenset({"आप", "है", "हैं"})
_OFFER_CONFIRM_YES = frozenset({"जी", "सही", "बिल्कुल", "ji", "sahi", "bilkul"})


def confirms_offer(text: str) -> bool:
    """A yes, give or take address words: "हां जी सर आप!" to "माफ़ कीजिए, खराब?"."""

    if is_go_on_request(text):
        return False
    words = clean_text(text).split()
    if not words or len(words) > 5:
        return False
    yes_seen = False
    for word in words:
        if (
            word in _OFFER_CONFIRM_YES
            or detect_common_intent(word).get("intent") == "affirm"
        ):
            yes_seen = True
            continue
        if word in _TRAILING_VOCATIVES or word in _OFFER_CONFIRM_FILLER:
            continue
        return False
    return yes_seen


def reply_speaks_to_the_question(stage_def: Dict[str, Any], text: str) -> bool:
    """A yes, a no, "ठीक", or a word of an option's short name."""

    words = clean_text(normalize_short_confirmation(text)).split()
    names = set()
    for raw_def in (stage_def.get("choices") or {}).values():
        for phrase in _normalize_choice_phrases(raw_def):
            phrase_tokens = clean_text(normalize_short_confirmation(phrase)).split()
            if len(phrase_tokens) <= 2:
                names.update(phrase_tokens)
    for word in words:
        if word in _FUNCTION_WORD_TOKENS:
            continue
        if word in names or word == "ठीक":
            return True
        if detect_common_intent(word).get("intent") in {"affirm", "negate"}:
            return True
    return False


# Imperatives aimed at a third person in the room. A caller telling the
# surveyor something says "बताइए"/"पूछिए"; "सोनू से कह दो", "कम करो", "चुप
# करो" are said to someone else. High precision over recall: anything not
# matched here still reaches the model's NOISE_NOT_ADDRESSED judgement.
# (?:^|\s) / (?=\s|$) rather than \b: Python's \b treats Devanagari vowel
# signs as non-word characters, so \b never matches after "करो".
_SIDE_TALK_PATTERNS = tuple(
    re.compile(r"(?:^|\s)" + pattern + r"(?=\s|$)")
    for pattern in (
        # "सोनू से कह दो", "उसको बोल दो" (को may be fused to the pronoun)
        r"(?:से|\S*को)\s+(?:कह|बोल|बता|पूछ)\s*(?:दो|दे|देना|दीजिए|दिया|दूँ|दूं)",
        # No "बंद करो": "कॉल बंद करो" is said to the surveyor.
        r"कम\s+(?:करो|कर\s+दो|कर\s+दे|कर)",
        r"चुप\s+(?:करो|रहो|हो\s+जा|कर|हो)",
        r"ले\s+(?:आओ|आ|जाओ|जा)",
        r"रख\s+(?:दो|दे)",
        r"उठा\s+(?:लो|ले)",
        r"बैठ\s+(?:जा|जाओ)",
    )
)
_SIDE_TALK_ADDRESS_TOKENS = frozenset({
    "मैडम", "मैम", "madam", "maam", "sir", "आवाज़", "आवाज", "volume",
})


def looks_like_side_talk(stage_def: Dict[str, Any], text: str) -> bool:
    """The caller is talking to someone in the room, not to the surveyor.

    On LOCAL-4b8e8d3a7e8d (2026-10-16) "सोनू से कह दो, खराब हो गया है।
    नहीं, गलत है।" was answered with "समझ नहीं पाई, फिर बताइए" and "अरे,
    बहुत जाती है, कम करो" earned an invented line about the survey being
    free; the caller hung up. True only when a third-person imperative is
    present, nothing addresses the surveyor, no menu option is named and
    the reply is not a question.
    """

    raw = str(text or "").strip()
    if not raw or raw.endswith(("?", "？")):
        return False
    cleaned = clean_text(normalize_short_confirmation(raw))
    tokens = set(cleaned.split())
    if tokens & _SIDE_TALK_ADDRESS_TOKENS:
        return False
    if not any(pattern.search(cleaned) for pattern in _SIDE_TALK_PATTERNS):
        return False
    if is_question_utterance(cleaned):
        return False
    # Menu option names veto; yes/no buckets do not. A bare yes or no
    # matched the stage before this ran, so a "नहीं" buried in "सोनू से
    # कह दो ... नहीं, गलत है" is part of the room talk.
    names = set()
    for raw_choice, raw_def in (stage_def.get("choices") or {}).items():
        if canonical_intent(str(raw_choice)) in {"affirm", "negate"}:
            continue
        for phrase in _normalize_choice_phrases(raw_def):
            phrase_tokens = clean_text(
                normalize_short_confirmation(phrase)
            ).split()
            if len(phrase_tokens) <= 2:
                names.update(
                    token for token in phrase_tokens
                    if token not in _FUNCTION_WORD_TOKENS
                )
    return not (tokens & names)


_SIDE_TALK_RESUME_LINES = {
    "hi-IN": "जी, मैं लाइन पर हूँ। जब आप तैयार हों, बताइए।",
    "te-IN": "సరే, నేను లైన్‌లోనే ఉన్నాను. మీరు సిద్ధమైనప్పుడు చెప్పండి.",
    "en-IN": "I am still on the line. Whenever you are ready.",
}


def side_talk_resume_line(language: Any) -> str:
    requested = normalize_dialogue_language(language)
    return _SIDE_TALK_RESUME_LINES.get(
        requested, _SIDE_TALK_RESUME_LINES["en-IN"]
    )


def options_reask(bot_text: str) -> Optional[str]:
    """"माफ़ कीजिए, <options>?" from a question that lists them after ":"."""

    text = str(bot_text or "").strip()
    if not text.endswith(("?", "？")) or ":" not in text:
        return None
    tail = text.rsplit(":", 1)[1].strip()
    return f"माफ़ कीजिए, {tail}" if tail else None


def offers_only_some_options(reply: str, question: str) -> bool:
    """A short re-ask naming some, not all, of the options the question lists.

    "माफ़ कीजिए, बीजेपी या समाजवादी पार्टी?" against "बीजेपी, समाजवादी
    पार्टी, बीएसपी, या कोई और?" drops two parties.
    """

    text = str(reply or "").strip()
    if ":" not in question or not text.endswith(("?", "？")) or len(text.split()) > 10:
        return False
    tail = question.rsplit(":", 1)[1].strip().rstrip("?？").strip()
    labels = [
        re.sub(r"^या\s+", "", part.strip()).replace("\u093c", "")
        for part in re.split(r",|\s+या\s+", tail)
        if part.strip()
    ]
    named = sum(label in text.replace("\u093c", "") for label in labels if label)
    return 1 <= named < len(labels)


def reply_fits_several_options(stage_def: Dict[str, Any], text: str) -> bool:
    """Every content word of the reply belongs to two or more options.

    "संतोष।" to "बहुत संतुष्ट, थोड़े संतुष्ट, या बिल्कुल असंतुष्ट?" names no
    level, yet the classifier filed it as thode_santusht on
    LOCAL-11ffb9a9eb49 (2026-10-09); the caller had said "बिल्कुल असंतोष".
    """

    choices = stage_def.get("choices") or {}
    if not isinstance(choices, dict):
        return False
    owners: Dict[str, set] = {}
    for raw_choice, raw_def in choices.items():
        for phrase in _normalize_choice_phrases(raw_def):
            phrase_tokens = clean_text(normalize_short_confirmation(phrase)).split()
            # Only short names: "तय" sits in long sentences of two options
            # but names one ("तय है"), and "तय करना" was rightly read as
            # yet-to-decide on LOCAL-a35cf0f3ca18.
            if len(phrase_tokens) > 2:
                continue
            for token in phrase_tokens:
                owners.setdefault(token, set()).add(str(raw_choice))
    content = [
        token
        for token in normalize_short_confirmation(text).split()
        if token not in _FUNCTION_WORD_TOKENS
        and detect_common_intent(token).get("intent") not in {"affirm", "negate"}
    ]
    return bool(content) and all(
        len(owners.get(token, ())) >= 2 for token in content
    )


_NON_SUBSTANTIVE_INTENTS = frozenset({
    "affirm", "negate", "callback", "dont_know", "repeat", "transfer_request",
})


def _names_several_options(matches: List[Dict[str, Any]]) -> bool:
    """Whether the reply names two different options in full.

    "सड़क बेरोजगारी कानून व्यवस्था" to "what is the biggest issue?" was
    filed as kanoon_vyavastha on LOCAL-7b4005403c19 (2026-10-10), and
    "महंगाई और बेरोजगारी" as berozgari, because the longest phrase won.
    The caller did not pick one. Only full phrase hits count: the bare-yes
    fallbacks name no option, and a phrase nested inside another
    ("संतुष्ट" in "बिल्कुल असंतुष्ट") is the same words, not a second
    answer.
    """

    named: Dict[str, set] = {}
    for m in matches:
        if m.get("confidence", 0) < 0.98:
            continue
        if canonical_intent(str(m.get("choice") or "")) in _NON_SUBSTANTIVE_INTENTS:
            continue
        named.setdefault(str(m["choice"]), set()).add(
            clean_text(normalize_short_confirmation(m["matched_phrase"]))
        )
    choices = list(named)
    for i, first in enumerate(choices):
        for second in choices[i + 1:]:
            if all(
                a not in b and b not in a
                for a in named[first] for b in named[second]
            ):
                return True
    return False


def _another_option_named_beside(
    choices: Dict[str, Any], normalized_text: str, winner: Dict[str, Any],
) -> bool:
    """A second option's name outside the winning phrase, not negated.

    The full-phrase check misses "सड़क बेरोजगारी कानून व्यवस्था": only
    "कानून व्यवस्था" fits the strict budget, and the other names are bare
    words. "महंगाई मुद्दा नहीं है, बेरोजगारी है" still answers, because the
    second name is rejected.
    """

    if winner.get("confidence", 0) < 0.98:
        return False
    if canonical_intent(str(winner.get("choice") or "")) in _NON_SUBSTANTIVE_INTENTS:
        return False
    phrase_tokens = set(
        clean_text(normalize_short_confirmation(winner["matched_phrase"])).split()
    )
    rest = [t for t in normalized_text.split() if t not in phrase_tokens]
    for owner, hit in _distinctive_keyword_hits(choices, rest).items():
        if owner == str(winner.get("choice")):
            continue
        if canonical_intent(owner) in _NON_SUBSTANTIVE_INTENTS:
            continue
        if _choice_is_negated(normalized_text, [hit["phrase"]]):
            continue
        return True
    return False


def _reply_contradicts_itself(
    matches: List[Dict[str, Any]],
    normalized_text: str,
) -> bool:
    """Whether a yes/no match is contradicted by the rest of the reply.

    A one-word "haan" is allowed three spare words, which is right for "haan
    ji bilkul" and wrong for "haan, bilkul nahin" -- the same budget that
    lets a yes carry its politeness lets it carry its own retraction. On
    2026-09-09 Lavanya answered "Haan, bilkul nahin" to "are you satisfied?"
    and the survey recorded satisfied. The negate bucket could not defend
    the turn because its vocabulary has "nahi" and she said "nahin", and
    when both buckets do match the winner is decided by phrase length --
    "haan" and "nahi" are both four characters, so the answer came down to
    which bucket was visited first.

    Judged on the engine's own polarity vocabulary rather than the bucket
    banks, so a spelling the bank happens to lack cannot hide a negation.
    Only bare yes/no matches are vetoed: a phrase like "haan samadhan se
    khush hoon" states its own meaning and is not at the mercy of a stray
    token. A contradicted reply is refused rather than reinterpreted -- the
    stage asks once more, which is honest, where guessing the polarity from
    word order is not.
    """

    winner = max(
        matches,
        key=lambda item: len(clean_text(item["matched_phrase"])),
        default=None,
    )
    if winner is None:
        return False

    polarity = {"affirm": _AFFIRM_LEAD_TOKENS, "negate": _NEGATION_TOKENS}
    opposing = {"affirm": "negate", "negate": "affirm"}
    choice = str(winner.get("intent") or winner.get("choice") or "")
    if choice not in polarity:
        return False

    phrase_tokens = set(clean_text(winner.get("matched_phrase", "")).split())
    if len(phrase_tokens) > _POLARITY_VETO_MAX_PHRASE_TOKENS:
        return False

    remainder = set(normalized_text.split()) - phrase_tokens
    return bool(polarity[opposing[choice]] & remainder)


def detect_campaign_faq(config: Dict[str, Any], text: str) -> Optional[Dict[str, Any]]:
    matches: List[Dict[str, Any]] = []

    for key, item in (config.get("faq") or {}).items():
        if not isinstance(item, dict):
            continue

        for keyword in item.get("keywords") or []:
            if has_phrase(text, str(keyword)):
                matches.append({
                    "key": key,
                    "answer": item.get("answer", ""),
                    "item": item,
                    "source": "campaign_faq",
                    "matched_phrase": str(keyword),
                })

    if not matches:
        return None

    return max(matches, key=lambda item: len(clean_text(item["matched_phrase"])))



def _reports_bad_audio(text: str) -> bool:
    """Whether the caller is telling us they cannot hear, not answering us."""

    value = clean_text(text)
    if not value:
        return False
    return any(
        clean_text(phrase) in value for phrase in _CANNOT_HEAR_PHRASES
    )


def opens_with_negation(text: str) -> bool:
    """Whether the reply's first word is a negator.

    Exists for the holding-line choice: "नहीं बात करना है क्या?" ends in a
    question mark, so it counted as a question and the caller heard "अभी
    जानकारी देते हैं" -- a promise of information -- one second before the
    bot classified the reply as not-interested and said goodbye
    (LOCAL-a38eb911ab1a, 2026-09-09). A reply that OPENS with no is a
    refusal being softened into a question, not a request for information,
    so the only honest holding line is the plain one.
    """

    tokens = clean_text(normalize_short_confirmation(text)).split()
    return bool(tokens) and tokens[0] in (_PRE_NEGATORS | _NEGATION_TOKENS)


def looks_like_customer_question(text: str) -> bool:
    """
    Detect questions before using the Gemini intent classifier.

    A customer question requires a grounded answer. It should not
    first call Gemini for classification and then call Gemini again
    for the answer.
    """

    raw_text = str(text or "").strip()
    normalized = clean_text(raw_text)

    if not normalized:
        return False

    if "?" in raw_text:
        return True

    question_markers = (
        "what",
        "why",
        "how",
        "when",
        "where",
        "who",
        "which",
        "can i",
        "could you",
        "would you",
        "tell me",
        "explain",
        "meaning",
        "matlab",
        "kya",
        "kyun",
        "kyon",
        "kaise",
        "kab",
        "kahan",
        "kitna",
        "क्या",
        "क्यों",
        "कैसे",
        "कब",
        "कहाँ",
        "कितना",
        # Spellings of the words above that the recognizer actually returns.
        # "कहाँ" was listed but "कहां" -- the anusvara form, which is what
        # comes back more often -- was not, and neither was the plural
        # "कितने", so those questions were only caught when the recognizer
        # also supplied a question mark.
        "कहां",
        "कितने",
        "कितनी",
        # "who" and "which" are covered in English but had no Devanagari
        # counterpart: "यह कॉल किस बारे में है" carried no marker at all.
        "कौन",
        "किस",
        "kaun",
        "kitne",
    )

    if any(
        has_phrase(normalized, marker)
        for marker in question_markers
    ):
        return True

    return _demands_an_answer(normalized)


# Words for asking and answering, and for addressing the bot. A caller who
# demands an answer is asking a question even with no question word and no
# question mark, but only when the demand is aimed at us: "हमें कोई जवाब नहीं
# मिला" is a complaint about the department and a legitimate survey answer,
# while "आपसे पूछ रहे हैं" is a question we owe a reply to. Requiring both
# halves is what keeps the first out and lets the second in.
_ANSWER_DEMAND_MARKERS = (
    "पूछ रहे",
    "पूछ रही",
    "पूछ रहा",
    "पूछा",
    "जवाब",
    "आंसर",
    "answer",
    "puch rahe",
    "poochh rahe",
    "pooch rahe",
    "jawab",
)

_SECOND_PERSON_MARKERS = (
    "आप",
    "आपसे",
    "आपको",
    "तुम",
    "aap",
    "aapse",
    "you",
)


def _demands_an_answer(
    normalized: str,
) -> bool:
    """True when the caller is asking us to answer them.

    The client's 2026-09-08 call LOCAL-dc9ee912ecc0: the caller asked which
    address we wanted ("हम वही आपसे पूछ रहे हैं, जहां से खरीदा है उसका बताएं
    या जहां लगना है वह बताएं") and then said "अरे, पहले हमारी बात का तो आंसर
    कीजिए आप". Neither has a question mark or a question word, so both were
    treated as ordinary answers and filed -- one as the pincode, one as the
    address -- and the form marched on. Four turns later he was saying
    "बर्दाश्त से बाहर हो रहा है" and he hung up on us.
    """

    return any(
        has_phrase(normalized, marker)
        for marker in _ANSWER_DEMAND_MARKERS
    ) and any(
        has_phrase(normalized, marker)
        for marker in _SECOND_PERSON_MARKERS
    )


# Tokens that carry no answer on their own. Deliberately narrow: words like
# "ठीक" or "आसान" are excluded because they are real answers to "was the
# process easy or difficult?".
_NON_ANSWER_TOKENS = {
    "हेलो", "हैलो", "हलो", "नमस्कार", "नमस्ते", "नमस्कर", "राम",
    "जी", "ही", "अरे", "हाँ", "हां", "हूँ", "हूं", "है", "हैं",
    "सुनो", "सुनिए", "सुन", "आवाज", "आवाज़",
    "hello", "hi", "hey", "yes", "yeah", "haan", "ji", "namaste",
    "namaskar", "sir", "madam", "सर", "मैडम",
    # Pure agreement tokens. "ठीक"/"अच्छा" stay out on purpose: "ठीक था" is a
    # real answer to the process-experience question.
    "बिल्कुल", "बिलकुल", "यस", "हा", "जरूर", "ज़रूर", "ओके",
    "han", "ha", "ok", "okay", "sure", "yep",
    # Telugu agreement/greeting fillers. Negations (లేదు/కాదు) stay out on
    # purpose: "no suggestion" is a real answer to an open question.
    "అవును", "అవునండి", "సరే", "సరేనండి", "హా", "హలో",
    "నమస్తే", "నమస్కారం", "గారు",
}

# A reply that only tells the bot to speak is not an answer to the bot's
# question. Matched as whole tokens so past-tense forms such as "बताया"
# ("I told them"), which is a genuine answer, are unaffected.
_SPEAK_DEMAND_TOKENS = {
    "बताओ", "बताइए", "बताईये", "बताये", "बोलो", "बोलिए", "बोलिये",
    "कहो", "कहिए", "पूछो", "पूछिए", "speak", "talk",
    # Look/listen imperatives: attention demands, not answers. "देख देख!" was
    # captured as a process-ease answer on the 2026-09-02 batch.
    "देख", "देखो", "देखिए", "देखिये", "सुन", "सुनो", "सुनिए", "सुनिये",
    "listen", "look", "చూడు", "చూడండి", "విను", "వినండి",
    "చెప్పండి", "చెప్పు", "అడగండి", "మాట్లాడండి",
}

# Carry no meaning of their own; only modify a neighbouring verb.
_ANSWER_MODIFIER_TOKENS = {
    "आगे", "जरा", "ज़रा", "अब", "फिर", "तो", "ही", "भी", "please", "go",
    "ahead", "on",
    "అండి", "ఇంకా", "మరి",
}

# Pronouns, discourse vocatives and bare copulas. Each is meaningless as an
# answer on its own, but common inside a real one, so a reply is only rejected
# when *nothing* survives this filter. On the 2026-09-02 batch the district
# question captured "नमस्कार, मैं", "बात है भाई!" and "हां, मेरे से हो रहा है।"
# as district names: every token is one of these, yet at least one fell outside
# _NON_ANSWER_TOKENS, so the all-tokens test passed and junk was written to the
# survey. A real answer always carries a noun the filter does not know
# ("मैं झज्जर से हूं" keeps "झज्जर" and is still captured).
_CONTENTLESS_ANSWER_TOKENS = {
    # Pronouns and demonstratives.
    "मैं", "मै", "हम", "मेरा", "मेरे", "मेरी", "मुझे", "मुझको", "हमारा",
    "हमारे", "आप", "आपको", "आपका", "तुम", "तू", "ये", "यह", "वो", "वह",
    "इस", "उस", "क्या", "कौन", "कहां", "कहाँ",
    "i", "me", "my", "we", "our", "you", "your", "this", "that", "what",
    "నేను", "నా", "మేము", "మీరు", "ఇది", "అది", "ఏమి", "ఎవరు",
    # Vocatives and discourse noise.
    "भाई", "यार", "बात", "बोल", "बोलो", "अच्छा", "हैलो", "क्यों", "बस",
    "bhai", "yaar", "arre", "arey",
    "బాబు", "అన్నా", "ఏంటి",
    # Copulas and bare progressive auxiliaries: "हो रहा है" states nothing.
    "हो", "हुआ", "हुई", "रहा", "रही", "रहे", "था", "थी", "थे", "कर",
    "am", "is", "are", "was", "were", "doing",
    "ఉంది", "ఉన్నా", "అవుతుంది",
    # Postpositions. Safe to list: one can never be an answer by itself, and a
    # real answer keeps the noun it attaches to ("झज्जर से" keeps "झज्जर").
    "से", "में", "को", "का", "की", "के", "पर", "ने", "और",
    "in", "at", "on", "from", "to", "of", "and",
    "లో", "కి", "నుండి", "మరియు",
}

# A short phrase echoed this many times is an STT artifact or a stall, never an
# answer: "जी सर, 1 मिनट में 1 मिनट में 1 मिनट में 1 मिनट में" was captured as a
# district name on the 2026-09-02 batch.
_DEGENERATE_REPEAT_MIN = 3


def _is_degenerate_repetition(tokens: List[str]) -> bool:
    """Whether the reply is one short phrase repeated over and over."""

    total = len(tokens)

    # One word said over and over ("नहीं, नहीं, नहीं, नहीं।") is a stall or an
    # STT stutter at any length. The general cycle test below needs six
    # tokens, so four repeats of a single word slipped through and were
    # stored as the grievance-channel answer on the 2026-09-04 client call.
    if total >= _DEGENERATE_REPEAT_MIN and len(set(tokens)) == 1:
        return True

    if total < _DEGENERATE_REPEAT_MIN * 2:
        return False

    # Only short cycles matter; a genuinely long answer that happens to reuse a
    # word is not degenerate.
    for size in (1, 2, 3, 4):
        if total < size * _DEGENERATE_REPEAT_MIN:
            continue
        window = tokens[-size:]
        repeats = 1
        index = total - size * 2
        while index >= 0 and tokens[index:index + size] == window:
            repeats += 1
            index -= size
        if repeats >= _DEGENERATE_REPEAT_MIN:
            return True
    return False


# "धन्यवाद सर।" -> "धन्यवाद।". Applied to compiled dialogue because the model
# reaches for a male honorific by default, and the PM-KISAN callee list
# includes Gangadeyi, GUDDIDEVI and DASHARATH KUMARI. Validation also rejects
# these, so this keeps a good campaign from being blocked over a habit the
# generator can simply be relieved of.
# \b cannot find a Devanagari word edge. Python's \w covers letters but not
# combining marks -- a vowel sign or virama is category Mn and so reads as a
# non-word character -- so "सर" sitting inside a longer word looks like a
# whole word whenever a mark falls next to it, and was deleted.
#
# It corrupted 15 spoken lines across 6 live campaigns, always by dropping
# exactly these two letters:
#   सर्वेक्षण  ("survey")          -> ्वेक्षण
#   रिसर्च     ("research")        -> रि ्च
#   दूसरा      ("second")          -> दू ा
#   तीसरा      ("third")           -> ती ा
# UP_Election_Survey_2026 asked every caller for consent as "मैं एक स्वतंत्र
# रि ्च कंपनी से..." -- a garbled word in the one sentence that says who is
# calling. PM-KISAN, Digital Banking Safety and TG Rythu Bharosa lost
# "सर्वेक्षण" from their consent, precondition and do-not-call lines.
#
# A word that merely ends in सर was never at risk: "अफसर" keeps its letters
# because फ and स are both word characters, so \b correctly finds no edge.
# The damage needs a mark adjacent to the match, so both edges now refuse one.
_DEVANAGARI_MARKS = (
    "\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962\u0963"
)
_GENDERED_ADDRESS_RE = re.compile(
    r"[,\s]*"
    rf"(?<![{_DEVANAGARI_MARKS}])"
    r"\b(?:सर|साहब|साहेब|मैडम|sir|madam|maam)\b"
    rf"(?![{_DEVANAGARI_MARKS}])"
    r"\s*",
    re.IGNORECASE,
)


def _degender_line(text: str) -> str:
    if not text:
        return text

    cleaned = _GENDERED_ADDRESS_RE.sub(" ", str(text))
    cleaned = re.sub(r"\s+([।,.!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def _strip_gendered_address(stages: Dict[str, Any]) -> None:
    """Remove gendered honorifics from every spoken line, in place."""

    for stage in (stages or {}).values():
        if not isinstance(stage, dict):
            continue

        if stage.get("bot"):
            stage["bot"] = _degender_line(stage["bot"])

        by_language = stage.get("bot_by_language")
        if isinstance(by_language, dict):
            for language, text in list(by_language.items()):
                by_language[language] = _degender_line(text)


# Words that make a question ask for a value rather than a yes or no.
_WH_TOKENS = {
    "किस", "किन", "कौन", "कौनसा", "कौन-सा", "कहाँ", "कहां", "कब", "कितना",
    "कितने", "कितनी", "क्यों", "कैसे", "कैसी", "क्या-क्या", "नाम",
    "which", "what", "where", "when", "how", "who", "whom", "name",
    # Telugu interrogatives (ECI Telugu campaign: without these, an open
    # suggestion stage defaulted to binary and failed the yes/no gate).
    # NOTE: పేరు (name) is deliberately absent -- unlike Hindi नाम it appears
    # naturally inside yes/no questions ("మీ పేరు ... నమోదు అయి ఉందా?"), and
    # genuine name questions carry ఏమిటి anyway.
    "ఏమిటి", "ఏమి", "ఏమైనా", "ఏది", "ఎక్కడ", "ఎవరు", "ఎప్పుడు", "ఎలా",
    "ఎంత", "ఎన్ని",
}

# "Tell me ..." imperatives ask for a value even without a WH word
# ("अपनी समस्या बताइए", "మీ సూచనలు చెప్పండి").
_OPEN_IMPERATIVES = (
    "बताइए", "बताएं", "बताओ", "बतायें",
    "చెప్పండి", "చెప్పగలరా", "తెలియజేయండి",
    "tell me", "tell us", "share your", "please share", "please describe",
)

# A sentence that starts with an auxiliary is a yes/no question even when a
# WH word is embedded in a subordinate clause ("Do you know WHERE your
# polling booth is?" is binary, not open).
_BINARY_OPENER_EN = re.compile(
    r"^(do|did|does|have|has|is|are|was|were|would|can|could|will|shall|may)\b",
    re.IGNORECASE,
)

# Telugu forms a yes/no question with the interrogative -aa clitic on the
# final verb ("తెలుసా?", "ఉందా?", "విన్నారా?").
_BINARY_TE_CLITIC = re.compile(r"[\u0c00-\u0c7f]ా\s*[?？]")


def _answer_type_signal(text: str) -> str:
    """Classify one spoken line as binary/open evidence, or "" if neutral."""

    stripped = str(text or "").strip()
    if not stripped:
        return ""
    lowered = stripped.lower()

    if any(tag in lowered for tag in _BINARY_TAGS):
        return "binary"
    if _BINARY_OPENER_EN.match(lowered):
        return "binary"
    first_token = lowered.split()[0].strip("?।,.!\u0964")
    if first_token == "क्या" and "क्या-क्या" not in stripped:
        return "binary"
    if _BINARY_TE_CLITIC.search(stripped):
        return "binary"

    tokens = {
        t.strip("?।,.!\u0964").lower()
        for t in stripped.replace("?", " ").replace("।", " ").split()
    }
    if tokens & _WH_TOKENS:
        return "open"
    if any(cue in lowered for cue in _OPEN_IMPERATIVES):
        return "open"
    return ""

# An explicit yes/no offer means affirm really is the answer.
_BINARY_TAGS = (
    "हाँ या नहीं", "हां या नहीं", "हाँ या ना", "हां या ना",
    "yes or no", "yes/no",
    "అవును లేదా కాదు", "అవునా కాదా", "అవునా లేదా కాదా",
)


VALID_ANSWER_TYPES = {"open", "binary", "menu"}


def is_capture_stage(stage_def: Dict[str, Any]) -> bool:
    """A stage that stores an answer is a capture stage even if `action` is
    spelled differently or absent. Keying only off action == capture_answer
    made the ack guard silently skip during the 2026-08-29 batch while it
    fired correctly on the text path, so the answer slot is the signal."""

    return isinstance(stage_def, dict) and (
        str(stage_def.get("action") or "") == "capture_answer"
        or bool(stage_def.get("capture"))
    )


def dedupe_scripted_mandatory_statements(
    stages: Dict[str, Any],
    mandatory_statements: Sequence[str],
) -> int:
    """Leave each mandatory statement in the first stage that says it.

    Returns how many stage lines were trimmed.

    The disclosure has to be spoken once. The greeting is held to a short
    address plus the identity question, so the compiler is obliged to move
    the disclosure into the stage after it -- and the generator, having been
    handed a brief whose first step contains identity, purpose and the
    consent ask together, routinely writes it into both. The flow simulation
    then rejects the campaign for saying it twice.

    Re-prompting the model was the existing answer, and it is unreliable
    because generation is not deterministic: the client's
    Electricity_Department compiled clean on one attempt (FLOW_SIM
    violations=0) and duplicated the disclosure on the next, for the same
    brief, within twenty minutes on 2026-09-08. So this is done here, in
    code, where the outcome is the same every time.

    Sentence-level, using the same restatement test as the runtime stripper,
    so a paraphrase counts as a repeat. A stage is never emptied: a silent
    stage is worse than a repeated sentence, and the simulation will still
    report the duplicate if one has to remain.
    """

    trimmed = 0
    references = [
        clean_text(re.sub(r"\{[^}]*\}", " ", str(statement)))
        for statement in mandatory_statements
    ]
    references = [
        reference
        for reference in references
        if len(reference.split()) >= 4
    ]
    if not references:
        return 0

    for reference in references:
        seen = False
        for stage in stages.values():
            if not isinstance(stage, dict):
                continue
            for field, key in _scripted_text_slots(stage):
                text = str(field.get(key) or "")
                if not text.strip():
                    continue
                sentences = _spoken_sentences(text)
                kept = [
                    sentence
                    for sentence in sentences
                    if not _sentence_restates_reference(sentence, reference)
                ]
                if len(kept) == len(sentences):
                    continue
                if not seen:
                    # The first stage that says it is the one that keeps it.
                    seen = True
                    continue
                if not kept:
                    # Nothing else in this line; leave it rather than
                    # producing a stage that says nothing at all.
                    continue
                field[key] = " ".join(kept)
                trimmed += 1

    if trimmed:
        logger.info(
            "MANDATORY_STATEMENT_DEDUPED lines=%s",
            trimmed,
        )
    return trimmed


def _scripted_text_slots(stage: Dict[str, Any]):
    """Every (container, key) holding a spoken line for this stage."""

    yield stage, "bot"
    by_language = stage.get("bot_by_language")
    if isinstance(by_language, dict):
        for language in by_language:
            yield by_language, language


def _stage_asks_for_callback(stage_def: Dict[str, Any]) -> bool:
    """True when this stage is itself asking when to call the caller back.

    Judged by the capture slot rather than the stage name, matched as whole
    underscore-separated tokens the way answer_format reads slot names, so
    'callback_day_preference' and 'callback_time' count while a slot that
    merely contains the letters does not.

    A capture_callback stage counts by definition: collecting the time is
    the whole of what it does.
    """

    if not isinstance(stage_def, dict):
        return False
    if str(stage_def.get("action") or "").strip() == "capture_callback":
        return True
    if not is_capture_stage(stage_def):
        return False
    slot = re.sub(
        r"[^a-z0-9]+", "_", str(stage_def.get("capture") or "").lower()
    )
    return bool(re.search(r"(?:^|_)callback(?:_|$)", slot))


# Replies to "when should we call you back?" that mean "I am free NOW, go
# ahead" rather than naming a time. On LOCAL-f677a332f100 (2026-09-09) the
# caller answered "हां सुन पा रहे हैं बताइए।" -- I can hear you, go ahead --
# and that sentence was SAVED as callback_time and the call ended on a
# caller who was actively trying to continue.
_CONTINUE_NOW_MARKERS = (
    "बताइए", "बताओ", "बता दीजिए", "बोलिए", "बोलो", "पूछिए", "पूछो",
    "अभी बात", "अभी ठीक", "अभी बोल", "अभी पूछ", "अभी कर लीजिए",
    "सुन पा रह", "सुन रहा हूं", "सुन रही हूं", "सुन रहे हैं",
    "go ahead", "tell me", "ask me", "abhi baat", "abhi theek",
    "boliye", "bataiye", "batao", "poochiye", "sun pa rah",
)
# Anything that could be naming a time keeps the reply a callback answer.
_TIME_WORD_TOKENS = frozenset({
    "कल", "आज", "परसों", "शाम", "सुबह", "दोपहर", "रात", "बजे", "बाद",
    "घंटे", "घंटा", "मिनट", "हफ्ते", "रविवार", "सोमवार", "मंगलवार",
    "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "इतवार",
    "kal", "aaj", "parson", "shaam", "sham", "subah", "dopahar",
    "raat", "baje", "baad", "ghante", "ghanta", "minute", "minutes",
    "tomorrow", "today", "evening", "morning", "afternoon", "noon",
    "night", "pm", "am", "oclock", "sunday", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "week",
})


def invites_continue_now(text: str) -> bool:
    """Whether a callback-time reply actually says "go ahead, ask me now"."""

    value = clean_text(normalize_short_confirmation(text))
    if not value:
        return False
    if any(ch.isdigit() for ch in value):
        return False
    if _TIME_WORD_TOKENS & set(value.split()):
        return False
    return any(marker in value for marker in _CONTINUE_NOW_MARKERS)


# Schedule words beyond the concrete time tokens: "जब फुर्सत मिले", "कभी भी
# कर लेना" name no clock time but are honest answers to "when should we call
# back?". Deliberately generous -- the check below exists to reject junk like
# a child's "पटिया", not to police how a caller phrases availability.
_CALLBACK_SCHEDULE_TOKENS = frozenset({
    "कभी", "जब", "समय", "टाइम", "देर", "अभी", "फुर्सत", "मर्जी", "खाली",
    "बजके", "करीब", "लगभग", "पहले", "छुट्टी", "दफ्तर", "ऑफिस", "काम",
    "kabhi", "jab", "samay", "time", "der", "abhi", "fursat", "marzi",
    "khali", "around", "later", "anytime", "whenever", "office", "work",
    "lunch", "holiday", "chhutti", "after", "before",
    # Spelled clock hours: "after six", "बारह के बाद" carry no digit.
    "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve",
    "एक", "दो", "तीन", "चार", "पांच", "पाँच", "छह", "छः", "सात", "आठ",
    "नौ", "दस", "ग्यारह", "बारह",
})


def looks_like_callback_time(text: str) -> bool:
    """Whether a callback-time reply plausibly names a time or availability.

    Exists because callback capture is otherwise free text: on
    LOCAL-54f50873605b (2026-09-09) a child picked up, said "पटिया", and that
    word was SAVED as the callback time the client would act on. A digit, any
    concrete time word (कल, शाम, बजे...), or any availability word (जब
    फुर्सत, कभी भी...) passes; a reply with none of these cannot tell anyone
    when to call and is re-asked instead of stored.
    """

    value = clean_text(normalize_short_confirmation(text))
    if not value:
        return False
    if any(ch.isdigit() for ch in value):
        return True
    tokens = set(value.split())
    return bool(
        (_TIME_WORD_TOKENS | _CALLBACK_SCHEDULE_TOKENS) & tokens
    )


# What a human says on hearing muffled speech, a TV, or someone talking to
# somebody else: not "I heard you", not a paraphrase of the noise -- just
# that the voice was not clear. Spoken when the grounded-answer model
# returns the NOISE_NOT_ADDRESSED sentinel.
_NOT_CLEAR_LINES = {
    "hi-IN": "माफ़ कीजिए, आवाज़ साफ़ नहीं आई।",
    "en-IN": "Sorry, I could not hear you clearly.",
    "te-IN": "క్షమించండి, మీ మాట స్పష్టంగా వినిపించలేదు.",
    "ta-IN": "மன்னிக்கவும், உங்கள் குரல் தெளிவாகக் கேட்கவில்லை.",
    "kn-IN": "ಕ್ಷಮಿಸಿ, ನಿಮ್ಮ ಧ್ವನಿ ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ.",
    "ml-IN": "ക്ഷമിക്കണം, നിങ്ങളുടെ ശബ്ദം വ്യക്തമായി കേട്ടില്ല.",
}


def not_clear_line(language: str) -> str:
    """The honest "voice was not clear" line for a language, English
    fallback."""

    return (
        _NOT_CLEAR_LINES.get(str(language))
        or _NOT_CLEAR_LINES["en-IN"]
    )


# One neutral audibility check-in per stage for unusable audio (music, TV,
# room chatter). The first noise event no longer replays the pending question
# at a television; it asks whether the caller can hear us at all, and the
# pending question stays pending. Behavior table agreed with the client,
# 2026-09-10, after LOCAL-9d02b0c0718e (survey completed over blaring music).
_AUDIO_CHECKIN_LINES = {
    "hi-IN": (
        "आपकी आवाज़ साफ़ नहीं आ रही है। "
        "क्या आप मेरी बात सुन पा रहे हैं?"
    ),
    "en-IN": (
        "I cannot hear you clearly. Are you able to hear me?"
    ),
    "te-IN": (
        "మీ మాట స్పష్టంగా వినిపించడం లేదు. "
        "మీకు నా మాట వినిపిస్తుందా?"
    ),
}


def audio_checkin_line(language: str) -> str:
    """The single audibility check-in line for a language, English fallback."""

    return (
        _AUDIO_CHECKIN_LINES.get(str(language))
        or _AUDIO_CHECKIN_LINES["en-IN"]
    )


def stage_says_something(stage_def: Dict[str, Any]) -> bool:
    """True when the stage speaks a line, in any language it defines.

    A bilingual campaign carries its text in bot_by_language and leaves the
    single-language `bot` field empty, so "does this stage say anything?"
    cannot be answered from `bot` alone. Counting only `bot` is what made
    the client's trilingual Electricity_Department look one capture stage
    short of its questions on 2026-09-08 and blocked the compile: the stage
    existed and asked its question, just not in the field being read.
    """

    if not isinstance(stage_def, dict):
        return False
    if str(stage_def.get("bot") or "").strip():
        return True
    by_language = stage_def.get("bot_by_language") or {}
    if not isinstance(by_language, dict):
        return False
    return any(str(text or "").strip() for text in by_language.values())


def collects_without_storing(stage_def: Dict[str, Any]) -> bool:
    """A stage that waits for the caller's answer with nowhere to put it.

    Two signals mean an arbitrary answer lands here: `action: listen`, and a
    `default` route, which only makes sense for a value the campaign cannot
    enumerate. A stage that merely speaks and moves on uses `next`, and one
    that branches on the answer names the routes it branches to.

    Such a stage cannot work. free_text_usable in handle_turn only accepts an
    answer under capture_answer/capture_callback, so the words are dropped,
    and with no captured value no route fires -- the stage asks again.
    INDO_GYSER_INSTALLATION shipped nine of these and was APPROVED at depth
    95 with a clean simulation (2026-09-08), because both the validator and
    the simulator keyed off the campaign's own declaration of what it
    collects. Shared by both so the two gates cannot drift apart.
    """

    if not isinstance(stage_def, dict):
        return False
    if is_capture_stage(stage_def):
        return False
    if str(stage_def.get("action") or "") == "capture_callback":
        return False
    if stage_def.get("end") or stage_def.get("transfer"):
        return False
    return (
        str(stage_def.get("action") or "").strip().lower() == "listen"
        or "default" in (stage_def.get("routes") or {})
    )


# Actions handle_turn implements. It keys free-text capture off
# capture_answer/capture_callback, rewrites speak to play_audio, and reads the
# end/transfer flags. Anything else is a word the compiler invented that the
# runtime silently ignores: INDO_GYSER_INSTALLATION shipped nine stages as
# `action: listen`, which no branch anywhere reads.
VALID_STAGE_ACTIONS = frozenset({
    "speak",
    "capture_answer",
    "capture_callback",
    "end_call",
    "transfer",
})


def dead_stage_action(stage_def: Dict[str, Any]) -> str:
    """The stage's action if the engine has no branch for it, else ""."""

    if not isinstance(stage_def, dict):
        return ""
    action = str(stage_def.get("action") or "").strip()
    # Omitted is legitimate: the stage then behaves as a plain spoken turn.
    if not action or action in VALID_STAGE_ACTIONS:
        return ""
    return action


def _dispatchable_route_keys(
    stage_def: Dict[str, Any],
    local_intent_names: Any = (),
) -> set:
    """Names handle_turn could actually pass to routes.get for this stage."""

    dispatchable = set(SAFETY_INTENTS) | {"affirm", "negate", "unknown"}
    dispatchable.update(intent for intent, _ in COMMON_INTENT_RULES)
    # A local intent match can carry a route of its own.
    for name in local_intent_names or ():
        dispatchable.add(str(name))
        dispatchable.add(canonical_intent(name))
    # The stage's own answer buckets: routes.get(bucket) uses the name as the
    # campaign spelled it, so both forms count.
    for bucket in (stage_def.get("choices") or {}):
        dispatchable.add(str(bucket))
        dispatchable.add(canonical_intent(bucket))
    return dispatchable


def dead_route_keys(
    stage_def: Dict[str, Any],
    local_intent_names: Any = (),
) -> List[str]:
    """Route keys the engine can never dispatch, so the exit does not exist.

    handle_turn advances a stage with routes.get(intent), where intent is a
    detected intent name or one of the stage's own choice buckets. A key that
    is neither can never be selected, so the route is dead config -- and the
    non-terminal dead-end check does not notice, because it only verifies that
    route *targets* name real stages, never that the *key* is reachable.

    That is what made INDO_GYSER_INSTALLATION's `routes: {default: ...}` look
    like a valid exit. "default" appears nowhere in this module as a route
    key, so collect_name had no exit for any normal answer, and the client was
    asked his full name three times before he hung up (2026-09-08).
    """

    if not isinstance(stage_def, dict):
        return []
    routes = stage_def.get("routes")
    if not isinstance(routes, dict):
        return []

    dispatchable = _dispatchable_route_keys(stage_def, local_intent_names)
    dead = []
    for key in routes:
        if str(key) in dispatchable or canonical_intent(key) in dispatchable:
            continue
        dead.append(str(key))
    return dead


def has_dispatchable_answer_route(
    stage_def: Dict[str, Any],
    local_intent_names: Any = (),
) -> bool:
    """Whether an ordinary answer can move this stage along.

    Separates the two ways a dead route key shows up. GreenShield routes both
    "affirm" and "confirm" to the same stage: "confirm" is dead, but "affirm"
    carries every caller who agrees, so nothing is stuck and the dead key is
    only clutter. INDO_GYSER's collect_name routed {default, callback}: strip
    the dead key and the only thing left is callback, which is safety
    plumbing, so no ordinary answer had anywhere to go.

    Safety intents do not count. A stage a caller can only leave by asking to
    be called back is not a stage they can answer.
    """

    if not isinstance(stage_def, dict):
        return False
    routes = stage_def.get("routes")
    if not isinstance(routes, dict):
        return False

    dispatchable = _dispatchable_route_keys(stage_def, local_intent_names)
    for key in routes:
        name = str(key)
        canonical = canonical_intent(key)
        if name not in dispatchable and canonical not in dispatchable:
            continue
        if canonical in SAFETY_INTENTS:
            continue
        return True
    return False


def _named_menu_buckets(stage_def: Dict[str, Any]) -> List[str]:
    """Choice keys that represent real menu options.

    affirm/negate are yes/no plumbing, not menu options: a stage whose only
    buckets are affirm and negate is a binary question, never a menu.
    """

    choices = stage_def.get("choices") or {}
    if not isinstance(choices, dict):
        return []
    return [
        key for key in choices
        if canonical_intent(key) not in {
            "callback", "transfer_request", "affirm", "negate",
        }
    ]


def infer_answer_type(stage_def: Dict[str, Any]) -> str:
    """Deterministic answer_type for capture stages the compiler left
    unlabelled or mislabelled.

    "आप किस ज़िले से हैं?" is open. "क्या आपको शिकायत नंबर प्राप्त हुआ था?
    हाँ या नहीं?" is binary. Two or more named choice buckets is a menu.
    Each language line votes independently: a Hindi variant phrased as a
    yes/no ("क्या आप सुझाव देना चाहेंगे?") must not outvote English and
    Telugu variants that clearly ask for free text.
    """

    # A callback time is free text by design -- the rest of the codebase
    # already exempts these stages from answer-shape validation for exactly
    # that reason. Wording decides every other stage, but a polite "Could
    # you tell me a convenient time?" reads as a yes/no auxiliary and would
    # otherwise make the stage binary, which now refuses to store the time
    # the caller just gave.
    if str(stage_def.get("action") or "") == "capture_callback":
        return "open"

    if len(_named_menu_buckets(stage_def)) >= 2:
        return "menu"

    texts = [str(stage_def.get("bot") or "")]
    texts += [
        str(v or "")
        for v in (stage_def.get("bot_by_language") or {}).values()
    ]
    votes = [
        signal
        for signal in (_answer_type_signal(text) for text in texts)
        if signal
    ]
    if votes and votes.count("open") > votes.count("binary"):
        return "open"
    return "binary"


def _ensure_answer_types(stages: Dict[str, Any]) -> None:
    """Stamp a valid answer_type onto every capture stage, in place.

    Runtime question-type decisions then read one compile-time field
    instead of re-deriving the type from Hindi WH-words on every turn --
    the config-shape fragility that made the ack guard silently skip.
    """

    for stage_def in (stages or {}).values():
        if not is_capture_stage(stage_def):
            continue
        declared = str(stage_def.get("answer_type") or "").strip().lower()
        if declared not in VALID_ANSWER_TYPES:
            stage_def["answer_type"] = infer_answer_type(stage_def)
        elif (
            declared == "menu"
            and len(_named_menu_buckets(stage_def)) < 2
        ):
            # The ECI Telugu compile labelled every yes/no question and even
            # the open suggestion stage "menu". A menu without at least two
            # real options is structurally impossible, so the label is
            # recomputed rather than trusted.
            stage_def["answer_type"] = infer_answer_type(stage_def)
        else:
            stage_def["answer_type"] = declared


def stage_auto_continue_target(
    stage_name: str,
    stage_def: Dict[str, Any],
) -> Optional[str]:
    """The stage this acknowledgement/info stage should flow straight into.

    Compilers emit interstitial speak stages ("That is wonderful to know.",
    "You can find your booth on the ECINET app.") that route to exactly one
    next stage. They ask the caller nothing, so waiting for a caller turn
    there traps the conversation: the ECI Telugu e2e stalled on
    survey_q1_affirm_ack because the caller's next answer was meant for the
    following question. A speak stage with no question mark and a single
    onward target is spoken and chained in the same turn.

    Pitch segments are excluded: their check-ins deliberately wait for
    consent, and the greeting always waits for the caller.
    """

    if not isinstance(stage_def, dict):
        return None
    if (
        stage_def.get("capture")
        or stage_def.get("end")
        or stage_def.get("transfer")
    ):
        return None
    if str(stage_def.get("action") or "speak") not in {"speak", "play_audio"}:
        return None

    name = str(stage_name or "")
    if name in {"greeting", "main_pitch"} or name.startswith(
        PITCH_SEGMENT_PREFIX
    ):
        return None

    texts = [stage_def.get("bot")] + [
        v for v in (stage_def.get("bot_by_language") or {}).values()
    ]
    if any(
        "?" in str(text or "") or "？" in str(text or "") for text in texts
    ):
        return None

    targets = {
        str(target)
        for target in (stage_def.get("routes") or {}).values()
        if target
    }
    next_stage = stage_def.get("next")
    if next_stage:
        targets.add(str(next_stage))
    if len(targets) != 1:
        return None

    target = next(iter(targets))
    if target == name:
        return None
    return target


def stage_expects_spoken_value(stage_def: Dict[str, Any]) -> bool:
    """Whether this stage's question needs a value, not an acknowledgement.

    Reads the compile-time answer_type first; the heuristic remains only
    for legacy campaigns compiled before answer_type existed.
    """

    if not is_capture_stage(stage_def):
        return False

    declared = str(stage_def.get("answer_type") or "").strip().lower()
    if declared not in VALID_ANSWER_TYPES:
        declared = infer_answer_type(stage_def)

    return declared == "open"


# Whole replies that only acknowledge the bot. Matched against the ENTIRE
# reply, never token-wise, so "ठीक था" — a real answer to "was the process
# easy or difficult?" — is untouched. Used only at menu stages, where the
# answer space is a known closed set: on the 2026-09-04 client MD call
# "ठीक है।" was stored as the answer to "where did you file your
# grievance — portal, seva kendra, or district officer?".
_ACK_ONLY_REPLIES = {
    "ठीक है", "ठीक है जी", "ठीक जी", "अच्छा ठीक है", "ठीक ठीक",
    "समझ गया", "समझ गयी", "समझ गई", "मैं समझा", "मैं समझ गया",
    "theek hai", "thik hai", "ok ji", "okay ji",
    "got it", "understood", "i see", "alright", "all right",
    "సరే అండి", "అర్థమైంది", "తెలిసింది",
}


def reply_is_ack_only(text: str) -> bool:
    """Whether the whole reply is a bare acknowledgement."""

    return clean_text(text) in _ACK_ONLY_REPLIES


def free_text_is_substantive(text: str) -> bool:
    """Whether a free-text reply actually answers, rather than stalls.

    Free-text capture was widened so a caller stating their district counts
    as an answer. On the 2026-08-28 batch that also captured "हेलो हेलो" as
    the reply to "where did you file your grievance?" and "बात बताओ।" as the
    reply to the process question, which advances the survey while writing
    junk into the results. Capturing nothing is recoverable; capturing a
    wrong answer is not, because it is indistinguishable from real data.
    """

    normalized = clean_text(text)
    if not normalized:
        return False

    # "जी-जी" and "हाँ-हाँ" are two filler tokens, not one unknown word.
    tokens = [t for t in normalized.replace("-", " ").split() if t]
    if not tokens:
        return False

    if all(token in _NON_ANSWER_TOKENS for token in tokens):
        return False

    # A bare acknowledgement answers nothing, whatever was asked. "ठीक है"
    # was stored as the grievance channel on the 2026-09-04 client MD call,
    # and the simulator then caught it stored as a callback *time*. The
    # past-tense "ठीक था" — a real answer to "was the process easy?" — is
    # deliberately not an ack and still captures.
    if reply_is_ack_only(text):
        return False

    # A reply whose only content is "keep talking" is a stall, however long it
    # runs. The earlier three-token rule missed "जी-जी, बोलिए आगे बोलिए।",
    # which was then recorded as the grievance-channel answer.
    content = [
        t for t in tokens
        if t not in _NON_ANSWER_TOKENS and t not in _ANSWER_MODIFIER_TOKENS
    ]
    if content and all(t in _SPEAK_DEMAND_TOKENS for t in content):
        return False

    # "बात बताओ" - short, and ending on a demand to speak.
    if len(tokens) <= 3 and tokens[-1] in _SPEAK_DEMAND_TOKENS:
        return False

    # Nothing left once pronouns, vocatives and bare copulas are removed, so
    # the caller acknowledged the bot without answering it.
    if not [t for t in content if t not in _CONTENTLESS_ANSWER_TOKENS]:
        return False

    if _is_degenerate_repetition(tokens):
        return False

    return True


def live_thinking_config() -> Optional[Any]:
    """Thinking budget for model calls that happen inside a live call.

    A caller is waiting through this call, and the default budget spends roughly
    800-950 hidden reasoning tokens on a ~40-token grounded reply: measured at
    4.2s against 1.3s with thinking off, for answers of equal quality. Campaign
    compilation deliberately keeps the default, where depth matters more than
    latency. Rollback: GEMINI_LIVE_THINKING_BUDGET=-1 restores the default.
    """

    try:
        budget = int(os.getenv("GEMINI_LIVE_THINKING_BUDGET", "0"))
    except (TypeError, ValueError):
        budget = 0

    if budget < 0 or types is None:
        return None

    thinking_config = getattr(types, "ThinkingConfig", None)
    if thinking_config is None:
        return None

    return thinking_config(thinking_budget=budget)


def gemini_classify_turn(
    config: Dict[str, Any],
    stage_name: str,
    stage_def: Dict[str, Any],
    customer_text: str,
    preferred_language: str,
) -> Optional[Dict[str, Any]]:
    # Keep flow simulations deterministic and quota-free.
    if SIMULATION_ANSWER.get():
        return None

    if not gemini_backend_ready() or types is None:
        return None

    allowed_intents = sorted({
        "affirm", "negate", "callback", "not_interested",
        "transfer_request", "repeat", "bot_identity", "wrong_person",
        "stop_dnc", "unknown",
        *[canonical_intent(name) for name in (config.get("local_intents") or {})],
    })

    choice_names = []
    choice_catalog: Dict[str, List[str]] = {}
    choices = stage_def.get("choices") or {}
    if isinstance(choices, dict):
        choice_names = [_safe_name(name, str(name)) for name in choices]
        # The model used to see only the bucket NAMES, so it judged by
        # tone: "शिक्षा पर संतुष्ट" (satisfied with education) came back
        # choice=behtar on LOCAL-3a824767c0e3 (2026-09-09) although the
        # caller named none of the development options -- a fabricated
        # answer in the survey data. A few real phrasings per bucket give
        # it something concrete to match against.
        for name in choices:
            phrases = _normalize_choice_phrases(choices[name])
            choice_catalog[_safe_name(name, str(name))] = phrases[:6]
    route_names = [
        canonical_intent(name)
        for name in (stage_def.get("routes") or {}).keys()
    ]

    prompt = f"""
Classify one customer reply for a deterministic voice-bot state machine.
Do not answer the customer.

Campaign: {config.get('campaign_name')}
Current stage: {stage_name}
Current bot question: {stage_def.get('bot', '')}
Customer language: {preferred_language}
Customer reply: {customer_text}

Allowed universal/campaign intents:
{json.dumps(allowed_intents, ensure_ascii=False)}

Allowed stage choices with sample phrasings:
{json.dumps(choice_catalog, ensure_ascii=False)}

Routes accepted by the current stage:
{json.dumps(route_names, ensure_ascii=False)}

Return JSON only:
{{
  "intent": "one allowed intent or unknown",
  "choice": "one allowed stage choice or empty",
  "confidence": 0.0
}}

Rules:
- Map short, mixed-language, transliterated, and conversational replies.
- Use a stage choice ONLY when the reply actually gives that answer to the
  current question: it names the option, uses one of its sample phrasings,
  or an unmistakable synonym. A reply about a different topic -- for
  example praising education when the options are better/same/worse --
  is unknown, even if its tone leans toward one option.
- A reply that names two or more different options without picking one is
  unknown; the engine asks its own tie-break question.
- A reply that negates the option it names ("na X", "X nahi") never
  selects that option.
- A reply saying the caller did not understand ("samajh nahi aaya",
  "nahi samjha", "didn't understand") means intent "repeat" -- it is a
  request to hear the question again, never negate or a refusal.
- Use affirm/negate only when the current question expects yes/no.
- When the bot asks permission, invitations such as "tell me", "go ahead",
  "please share", or "you can" mean affirm when affirm is a current route.
- Prefer a current-stage route over unknown when the reply answers the current
  question, even if the wording is indirect.
- Never invent a choice or intent outside the allowed lists.
"""

    try:
        client = make_gemini_client()
        response = live_generate_content(
            client,
            model=os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                thinking_config=live_thinking_config(),
            ),
        )
        cost_meter.add_llm_usage(response)
        data = parse_json_object(response.text or "{}")
        intent = canonical_intent(data.get("intent"))
        choice = _safe_name(data.get("choice"), "") if data.get("choice") else ""
        confidence = float(data.get("confidence", 0.0) or 0.0)

        if intent not in allowed_intents:
            intent = "unknown"
        if choice and choice not in choice_names:
            choice = ""
        # A menu pick is a durable survey answer, so a hesitant one is
        # worse than none: below this floor the turn falls through to the
        # grounded re-ask and the caller simply hears the question again.
        if choice and confidence < GEMINI_CLASSIFIER_MIN_CHOICE_CONFIDENCE:
            logger.info(
                "GEMINI_CHOICE_BELOW_FLOOR stage=%s choice=%s conf=%.2f "
                "text=%r",
                stage_name, choice, confidence, customer_text[:60],
            )
            choice = ""

        return {
            "intent": intent,
            "choice": choice,
            "confidence": confidence,
            "priority": 50,
            "source": "gemini_classifier",
            "matched_phrase": customer_text,
        }
    except Exception as exc:
        logger.warning("Gemini turn classification failed: %r", exc)
        return {
            "intent": "unknown",
            "choice": "",
            "confidence": 0.0,
            "priority": 0,
            "source": "gemini_unavailable",
            "matched_phrase": customer_text,
        }


def gemini_dynamic_answer(
    config: Dict[str, Any],
    stage_name: str,
    stage_def: Dict[str, Any],
    customer_text: str,
    variables: Dict[str, Any],
    preferred_language: str = "en-IN",
    spoken_lines: Sequence[str] = (),
) -> Optional[str]:
    # Flow simulation drives whole conversations through this engine at
    # campaign-compile time. It must exercise the grounded-answer branch --
    # that is where the bare "हाँ या नहीं?" re-ask came from -- without
    # paying for a model call per turn. A contextvar, not a module global, so
    # a compile running beside live calls cannot stub their answers too.
    if SIMULATION_ANSWER.get():
        if not looks_like_customer_question(customer_text):
            return None
        # Through the same filter as live answers, so a simulated
        # conversation exercises the intro-restatement guard too.
        return strip_intro_restatement(
            SIMULATION_ANSWER.get(), config, stage_def, spoken_lines
        )

    if not gemini_backend_ready() or types is None:
        return None

    safe_config = {
        "campaign_id": config.get("campaign_id"),
        "campaign_name": config.get("campaign_name"),
        "campaign_type": config.get("campaign_type"),
        "objective": config.get("objective"),
        "bot_identity": config.get("bot_identity"),
        "business_rules": config.get("business_rules"),
        "mandatory_statements": config.get("mandatory_statements"),
        "prohibited_claims": config.get("prohibited_claims"),
        "safety_rules": config.get("safety_rules"),
        "faq": config.get("faq"),
        "current_stage": stage_name,
        "current_stage_definition": stage_def,
        "variables": variables,
    }

    prompt = f"""
You are a campaign-grounded outbound voice bot.
Answer only from the approved campaign configuration below.
Keep the answer short and natural for a phone call.
Do not advance the campaign stage and do not ask a different campaign question.
Never repeat the campaign introduction or greeting script in your answer;
the system replays the stage question separately after your answer.
You cannot record anything. Only the campaign engine writes the caller's
answer down, and it has not done so for this turn, or you would not have been
asked. So never say their answer has been noted, recorded, saved, registered
or captured, and never thank them for giving it. Saying so ends the caller's
attempt to answer -- they believe the question is done, the engine stores
nothing, and the client receives an empty field. Never claim receipt or
comprehension in any wording -- no "मैंने सुन लिया", "I heard you", "समझ
गयी" or similar. On LOCAL-e597b3f96994 (2026-09-10) "मैंने सुन लिया कि आप
क्या कह रहे हैं" followed by the full option menu, spoken at a caller who
had already answered, sounded like the bot talking over him. If their reply
looks like a garbled or partial attempt at answering the stage question, ask
ONE short clarification naming at most the two options closest to what they
said (for example "माफ़ कीजिए, अच्छी या ख़राब?") and nothing else; the
system holds the full question, so never repeat the whole option menu.
If the reply is plainly not addressed to you -- song lyrics, television
dialogue, someone in the room talking to another person, a stray place name
or number with no connection to the question -- reply with exactly
NOISE_NOT_ADDRESSED and nothing else. The system speaks an honest "I could
not hear you clearly" line in the caller's language; your job is only to
recognize the situation. Never repeat such input back, never paraphrase it,
never claim you heard or understood it: "मैंने सुन लिया कि आप पटना से हैं"
spoken to a television (LOCAL-f664eb661395, 2026-09-09) tells the client the
bot invents comprehension. A short or clumsy reply that IS plausibly the
caller answering you -- however garbled -- is NOT noise; when unsure, treat
it as the caller speaking.
Never request OTP, PIN, CVV, password, UPI PIN, verification code, or full card details.
Reply only in the customer preferred language: {preferred_language}.

Campaign context:
{json.dumps(safe_config, ensure_ascii=False)}

Customer said:
{customer_text}

Return JSON only:
{{"answer":"short grounded reply"}}
"""

    try:
        client = make_gemini_client()
        response = live_generate_content(
            client,
            model=os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                thinking_config=live_thinking_config(),
            ),
        )
        cost_meter.add_llm_usage(response)
        data = parse_json_object(response.text or "{}")
        answer = str(data.get("answer") or "").strip()
        if not answer:
            return None
        # The prompt above forbids restating the campaign introduction, but
        # the model does not reliably obey (2026-09-04 client call). The
        # deterministic filter, not the prompt, is the guarantee.
        return strip_intro_restatement(
            answer, config, stage_def, spoken_lines
        )
    except Exception as exc:
        logger.warning("Gemini grounded answer failed: %r", exc)
        return None


# "What is this about", "who is calling", "why are you calling me" are the
# most predictable questions on an outbound call, and the answer is already
# written, already localized and already TTS-cached: it is the campaign
# introduction. Chaitanya asked twice on 2026-09-07 ("What is the scheme
# about?", "On what purpose do you call me?"), Gemini returned nothing both
# times, and the loop guard told him the line was unclear -- then hung up.
# Answering these from config removes the model round-trip entirely, so it
# cannot fail, cannot drift and costs nothing.
_PURPOSE_QUESTION_PATTERNS = (
    # English, including the STT's habit of dropping auxiliaries.
    r"what.{0,20}(this|it|scheme|survey|call).{0,20}(about|for)",
    r"(what|which).{0,12}(scheme|survey|programme|program)",
    r"(why|what purpose|on what purpose|what reason).{0,25}call",
    r"who.{0,10}(are you|is this|is calling|r u)",
    r"where.{0,15}(you |u )?(calling|call) from",
    r"(tell|explain).{0,20}(about|regarding).{0,15}(this|it|scheme|call)",
    r"what.{0,10}(do you|u) want",
    # Hindi / Devanagari, including transliterated English from STT.
    r"(kya|क्या).{0,20}(baat|बात|scheme|योजना|मामला)",
    r"(kaun|कौन).{0,15}(bol|बोल|hai|है)",
    r"(kyun|क्यों|kyu).{0,20}(call|कॉल|phone|फोन)",
    r"किस.{0,15}(बारे|लिए|वजह)",
    r"कहाँ से.{0,12}(कॉल|बात)",
    r"क्या.{0,15}(योजना|सर्वे)",
    # Telugu.
    r"(ఎందుకు|ఏమిటి|ఎవరు).{0,20}(కాల్|ఫోన్|మాట)",
    r"ఏ.{0,12}(పథకం|సర్వే)",
)


def asks_campaign_purpose(text: str) -> bool:
    """Whether the caller asked what this call is or who is calling."""

    value = clean_text(text)
    if not value:
        return False
    return any(
        re.search(pattern, value)
        for pattern in _PURPOSE_QUESTION_PATTERNS
    )


def campaign_purpose_answer(
    config: Dict[str, Any],
    customer_text: str,
    preferred_language: str,
) -> Optional[str]:
    """The campaign introduction, replayed because the caller asked for it.

    strip_intro_restatement exists to stop the bot re-introducing itself
    unprompted. That is the opposite of this case: when the caller asks what
    the call is about, the introduction is the only correct answer, so it is
    deliberately not filtered here.
    """

    if not asks_campaign_purpose(customer_text):
        return None

    greeting = (config.get("stages") or {}).get("greeting") or {}
    by_language = greeting.get("bot_by_language") or {}
    text = str(
        by_language.get(preferred_language)
        or by_language.get("en-IN")
        or greeting.get("bot")
        or ""
    ).strip()
    if not text:
        for statement in config.get("mandatory_statements") or []:
            if str(statement or "").strip():
                text = str(statement).strip()
                break
    if not text:
        return None

    # The greeting ends by asking the identity/consent question, which the
    # stage re-ask replays straight after this. Keeping it would ask the
    # caller the same thing twice in one breath.
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?।？])\s+", text)
        if s.strip()
    ]
    if len(sentences) > 1 and sentences[-1].rstrip().endswith(("?", "？")):
        sentences = sentences[:-1]
    return " ".join(sentences).strip() or None


def _intro_reference_texts(
    config: Dict[str, Any],
    stage_def: Optional[Dict[str, Any]] = None,
    spoken_lines: Sequence[str] = (),
) -> List[str]:
    """Cleaned lines a grounded answer must never restate.

    Placeholders like {customer_name} are blanked before cleaning so the
    greeting still compares against a line spoken with a real name in it.

    Three sources, because the configured text alone was not enough:

    - The campaign's own intro and mandatory statements.
    - The current stage's question. The system replays that question straight
      after the answer, so an answer that also paraphrases it asks the caller
      the same thing twice in one breath ("धन्यवाद। कृपया अपने गीज़र की खरीद
      की तारीख बताएं। गीज़र परचेस करने की तारीख बताएं।", 2026-09-08).
    - What the bot has already said on this call. Comparing against the
      configuration is blind across scripts: PM-KISAN declares its
      disclosure in English only, the bot speaks a Hindi translation of it,
      and when the model restated that disclosure in Hindi the two shared no
      tokens at all, so a 260-character re-introduction went out mid-survey.
      What the caller actually heard is in the language the caller heard it
      in, which is the only reliable thing to compare against.

    Only long spoken lines are used as references: a short one carries no
    intro, and treating it as one would gag the bot for legitimately
    repeating a brief fact the caller asked about twice.
    """

    raw: List[str] = [
        str(statement)
        for statement in (config.get("mandatory_statements") or [])
    ]
    greeting = (config.get("stages") or {}).get("greeting") or {}
    raw.append(str(greeting.get("bot") or ""))
    raw.extend(
        str(v or "") for v in (greeting.get("bot_by_language") or {}).values()
    )

    if isinstance(stage_def, dict):
        raw.append(str(stage_def.get("bot") or ""))
        raw.extend(
            str(v or "")
            for v in (stage_def.get("bot_by_language") or {}).values()
        )

    references = []
    for text in raw:
        cleaned = clean_text(re.sub(r"\{[^}]*\}", " ", text))
        if len(cleaned.split()) >= 4:
            references.append(cleaned)

    # Sentence by sentence, not turn by turn: the disclosure the caller heard
    # arrived inside a turn that also carried a thank-you and the stage
    # question, and measured against that whole turn it was diluted below
    # every threshold. On its own it is unmistakable.
    for text in spoken_lines:
        for sentence in _spoken_sentences(str(text or "")):
            cleaned = clean_text(re.sub(r"\{[^}]*\}", " ", sentence))
            if len(cleaned.split()) >= INTRO_SPOKEN_REFERENCE_MIN_WORDS:
                references.append(cleaned)

    return references


def _sentence_restates_reference(sentence: str, reference: str) -> bool:
    """Whether one spoken sentence says what a reference line already said.

    Two directions, because the model restates in both shapes:

    - Most of the sentence is the reference. Catches a bare echo.
    - Most of the reference is in the sentence. Catches the padded echo,
      which is what actually went out on the 2026-09-08 client call: the
      model rebuilt the whole automated-call disclosure and wrapped it in
      extra words ("...to hear your feedback on your grievance redressal
      experience..."), so only 57% of its sentence was disclosure and a
      precision-only test let it through. Read the other way it repeated 11
      of the 12 words the caller had already heard.
    """

    value = clean_text(sentence)
    if not value:
        return False
    if reference in value:
        return True
    tokens = value.split()
    if len(tokens) < 4:
        return False
    reference_tokens = set(reference.split())
    overlap = sum(1 for t in tokens if t in reference_tokens)
    if overlap / len(tokens) >= 0.7:
        return True

    # A short reference is a phrase, not a statement; requiring almost all of
    # it to reappear would fire on any sentence built from common words.
    if len(reference_tokens) < 6:
        return False
    sentence_tokens = set(tokens)
    recalled = sum(1 for t in reference_tokens if t in sentence_tokens)
    return recalled / len(reference_tokens) >= 0.8


def strip_intro_restatement(
    answer: str,
    config: Dict[str, Any],
    stage_def: Optional[Dict[str, Any]] = None,
    spoken_lines: Sequence[str] = (),
) -> Optional[str]:
    """Drop intro/mandatory-statement sentences from a grounded answer.

    The grounding prompt forbids repeating the campaign introduction, but on
    a 2026-09-04 client call the model replied to an off-topic remark with
    "Thank you for your kind words. This is an automated call from PM-KISAN,
    Ministry of Agriculture and Farmers Welfare, ..." -- re-introducing the
    campaign in the middle of question one. A prompt rule the model can
    ignore is not a guarantee; this filter is. Returns None when nothing
    responsive survives, so the plain stage re-ask carries the turn.
    """

    text = str(answer or "").strip()
    if not text:
        return None
    references = _intro_reference_texts(config, stage_def, spoken_lines)
    if not references:
        return text

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?।？])\s+", text)
        if s.strip()
    ]
    kept = [
        sentence
        for sentence in sentences
        if not any(
            _sentence_restates_reference(sentence, reference)
            for reference in references
        )
    ]
    if len(kept) == len(sentences):
        return text
    survivor = " ".join(kept).strip()
    logger.info(
        "GROUNDED_INTRO_STRIPPED campaign=%s dropped=%s kept_chars=%s",
        config.get("campaign_id"),
        len(sentences) - len(kept),
        len(survivor),
    )
    return survivor or None


def build_stage_clarification(stage_def: Dict[str, Any]) -> str:
    choices = stage_def.get("choices") or {}

    if isinstance(choices, dict) and choices:
        options = [str(name).replace("_", " ") for name in choices]
        return (
            "I did not understand that clearly. Please choose one of these: "
            + ", ".join(options)
            + "."
        )

    routes = stage_def.get("routes") or {}
    expected = [intent for intent in routes if intent in {"affirm", "negate"}]
    if expected:
        return "I did not understand that clearly. Please answer yes or no."

    return "I did not understand that clearly. Could you please repeat your answer?"



# Hindi first-person verb forms are gendered; the spoken text must match the
# TTS voice or every call sounds wrong. Longer phrases first so "बात कर रहा
# हूँ" is rewritten as a unit before the bare "कर रहा हूँ" rule fires.
_HINDI_MASC_TO_FEM = {
    "बात कर रहा हूँ": "बात कर रही हूँ",
    "बात कर रहा हूं": "बात कर रही हूं",
    "मदद कर सकता हूँ": "मदद कर सकती हूँ",
    "मदद कर सकता हूं": "मदद कर सकती हूं",
    "बोल रहा हूँ": "बोल रही हूँ",
    "बोल रहा हूं": "बोल रही हूं",
    "बता सकता हूँ": "बता सकती हूँ",
    "बता सकता हूं": "बता सकती हूं",
    "जोड़ सकता हूँ": "जोड़ सकती हूँ",
    "जोड़ सकता हूं": "जोड़ सकती हूं",
    "कर सकता हूँ": "कर सकती हूँ",
    "कर सकता हूं": "कर सकती हूं",
    "कह सकता हूँ": "कह सकती हूँ",
    "कह सकता हूं": "कह सकती हूं",
    "कर रहा हूँ": "कर रही हूँ",
    "कर रहा हूं": "कर रही हूं",
    "कर देता हूँ": "कर देती हूँ",
    "कर देता हूं": "कर देती हूं",
}
_HINDI_FEM_TO_MASC = {
    fem: masc for masc, fem in _HINDI_MASC_TO_FEM.items()
}


def enforce_bot_gender_hindi(text: str, gender: str = "female") -> str:
    """Align the bot's Hindi first-person grammar with the voice gender."""

    value = str(text or "")
    table = (
        _HINDI_FEM_TO_MASC
        if str(gender or "").strip().lower() == "male"
        else _HINDI_MASC_TO_FEM
    )
    for old, new in table.items():
        value = value.replace(old, new)
    return value


def enforce_female_hindi_voice(text: str) -> str:
    """Backward-compatible wrapper; prefer enforce_bot_gender_hindi."""

    return enforce_bot_gender_hindi(text, "female")


def campaign_voice_gender(config: Dict[str, Any]) -> str:
    options = (
        config.get("voice_options")
        if isinstance(config, dict)
        else None
    ) or {}
    gender = str(options.get("gender") or "").strip().lower()
    return "male" if gender == "male" else "female"


class DynamicCampaignEngine:
    def __init__(self, store: CampaignStore):
        self.store = store

    def start_call(self, session: CallSession) -> Dict[str, Any]:
        campaign = self.store.get_campaign(session.campaign_id)
        stages = campaign.config.get("stages") or {}
        start_stage = "greeting" if "greeting" in stages else next(iter(stages))
        session.stage = start_stage
        session.ended = False
        session.transfer_required = False

        return self._speak_stage(
            session,
            campaign.config,
            start_stage,
            intent="start",
            source="campaign_start",
            debug={
                "current_stage_before": None,
                "selected_next_stage": start_stage,
                "current_stage_after": start_stage,
            },
        )

    def handle_turn(self, call_id: str, customer_text: str) -> Dict[str, Any]:
        session = self.store.get_session(call_id)
        campaign = self.store.get_campaign(session.campaign_id)
        config = campaign.config
        stages = config.get("stages") or {}

        customer_text = str(customer_text or "").strip()
        current_stage_before = session.stage
        current_stage = stages.get(current_stage_before) or {}

        # Cross-cutting backstop: hello turns, grounded answers, repeats, and
        # clarifications each have their own guard, but a garbled-audio caller
        # can interleave them and keep one stage alive below every individual
        # threshold (2026-09-01 wave: 19 turns at greeting). No legitimate
        # path spends this many turns on one stage.
        if not session.ended:
            stall_stage = str(session.answers.get("_stage_turn_stage") or "")
            stage_turns = int(session.answers.get("_stage_turn_count") or 0)
            if stall_stage != current_stage_before:
                stage_turns = 0
            stage_turns += 1
            session.answers["_stage_turn_stage"] = current_stage_before
            session.answers["_stage_turn_count"] = stage_turns
            if (
                stage_turns > STAGE_TOTAL_TURN_CAP
                and current_stage_before != "closing"
            ):
                return self._speak_stage(
                    session,
                    config,
                    "closing",
                    "stage_turn_cap",
                    "stage_turn_cap_guard",
                    debug={
                        "current_stage_before": current_stage_before,
                        "stage_turn_count": stage_turns,
                    },
                )

            # Every guard above counts turns at ONE stage, so a loop between
            # two stages passes under all of them: each hop resets the other's
            # counter and looks like progress.
            #
            # INDO_GYSER_INSTALLATION does exactly this. final_summary asks
            # "have I captured your details correctly?" and routes negate to
            # correction_field, which asks which detail to fix, captures the
            # reply into corrected_detail, and has next: final_summary. The
            # correction is never applied -- postal_code keeps the value the
            # caller just said was wrong -- so the summary asks again, the
            # caller says no again, and corrected_detail is overwritten with
            # a fresh complaint each pass. Nothing converges and nothing
            # closes. On the 2026-09-09 load run 71 of 440 callers ended this
            # way, every one of them having answered all eleven questions
            # first, and a live caller can only leave by hanging up.
            #
            # A visit ceiling rather than a repair: the engine cannot know
            # which field "मेरा पिनकोड गलत है" meant to correct, and guessing
            # would write the wrong slot. The answers already given are kept,
            # the unresolved correction stays on the record for a human to
            # act on, and the caller is released instead of held.
            visits = session.answers.get("_stage_visits")
            visit_count = (
                int((visits or {}).get(current_stage_before) or 0)
                if isinstance(visits, dict)
                else 0
            )
            if (
                visit_count > STAGE_REVISIT_CAP
                and current_stage_before != "closing"
            ):
                logger.info(
                    "STAGE_CYCLE_GUARD call_id=%s stage=%s visits=%d",
                    session.call_id,
                    current_stage_before,
                    visit_count,
                )
                return self._speak_stage(
                    session,
                    config,
                    "closing",
                    "stage_cycle",
                    "stage_cycle_guard",
                    debug={
                        "current_stage_before": current_stage_before,
                        "stage_visits": visit_count,
                    },
                )

        # A short "हाँ / जी" straight after the audibility check-in answers
        # the check-in ("can you hear me?"), not the pending survey question.
        # Without this, a caller at the age stage saying "जी" to the check-in
        # could be captured as an answer. The pending question is re-asked
        # once; anything longer than a bare affirmation flows on to normal
        # routing, so a real answer spoken over music is still accepted.
        _checkin_stage = str(session.answers.get("_audio_checkin_stage") or "")
        if _checkin_stage:
            session.answers.pop("_audio_checkin_stage", None)
            if (
                _checkin_stage == current_stage_before
                and customer_text
                and detect_common_intent(customer_text).get("intent")
                == "affirm"
            ):
                pending_question = stage_question_reask(
                    safe_format(
                        localized_stage_text(
                            current_stage,
                            session.preferred_language,
                            fallback_language=str(
                                config.get("default_language") or "en-IN"
                            ),
                        ),
                        session.variables,
                    )
                ).strip()
                if pending_question:
                    self._add_turn(
                        session,
                        "CUSTOMER",
                        customer_text,
                        current_stage_before,
                        "customer_text",
                    )
                    return self._bot_reply(
                        session,
                        "audio_checkin_confirmed",
                        "play_audio",
                        pending_question,
                        source="noise_policy",
                        debug={
                            "current_stage_before": current_stage_before,
                            "checkin_stage": _checkin_stage,
                        },
                    )

        # Delivery gate: this utterance BARGED AWAY the stage question within
        # its first moments of playback (marked by the media layer), so the
        # caller never heard what is being asked. On LOCAL-301f00efa1a4
        # (2026-09-10) a caller still finishing her thought about the
        # previous question cut the age question ~2s in; her leftover
        # sentence matched dont_know and was stored as her age, and the
        # dashboard showed a question asked that nobody heard. Only a
        # verbatim option echo -- a caller who plainly knows the menu -- may
        # capture from such an utterance; anything else re-asks the question
        # once and normal processing resumes next turn.
        _undelivered = str(
            session.answers.get("_question_undelivered_stage") or ""
        )
        # Set alongside the marker when the line was NOT cut (the media
        # layer's LAGGING_SPEECH case): the caller hears the whole question,
        # so a non-verbatim capture is the tail of their previous answer and
        # is dropped without a word; the question is not re-asked.
        _line_heard = bool(session.answers.pop("_question_line_heard", False))
        # "हेलो" over the start of a line is a caller who cannot hear us,
        # not a late answer: dropping it left LOCAL-1aa750c4fddb (2026-10-16)
        # in silence until he hung up. Presence checks, hang-up requests
        # and the other universal intents keep their own handling below.
        _gate_universal = (
            str(detect_common_intent(customer_text).get("intent") or "")
            if _undelivered and customer_text
            else ""
        )
        _gate_control = bool(
            _gate_universal
            and _gate_universal not in {"unknown", "affirm", "negate"}
        )
        if _undelivered:
            session.answers.pop("_question_undelivered_stage", None)
            if (
                _line_heard
                and not session.ended
                and not _gate_control
                and _undelivered == current_stage_before
                and customer_text
                and not _exact_option_echo(
                    current_stage.get("choices") or {},
                    clean_text(normalize_short_confirmation(customer_text)),
                )
                and not (
                    set(current_stage.get("choices") or {})
                    <= _YES_NO_CHOICES
                    and (
                        is_plain_yes(customer_text)
                        # A lone "जी" over the FIRST asking only acknowledges
                        # that someone is talking. Over a repeat of the same
                        # yes/no question it is the answer: on
                        # LOCAL-6c1a27523873 (2026-10-17) the caller said
                        # "हेलो" three times, then "जी" to the third asking,
                        # and the gate dropped it; the call ended at the
                        # greeting.
                        or (
                            is_bare_weak_agreement(customer_text)
                            and self._times_asked(
                                session, current_stage_before
                            ) >= 2
                        )
                    )
                )
            ):
                logger.info(
                    "LAGGING_SPEECH_IGNORED call_id=%s stage=%s text=%r",
                    session.call_id,
                    current_stage_before,
                    str(customer_text)[:80],
                )
                self._add_turn(
                    session,
                    "CUSTOMER",
                    customer_text,
                    current_stage_before,
                    "customer_text",
                )
                # _response, not _bot_reply: nothing is said, so the
                # pending question stays the last bot line.
                return self._response(
                    session,
                    "lagging_speech_ignored",
                    "listen",
                    "",
                    source="delivery_gate",
                    debug={
                        "current_stage_before": current_stage_before,
                    },
                )
            # A cut goodbye is not a question: re-asking it replayed the
            # whole closing over a caller still talking (LOCAL-d33ccc1e8b84,
            # 2026-10-08). The terminal guard below keeps the line silent.
            #
            # Once per stage, and never over a plain yes to a yes/no line.
            # On 2026-10-08 callers still answering the greeting ("हां, हो
            # रही है", "बोलिए") cut the consent line; each cut re-asked it,
            # the re-ask was cut the same way, and LOCAL-9986653a9d9c heard
            # the full consent line three times in eight seconds.
            if (
                not session.ended
                and not _gate_control
                and _undelivered == current_stage_before
                and customer_text
                and session.answers.get("_delivery_reask_stage")
                != current_stage_before
                and not _exact_option_echo(
                    current_stage.get("choices") or {},
                    clean_text(normalize_short_confirmation(customer_text)),
                )
                and not (
                    set(current_stage.get("choices") or {})
                    <= _YES_NO_CHOICES
                    and is_plain_yes(customer_text)
                )
            ):
                session.answers["_delivery_reask_stage"] = (
                    current_stage_before
                )
                pending_question = safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                        fallback_language=str(
                            config.get("default_language") or "en-IN"
                        ),
                    ),
                    session.variables,
                ).strip()
                if pending_question:
                    logger.info(
                        "QUESTION_REASK_UNDELIVERED call_id=%s stage=%s "
                        "text=%r",
                        session.call_id,
                        current_stage_before,
                        str(customer_text)[:80],
                    )
                    self._add_turn(
                        session,
                        "CUSTOMER",
                        customer_text,
                        current_stage_before,
                        "customer_text",
                    )
                    return self._bot_reply(
                        session,
                        "question_reask_undelivered",
                        "play_audio",
                        pending_question,
                        source="delivery_gate",
                        debug={
                            "current_stage_before": current_stage_before,
                        },
                    )

        # Detect language switching before the terminal-session guard.
        requested_language = detect_requested_language_intent(customer_text)
        if requested_language and not campaign_allows_language(
            config, requested_language,
        ):
            logger.info(
                "LANGUAGE_SWITCH_REFUSED campaign=%s requested=%s "
                "supported=%s text=%r",
                session.campaign_id,
                requested_language,
                config.get("supported_languages"),
                customer_text[:60],
            )
            requested_language = None

        if session.ended:
            if requested_language:
                session.preferred_language = requested_language

                switched_prompt = safe_format(
                    localized_stage_text(
                        current_stage,
                        requested_language,
                    ),
                    session.variables,
                )

                return self._response(
                    session,
                    "language_switch",
                    "end_call",
                    switched_prompt
                    or local_clarification(requested_language),
                    source="language_switch",
                    debug={
                        "reason": "language_switch_after_terminal_stage",
                        "requested_language": requested_language,
                        "current_stage_before": current_stage_before,
                        "current_stage_after": session.stage,
                    },
                )

            # Stay silent once the call is terminal. Replaying last_bot_text here
            # re-synthesised the whole closing pitch for every stray utterance,
            # so a caller who kept talking heard the goodbye restart repeatedly
            # and the hangup never landed.
            # His words still go on record: on LOCAL-436eb96b65f1 (2026-10-12)
            # all four of a caller's turns resolved after she hung up and the
            # dashboard showed no customer transcriptions at all.
            if customer_text:
                self._add_turn(
                    session,
                    "CUSTOMER",
                    customer_text,
                    current_stage_before,
                    "late_after_end",
                    source="after_call_end",
                )
            return self._response(
                session,
                "call_ended",
                "end_call",
                "",
                source="call_ended",
                debug={"reason": "session_already_ended"},
            )

        if not customer_text:
            session.silence_count += 1
            if (
                ENGINE_SILENCE_MAX_TURNS > 0
                and session.silence_count >= ENGINE_SILENCE_MAX_TURNS
            ):
                session.answers["_ended_reason"] = "engine_silence_limit"
                terminal = safe_terminal_stage(
                    config,
                    ("closing", "not_interested", "precondition_not_met"),
                )
                if terminal:
                    return self._speak_stage(
                        session,
                        config,
                        terminal,
                        "silence_timeout",
                        "silence_guard",
                        debug={
                            "current_stage_before": current_stage_before,
                            "silence_count": session.silence_count,
                        },
                    )
                session.ended = True
                goodbye = (
                    "मुझे कोई जवाब सुनाई नहीं दे रहा है, इसलिए मैं यह कॉल "
                    "समाप्त कर रही हूँ। धन्यवाद।"
                    if session.preferred_language == "hi-IN"
                    else "I cannot hear a response, so I will end this call. "
                    "Thank you."
                )
                return self._bot_reply(
                    session,
                    "silence_timeout",
                    "end_call",
                    goodbye,
                    source="silence_guard",
                    debug={
                        "current_stage_before": current_stage_before,
                        "silence_count": session.silence_count,
                    },
                )
            prompt = (
                session.last_bot_text
                or safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                    ),
                    session.variables,
                )
                or local_clarification(
                    session.preferred_language
                )
            )
            return self._bot_reply(
                session,
                "silence",
                "listen_again",
                prompt,
                source="silence_guard",
                debug={
                    "current_stage_before": current_stage_before,
                    "current_stage_after": session.stage,
                    "silence_count": session.silence_count,
                },
            )

        session.silence_count = 0
        self._add_turn(session, "CUSTOMER", customer_text, session.stage, "customer_text")

        # A request for the language we are already speaking is not a switch,
        # and replaying the stage question for it is how the greeting was
        # said three times in a row (LOCAL-709362a14b83, 2026-09-07): the bot
        # answered in English, the caller said "Yes, you are speaking with
        # Chaitanya. Please speak in English." twice more, and each time the
        # early return below threw away the "yes" and re-read the question.
        # Falling through instead lets the rest of the sentence be heard.
        if requested_language and requested_language == (
            session.preferred_language
        ):
            remaining_text = language_request_remainder(
                customer_text, requested_language,
            )
            logger.info(
                "LANG_SWITCH_NOOP call_id=%s language=%s stage=%s "
                "transcript=%r remainder=%r",
                session.call_id,
                requested_language,
                current_stage_before,
                customer_text[:80],
                remaining_text[:80],
            )
            if remaining_text:
                customer_text = remaining_text
            requested_language = ""

        if requested_language:
            session.preferred_language = requested_language
            remaining_text = language_request_remainder(
                customer_text, requested_language,
            )
            if remaining_text:
                logger.info(
                    "LANGUAGE_SWITCH_WITH_CONTENT call_id=%s language=%s "
                    "stage=%s remainder=%r",
                    session.call_id,
                    requested_language,
                    current_stage_before,
                    remaining_text[:100],
                )
                customer_text = remaining_text
                requested_language = ""

        if requested_language:
            switched_prompt = safe_format(
                localized_stage_text(
                    current_stage,
                    requested_language,
                ),
                session.variables,
            )
            return self._bot_reply(
                session,
                "language_switch",
                "play_audio",
                switched_prompt
                or local_clarification(
                    requested_language
                ),
                source="language_switch",
                debug={
                    "current_stage_before": current_stage_before,
                    "requested_language": requested_language,
                    "current_stage_after": session.stage,
                },
            )

        common_match = detect_common_intent(customer_text)
        if soft_decline_mid_survey(
            common_match, customer_text, session.answers
        ):
            common_match = {"intent": "", "confidence": 0.0}
        common_intent = str(common_match.get("intent") or "unknown")

        # An answer to the question in front of the caller outranks a
        # presence check, because the universal block below deliberately
        # never advances the stage. "हां जी, मैं लाइन पर हूं" reads as both:
        # at stage_cm_preference it was only presence, but at consent_check
        # the "हां जी" IS the consent, and letting audio_check win there
        # would have the bot ask permission again from someone who just gave
        # it. So the stage's own buckets get first refusal, and audio_check
        # keeps everything they do not claim.
        # ...unless the caller said in so many words that they cannot hear.
        # Then there is nothing for the stage to claim: the reply is about
        # the line, not the question. "ज़रा तेज़ बोलिए" was being taken as
        # consent because "boliye" sits in the greeting's affirm bank.
        caller_cannot_hear = _reports_bad_audio(customer_text)

        # A bare "नहीं" right after OUR audibility probe answers the probe,
        # not the stage question. On LOCAL-89c8d8fe9320 (2026-09-09) the bot
        # asked "क्या मेरी आवाज़ आप तक साफ़ आ रही है?", the caller said
        # "नहीं!", and the greeting's negate route ended the call as
        # wrong_person -- hanging up on a caller who had just reported a bad
        # line. Only a SHORT negation is redirected: a full sentence like
        # "नहीं, बात नहीं करनी" is a real refusal whatever question came
        # before it.
        hearing_probe_pending = bool(
            session.answers.pop("_hearing_probe_pending", None)
        )
        if (
            hearing_probe_pending
            and (
                common_intent == "negate"
                or is_leading_negation(customer_text)
            )
            and len(clean_text(customer_text).split()) <= 4
        ):
            caller_cannot_hear = True
            common_match = {
                "intent": "audio_check",
                "confidence": 0.95,
                "priority": 100,
                "source": "universal_intent",
                "matched_phrase": customer_text,
            }
            common_intent = "audio_check"

        # ...and unless the only thing the stage can claim is the "हां जी"
        # this reply opens with. See _claim_rests_on_bare_affirmation: a
        # presence announcement is not an answer just because the option
        # happens to be spelled "हाँ तय कर लिया है".
        if common_intent == "audio_check" and not caller_cannot_hear:
            stage_claim = detect_stage_choice(current_stage, customer_text)
            if stage_claim and not _claim_rests_on_bare_affirmation(
                current_stage, stage_claim, customer_text
            ):
                common_match = {"intent": "", "confidence": 0.0}
                common_intent = "unknown"

        if common_intent == "voicemail":
            # An answering machine is not a respondent: thanking it for
            # "your valuable time" and parking the session at closing made
            # LOCAL-915266fa5455 (2026-10-16) count as a completed survey.
            # Hang up without a word and leave the stage where it was.
            session.ended = True
            session.answers["_ended_reason"] = "voicemail"
            logger.info(
                "VOICEMAIL_HANGUP call_id=%s stage=%s text=%r",
                session.call_id,
                current_stage_before,
                str(customer_text)[:80],
            )
            return self._response(
                session,
                "voicemail",
                "end_call",
                "",
                source="universal_intent",
                debug={"current_stage_before": current_stage_before},
            )

        if common_intent == "goodbye":
            return self._speak_stage(
                session,
                config,
                "closing",
                common_intent,
                "universal_intent",
            )

        if common_intent == "service_issue":
            target = (
                "transfer_confirmation"
                if "transfer_confirmation" in stages
                else "closing"
            )
            return self._speak_stage(
                session,
                config,
                target,
                "service_issue",
                "universal_intent",
            )

        if common_intent in {
            "please_hold",
            "audio_check",
            "social_greeting",
            "confusion",
            "misheard_complaint",
            "multiple_calls",
        }:
            # These intents never advance the stage, so consecutive turns of
            # them are a stall: a caller who cannot hear us, a speakerphone
            # pocket call, or an IVR echo. Count them and close a dead channel
            # instead of replaying the greeting forever.
            stall_stage = str(
                session.answers.get("_universal_stall_stage") or ""
            )
            stall_count = int(
                session.answers.get("_universal_stall_count") or 0
            )
            if current_stage_before != stall_stage:
                stall_count = 0
            stall_count += 1
            session.answers["_universal_stall_stage"] = current_stage_before
            session.answers["_universal_stall_count"] = stall_count

            hold_seconds = 0.0
            if common_intent == "please_hold":
                hold_seconds = requested_hold_seconds(customer_text)
                session.answers["_hold_until_epoch"] = (
                    time.time() + hold_seconds
                )
                session.answers["_hold_requested_seconds"] = hold_seconds
                session.answers["_hold_stage"] = current_stage_before
                session.answers["_hold_resume_text"] = stage_resume_prompt(
                    current_stage,
                    session.preferred_language,
                    session.variables,
                    fallback_language=str(
                        config.get("default_language") or "en-IN"
                    ),
                )

            if stall_count >= UNIVERSAL_STALL_CLOSE_TURNS:
                # The closing stage thanks the caller for an opinion this
                # caller never got to give (LOCAL-8cd27c8c9df2, 2026-10-12).
                if "closing" in (config.get("stages") or {}):
                    session.stage = "closing"
                session.ended = True
                session.transfer_required = False
                return self._bot_reply(
                    session,
                    common_intent,
                    "end_call",
                    local_universal_service_response(
                        "stall_close", session.preferred_language
                    ),
                    source="universal_stall_guard",
                    debug={
                        "current_stage_before": current_stage_before,
                        "current_stage_after": session.stage,
                        "universal_stall_count": stall_count,
                    },
                )

            bot_text = local_universal_service_response(
                (
                    "cannot_hear"
                    if common_intent == "audio_check"
                    and caller_cannot_hear
                    else common_intent
                ),
                session.preferred_language,
            )
            segments: Optional[List[Dict[str, Any]]] = None
            # audio_check needs the same ladder as social_greeting, and for
            # the same reason. Its own reply is fact-free by design ("I can
            # hear you clearly. Please go ahead."), which answers the wrong
            # half of the problem: the caller asked because HE could not hear
            # US, so "go ahead" leaves him waiting on a question he missed.
            # On LOCAL-9b0c573c17e8 he said he was on the line three times at
            # stage_cm_preference and was never told the question again.
            if common_intent in {"social_greeting", "audio_check"}:
                resume_prompt = safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                    ),
                    session.variables,
                )
                # Re-ask the question only, from the FIRST hello. The caller
                # has already heard the stage delivered; what they are missing
                # is the question. Replaying the whole stage here is what the
                # client heard as "the bot repeats its opening introduction
                # twice": this campaign's hi-IN greeting is 29 words / ~12s of
                # speech, so one "हेलो?" cost the caller a second 12s monologue
                # and most of them said "हेलो?" again into it.
                resume_prompt = stage_question_reask(resume_prompt)
                if stall_count >= 2:
                    # A second hello into a re-asked question means the caller
                    # very likely cannot hear us (one-way audio, speakerphone,
                    # traffic). Repeating the identical question a third time
                    # verbatim reads as a broken robot -- callers on the
                    # 2026-09-02 batch said "हेलो!" three times into it. Ask
                    # about audibility instead, then the short question.
                    lines = (
                        _HEARING_CHECK_FOLLOWUP
                        if stall_count >= 3
                        else _HEARING_CHECK_LINES
                    )
                    bot_text = lines.get(
                        normalize_dialogue_language(
                            session.preferred_language
                        ),
                        lines["en-IN"],
                    )
                    # So the next turn knows a bare "नहीं" answers this
                    # probe (bad line), not the stage question.
                    session.answers["_hearing_probe_pending"] = True
                if bot_text:
                    bot_text, segments = compose_reply_with_prompt(
                        bot_text,
                        resume_prompt,
                    )
                else:
                    bot_text = resume_prompt
                    segments = [resume_prompt] if resume_prompt else None
            return self._bot_reply(
                session,
                common_intent,
                "play_audio",
                bot_text,
                source="universal_intent",
                segments=segments,
                debug={
                    "current_stage_before": current_stage_before,
                    "current_stage_after": session.stage,
                    "matched_phrase": common_match.get("matched_phrase"),
                    "universal_stall_count": stall_count,
                    "hold_seconds": hold_seconds,
                },
            )

        if common_match["intent"] == "stop_dnc":
            return self._speak_stage(session, config, "stop_dnc", "stop_dnc", "universal_intent")

        if common_match["intent"] == "wrong_person":
            return self._speak_stage(session, config, "wrong_person", "wrong_person", "universal_intent")

        if common_match["intent"] == "repeat":
            repeat_prompt = safe_format(
                localized_stage_text(
                    current_stage,
                    session.preferred_language,
                ),
                session.variables,
            )
            # The first "फिर से बताइए" replays the stage in full: the caller
            # may have missed all of it. A second one means they caught the
            # preamble and lost the question, so the disclosure sentence is
            # not what they are asking for -- replaying a 20-word disclosure
            # three times is what the simulator's repeat persona heard.
            repeat_count = int(
                session.answers.get("_repeat_request_count") or 0
            )
            if str(session.answers.get("_repeat_request_stage") or "") != (
                current_stage_before
            ):
                repeat_count = 0
            repeat_count += 1
            session.answers["_repeat_request_stage"] = current_stage_before
            session.answers["_repeat_request_count"] = repeat_count
            if repeat_count >= 2:
                repeat_prompt = (
                    stage_question_reask(repeat_prompt) or repeat_prompt
                )
            return self._bot_reply(
                session,
                "repeat",
                "play_audio",
                repeat_prompt
                or session.last_bot_text
                or local_clarification(
                    session.preferred_language
                ),
                source="universal_intent",
                debug={
                    "current_stage_before": current_stage_before,
                    "current_stage_after": session.stage,
                },
            )

        if common_match["intent"] == "bot_identity":
            bot_text = local_identity_response(
                config,
                session.preferred_language,
            )
            resume_prompt = stage_resume_prompt(
                current_stage,
                session.preferred_language,
                session.variables,
                fallback_language=str(
                    config.get("default_language") or "en-IN"
                ),
            )
            bot_text, identity_segments = compose_reply_with_prompt(
                bot_text,
                resume_prompt,
            )
            return self._bot_reply(
                session,
                "bot_identity",
                "play_audio",
                bot_text,
                source="universal_intent",
                segments=identity_segments,
                debug={
                    "current_stage_before": current_stage_before,
                    "current_stage_after": session.stage,
                },
            )

        if common_match["intent"] == "transfer_request":
            if (
                current_stage_before
                == "transfer_confirmation"
                and "transfer" in stages
            ):
                return self._speak_stage(
                    session,
                    config,
                    "transfer",
                    "transfer_request",
                    "universal_intent",
                )

            session.answers[
                "_return_stage_after_transfer_decline"
            ] = current_stage_before

            target = (
                "transfer_confirmation"
                if "transfer_confirmation" in stages
                else "transfer"
            )

            return self._speak_stage(
                session,
                config,
                target,
                "transfer_request",
                "universal_intent",
            )

        # Unless this stage is the one asking when to call back. Then a
        # spoken time is the ANSWER, not a fresh request to be rung later,
        # and hijacking it loses the answer: the stage's slot stays empty
        # while callback_requested/callback_request_raw get set and the call
        # jumps to callback_request.
        #
        # This is what blocked the client's AI_VOICE_LEAD_QUALIFICATION on
        # 2026-09-08. Stage 'callback_day' asked "which day and time should
        # we call you back?", the caller replied "call tomorrow at 3 pm",
        # and nothing was recorded in 'callback_day_preference'. Reproduced
        # identically for answer_type open, binary and menu, which is why
        # all three LLM repair attempts failed to fix it and the campaign
        # was never saved -- no campaign wording can win against an intent
        # that outranks capture, because the better the wording invites a
        # spoken time, the more certainly the reply reads as this intent.
        if common_match["intent"] == "callback" and _stage_asks_for_callback(
            current_stage
        ):
            common_match = {"intent": "", "confidence": 0.0}

        # "When should we call you back?" answered with "go ahead, ask me
        # now": the caller withdrew the callback, so resume the question
        # they were diverted from instead of saving their invitation as a
        # time (LOCAL-f677a332f100, 2026-09-09).
        if _stage_asks_for_callback(current_stage) and invites_continue_now(
            customer_text
        ):
            return_stage = str(
                session.answers.pop("_callback_return_stage", "") or ""
            )
            if return_stage and return_stage in stages:
                session.answers.pop("callback_requested", None)
                session.answers.pop("callback_request_raw", None)
                return self._speak_stage(
                    session,
                    config,
                    return_stage,
                    "resume_from_callback",
                    "universal_intent",
                )

        if common_match["intent"] == "callback":
            session.answers["callback_requested"] = True
            session.answers["callback_request_raw"] = customer_text
            # Where to come back to if, at the callback-time question, the
            # caller says "go ahead now" instead of naming a time.
            session.answers["_callback_return_stage"] = current_stage_before

            route_target = (
                current_stage.get("routes") or {}
            ).get("callback")

            target = (
                route_target
                or (
                    "callback_request"
                    if "callback_request" in stages
                    else None
                )
                or (
                    "closing"
                    if "closing" in stages
                    else None
                )
            )

            if target:
                return self._speak_stage(
                    session,
                    config,
                    target,
                    "callback",
                    "universal_intent",
                )

            session.ended = True

            closing_text = (
                "कोई समस्या नहीं। हमारी टीम आपसे बाद में संपर्क करेगी। धन्यवाद।"
                if session.preferred_language == "hi-IN"
                else
                "No problem. Our team will contact you later. Thank you."
            )

            return self._bot_reply(
                session,
                "callback",
                "end_call",
                closing_text,
                source="universal_intent",
            )

        stage_choice = detect_stage_choice(
            current_stage,
            customer_text,
        )
        if (
            stage_choice is None
            and str(customer_text or "").strip().endswith(("?", "？"))
        ):
            read_back = option_read_back(
                current_stage, customer_text, session.last_bot_text,
            )
            if read_back:
                stage_choice = {**read_back, "matched_phrase": customer_text}
        if stage_choice is None and (
            (
                common_intent == "affirm"
                and len(clean_text(customer_text).split()) <= 3
                and not is_go_on_request(customer_text)
            )
            or confirms_offer(customer_text)
        ):
            offered = offered_choice(current_stage, session.last_bot_text)
            if offered:
                stage_choice = {
                    **offered,
                    "source": "confirmed_offer",
                    "matched_phrase": customer_text,
                }
        boundary = (
            numeric_boundary_choices(
                current_stage.get("choices") or {}, customer_text,
            )
            if stage_choice is None
            and str(session.preferred_language or "").startswith("hi")
            else []
        )
        if boundary:
            labels = [
                next(
                    (
                        str(p) for p in _normalize_choice_phrases(
                            (current_stage.get("choices") or {}).get(choice)
                        )
                        if any("\u0900" <= ch <= "\u097f" for ch in str(p))
                        and any(ch.isdigit() for ch in str(p))
                    ),
                    "",
                )
                for choice in boundary
            ]
            if all(labels):
                return self._bot_reply(
                    session,
                    "numeric_boundary_reask",
                    "play_audio",
                    f"माफ़ कीजिए, {labels[0]}, या {labels[1]}?",
                    source="stage_clarification",
                    debug={"current_stage_before": current_stage_before},
                )

        # "जी हां बताइए!" answers "may I go on?", not "which district are you
        # from?". On the 2026-08-29 batch a bare acknowledgement matched
        # affirm at the open district question, advanced the stage without
        # capturing anything, and the caller then named their district one
        # turn late -- so "सुलतानपुर" was recorded as the grievance channel and
        # every later answer was shifted by one question. Only 2 of 26 calls
        # reached closing. Hold the stage instead and ask again.
        if (
            stage_choice
            and canonical_intent(stage_choice.get("intent")) in {
                "affirm",
                "negate",
            }
            and stage_expects_spoken_value(current_stage)
            and not free_text_is_substantive(customer_text)
        ):
            logger.info(
                "ACK_NOT_ANSWER stage=%s intent=%s text=%r",
                session.stage,
                stage_choice.get("intent"),
                customer_text[:80],
            )
            stage_choice = None

        elif (
            stage_choice
            and canonical_intent(stage_choice.get("intent")) in {
                "affirm",
                "negate",
            }
            and not free_text_is_substantive(customer_text)
        ):
            # Same shape of reply, but the stage was not judged to want a
            # value. Record the stage shape so a batch can say why.
            logger.info(
                "ACK_GUARD_SKIP stage=%s action=%r capture=%r choices=%s "
                "text=%r",
                session.stage,
                current_stage.get("action"),
                current_stage.get("capture"),
                list((current_stage.get("choices") or {}).keys()),
                customer_text[:60],
            )

        campaign_match = detect_campaign_intent(
            config,
            customer_text,
        )

        routes = current_stage.get(
            "routes"
        ) or {}

        capture_key = current_stage.get(
            "capture"
        )

        action = str(
            current_stage.get("action")
            or "speak"
        )

        intent_match = common_match

        if common_match["intent"] not in SAFETY_INTENTS:
            if stage_choice:
                intent_match = {
                    "intent": stage_choice["intent"],
                    "confidence": stage_choice["confidence"],
                    "priority": 95,
                    "source": stage_choice["source"],
                    "matched_phrase": stage_choice["matched_phrase"],
                }

            elif campaign_match["intent"] != "unknown":
                intent_match = campaign_match

        intent = canonical_intent(
            intent_match.get("intent")
        )

        # Answer configured FAQs without calling Gemini.
        faq_hit = detect_campaign_faq(
            config,
            customer_text,
        )

        if faq_hit:
            answer = safe_format(
                localized_faq_text(
                    faq_hit.get("item") or {},
                    session.preferred_language,
                ),
                session.variables,
            )

            resume_prompt = safe_format(
                localized_stage_text(
                    current_stage,
                    session.preferred_language,
                ),
                session.variables,
            )
            answer, answer_segments = compose_reply_with_prompt(
                answer,
                resume_prompt,
            )

            return self._bot_reply(
                session,
                faq_hit["key"],
                "play_audio",
                answer,
                source=faq_hit["source"],
                segments=answer_segments,
                debug={
                    "current_stage_before": current_stage_before,
                    "matched_phrase": faq_hit.get(
                        "matched_phrase"
                    ),
                    "current_stage_after": session.stage,
                },
            )

        # Route classification is disabled by default for predictable,
        # low-latency calls. It can be enabled explicitly for UAT.
        # ----------------------------------------------------------
        # SMART GEMINI FALLBACK
        #
        # Runtime priority:
        #
        #   1. universal/common local intent
        #   2. stage choice
        #   3. campaign local intent
        #   4. configured FAQ
        #   5. Gemini intent classification
        #   6. Gemini grounded answer
        #
        # Gemini classification is reached ONLY when all deterministic
        # local matching above has failed.
        # ----------------------------------------------------------
        gemini_route_classification_enabled = (
            os.getenv(
                "ENABLE_GEMINI_ROUTE_CLASSIFICATION",
                "true",
            ).strip().lower()
            in {"1", "true", "yes", "on"}
        )

        # A reply naming SEVERAL menu options, before any model sees it.
        # The guards upstream rightly refuse to pick one, but what followed
        # was worse than picking: on LOCAL-b53486471999 (2026-09-09) the
        # model told the caller it had understood that महंगाई, बेरोजगारी
        # and शिक्षा were her main issues -- then read the full four-option
        # menu again, twice. A human asks the tie-break question instead,
        # narrowed to what the caller actually said. Once per stage: a
        # caller who answers the tie-break with another list falls through
        # to the normal ladder, and the re-ask cap moves the survey on.
        # Side talk: the caller is telling someone in the room something.
        # A human interviewer waits, then says once that she is still on
        # the line; she neither answers the remark nor re-reads the question
        # at it. Shares the noise ladder's counter so the third event still
        # closes politely (NOISE_CLOSE).
        if intent == "unknown" and looks_like_side_talk(
            current_stage, customer_text
        ):
            noise_stage = str(session.answers.get("_noise_event_stage") or "")
            noise_count = int(session.answers.get("_noise_event_count") or 0)
            if noise_stage != current_stage_before:
                noise_count = 0
            noise_count += 1
            session.answers["_noise_event_stage"] = current_stage_before
            session.answers["_noise_event_count"] = noise_count
            logger.info(
                "SIDE_TALK call_id=%s stage=%s event=%d text=%r",
                session.call_id,
                current_stage_before,
                noise_count,
                str(customer_text)[:80],
            )
            if noise_count >= 3:
                session.answers["_ended_reason"] = "no_usable_audio"
                return self._speak_stage(
                    session,
                    config,
                    "closing",
                    "no_usable_audio",
                    "noise_policy",
                    debug={
                        "current_stage_before": current_stage_before,
                        "noise_event_count": noise_count,
                    },
                )
            if noise_count == 1:
                # Nothing said: the pending question stays pending and the
                # idle nudge takes over if the room stays busy.
                return self._response(
                    session,
                    "side_talk_wait",
                    "listen",
                    "",
                    source="noise_policy",
                    debug={
                        "current_stage_before": current_stage_before,
                        "noise_event_count": noise_count,
                    },
                )
            resume_prompt = stage_question_reask(
                safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                        fallback_language=str(
                            config.get("default_language") or "en-IN"
                        ),
                    ),
                    session.variables,
                )
            ).strip()
            resume_text, resume_segments = compose_reply_with_prompt(
                side_talk_resume_line(session.preferred_language),
                resume_prompt,
            )
            return self._bot_reply(
                session,
                "side_talk_resume",
                "play_audio",
                resume_text,
                source="noise_policy",
                segments=resume_segments,
                debug={
                    "current_stage_before": current_stage_before,
                    "noise_event_count": noise_count,
                },
            )

        if (
            intent == "unknown"
            and session.answers.get("_pick_one_stage") != current_stage_before
        ):
            named_options = detect_named_options(
                current_stage, customer_text
            )
            if (
                len(named_options) >= 2
                and capture_key
                and stage_allows_multiple(current_stage)
            ):
                # A "which problem" question answered with two problems is
                # answered. Every named option is kept (first named as the
                # column value, all of them in __all), acknowledged in one
                # short line, and the survey moves on -- no tie-break.
                primary = str(named_options[0]["choice"])
                all_named = [str(item["choice"]) for item in named_options]
                session.answers[str(capture_key)] = primary
                session.answers[f"{capture_key}__raw"] = customer_text
                # A string, not a list: every exporter treats answers as
                # scalar columns.
                session.answers[f"{capture_key}__all"] = ",".join(all_named)
                next_stage = routes.get(primary) or current_stage.get("next")
                logger.info(
                    "MULTI_CAPTURE call_id=%s stage=%s choices=%s text=%r",
                    session.call_id,
                    current_stage_before,
                    all_named,
                    str(customer_text)[:80],
                )
                if next_stage:
                    return self._speak_stage(
                        session,
                        config,
                        str(next_stage),
                        intent=primary,
                        source="stage_choice_multi",
                        lead_in=multi_capture_ack_line(
                            session.preferred_language,
                            [item["phrase"] for item in named_options],
                        ),
                        debug={
                            "current_stage_before": current_stage_before,
                            "captured_key": capture_key,
                            "captured_value": primary,
                            "captured_all": all_named,
                        },
                    )
            if len(named_options) >= 2:
                session.answers["_pick_one_stage"] = current_stage_before
                session.answers["_last_unknown_stage"] = (
                    current_stage_before
                )
                session.answers["_repeated_unknown_count"] = (
                    int(
                        session.answers.get("_repeated_unknown_count") or 0
                    ) + 1
                )
                return self._bot_reply(
                    session,
                    "pick_one",
                    "listen_again",
                    pick_one_line(
                        session.preferred_language,
                        [item["phrase"] for item in named_options],
                    ),
                    source="stage_disambiguation",
                    debug={
                        "current_stage_before": current_stage_before,
                        "named_options": [
                            item["choice"] for item in named_options
                        ],
                    },
                )

        should_classify_route = (
            gemini_route_classification_enabled
            and intent == "unknown"
            and bool(customer_text.strip())
        )
        gemini_unavailable = False

        if should_classify_route:
            # Intent memory first: a confident Gemini resolution of this
            # same (or token-reordered) utterance on an earlier call is
            # replayed from the in-memory cache, skipping the 3-4s LLM
            # round-trip entirely. Cache-only, so a miss costs nothing.
            semantic_match = intent_memory.lookup(
                session.campaign_id,
                customer_text,
            )

            if semantic_match is None:
                semantic_match = gemini_classify_turn(
                    config,
                    current_stage_before,
                    current_stage,
                    customer_text,
                    session.preferred_language,
                )
                gemini_unavailable = bool(
                    semantic_match
                    and semantic_match.get("source") == "gemini_unavailable"
                )

            if semantic_match:
                # The classifier answers in two fields: "intent" for
                # universal intents and "choice" for the stage's own menu
                # options -- and its validator scrubs stage choices OUT of
                # "intent". This caller read only "intent", so a menu
                # answer the model resolved correctly was discarded every
                # time: on LOCAL-7c138c6ab698 (2026-09-09, the first run
                # with the flag on) "थोड़ी संतोष थोड़ी, थोड़ी संतोष" came
                # back choice=thode_santusht, was dropped here, and the
                # caller was re-asked until he gave up. The choice field
                # is the more specific answer, so it wins when present.
                semantic_intent = canonical_intent(
                    semantic_match.get("choice")
                    or semantic_match.get("intent")
                )

                # Build the list of intents that the LOCAL runtime
                # actually knows how to execute.
                known_local_intents = {
                    "affirm",
                    "negate",
                    "callback",
                    "not_interested",
                    "transfer_request",
                    "repeat",
                    "bot_identity",
                    "wrong_person",
                    "stop_dnc",
                    *[
                        canonical_intent(name)
                        for name in (
                            config.get("local_intents")
                            or {}
                        )
                    ],
                    *[
                        canonical_intent(name)
                        for name in routes.keys()
                    ],
                }

                # Stage choices are also valid local runtime intents.
                choices = current_stage.get("choices") or {}

                if isinstance(choices, dict):
                    known_local_intents.update(
                        canonical_intent(name)
                        for name in choices.keys()
                    )

                # "चुप रे हां!" at the consent question came back negate and
                # ended the call (LOCAL-c382254fac7b, 2026-10-09): the caller
                # hushed someone in the room and said yes to us. A plain yes
                # with no negating word is not overruled. The reverse is
                # left to the model: "नहीं नहीं, बोलिए" is a yes that the
                # words alone would misread.
                if (
                    semantic_intent == "negate"
                    and infer_answer_type(current_stage) == "binary"
                    and binary_polarity(customer_text) == "affirm"
                ):
                    logger.info(
                        "GEMINI_NEGATE_OVERRULED call_id=%s stage=%s text=%r",
                        session.call_id,
                        current_stage_before,
                        customer_text[:60],
                    )
                    semantic_intent = "affirm"

                if (
                    infer_answer_type(current_stage) == "menu"
                    and semantic_intent in {
                        canonical_intent(name) for name in (
                            current_stage.get("choices") or {}
                        )
                    }
                    and reply_fits_several_options(current_stage, customer_text)
                ):
                    logger.info(
                        "GEMINI_CHOICE_UNDECIDABLE call_id=%s stage=%s "
                        "choice=%s text=%r",
                        session.call_id,
                        current_stage_before,
                        semantic_intent,
                        customer_text[:60],
                    )
                    semantic_intent = "unknown"

                # Gemini is allowed to SELECT only an existing local
                # intent. It cannot create an arbitrary runtime route.
                if (
                    semantic_intent
                    and semantic_intent != "unknown"
                    and semantic_intent
                    in known_local_intents
                ):
                    resolved_source = (
                        "intent_memory"
                        if semantic_match.get("source")
                        == "intent_memory"
                        else "gemini_intent_to_local"
                    )

                    if resolved_source == "gemini_intent_to_local":
                        # Remember this resolution so the next caller who
                        # says the same thing routes locally. learn() holds
                        # the guardrails (whitelist, confidence floor,
                        # token minimum, per-campaign cap, kill switch).
                        intent_memory.learn(
                            session.campaign_id,
                            customer_text,
                            semantic_intent,
                            float(
                                semantic_match.get("confidence", 0.0)
                                or 0.0
                            ),
                        )

                    intent_match = {
                        **semantic_match,
                        "intent": semantic_intent,
                        "source": resolved_source,
                        "matched_phrase": customer_text,
                    }

                    intent = semantic_intent

                    # If Gemini classified the utterance as one of the
                    # current stage choices, treat it exactly as a local
                    # stage-choice match.
                    #
                    # Except when the utterance is a plain affirmation or
                    # acknowledgement: "यस, आई एम देयर" carries no menu
                    # content, yet on 2026-09-05 the classifier mapped it
                    # to "difficult" and the survey stored a fabricated
                    # answer. A bare yes cannot pick one of three options;
                    # the local matchers already refuse it, and the model
                    # must not get authority they were denied.
                    semantic_menu_veto = (
                        infer_answer_type(current_stage) == "menu"
                        and (
                            is_leading_affirmation(customer_text)
                            or reply_is_ack_only(customer_text)
                        )
                        and not _utterance_names_semantic_choice(
                            current_stage.get("choices") or {},
                            semantic_intent,
                            customer_text,
                        )
                        and not _choice_is_affirmative(
                            current_stage.get("choices") or {},
                            semantic_intent,
                        )
                    )
                    # A reply that ends as a question is the caller asking,
                    # not answering -- the same contract detect_stage_choice
                    # enforces on the phrase-bank path, with the same
                    # vocative-echo rescue. The model path lacked it: on
                    # LOCAL-301f00efa1a4 (2026-09-10) "कोई और तो कौन है हम
                    # तो?" -- the caller asking WHO ELSE there is -- was
                    # classified choice=other and stored as her CM
                    # preference. Vetoed, the utterance flows to the
                    # grounded-answer path, which is the reply a question
                    # deserves.
                    if (
                        not semantic_menu_veto
                        and semantic_match.get("choice")
                        and str(customer_text or "")
                        .strip()
                        .endswith(("?", "？"))
                    ):
                        _q_words = clean_text(
                            normalize_short_confirmation(customer_text)
                        ).split()
                        while (
                            _q_words
                            and _q_words[-1] in _TRAILING_VOCATIVES
                        ):
                            _q_words.pop()
                        if not _exact_option_echo(
                            current_stage.get("choices") or {},
                            " ".join(_q_words),
                        ):
                            logger.info(
                                "SEMANTIC_QUESTION_VETO call_id=%s "
                                "stage=%s semantic_intent=%s text=%r",
                                session.call_id,
                                current_stage_before,
                                semantic_intent,
                                customer_text[:60],
                            )
                            semantic_menu_veto = True
                    # A caller who says he did not follow the question is
                    # asking to hear it again. On LOCAL-451f6d8f740f
                    # (2026-09-19) the model turned "अरे, मुझे तो समझ में नहीं
                    # आ रहा है" into survey_consent=negate and the call ended
                    # 21s in, with a refusal recorded against a man who had
                    # not refused. Unlike the menu veto this is not limited
                    # to menu stages: consent is a yes/no stage and that is
                    # where the damage is worst. Vetoed to unknown, the
                    # utterance spends the stage clarify budget and the
                    # question is asked again.
                    if (
                        not semantic_menu_veto
                        and semantic_intent in _CONFUSION_VETOED_INTENTS
                        and looks_like_first_person_confusion(customer_text)
                    ):
                        logger.info(
                            "SEMANTIC_CONFUSION_VETO call_id=%s stage=%s "
                            "semantic_intent=%s text=%r",
                            session.call_id,
                            current_stage_before,
                            semantic_intent,
                            customer_text[:60],
                        )
                        semantic_confusion_veto = True
                    else:
                        semantic_confusion_veto = False
                    # The model may not read a bare polite "जी" as a yes when
                    # the local grammar has ruled the tail incoherent. On
                    # LOCAL-5b9feb0dbbc5 (2026-09-19) the batch net rendered
                    # a noisy greeting reply as "जी, मार्च का जो है। आपका";
                    # the जी-guard stopped the local affirm, and Gemini then
                    # made the identical one-syllable guess through this
                    # path and confirmed the caller's identity anyway.
                    # Vetoed, the reply spends the clarify budget and the
                    # identity question is asked again.
                    if (
                        not semantic_menu_veto
                        and not semantic_confusion_veto
                        and canonical_intent(semantic_intent) == "affirm"
                        and weak_ji_uncorroborated(
                            clean_text(customer_text).split()
                        )
                    ):
                        logger.info(
                            "SEMANTIC_JI_VETO call_id=%s stage=%s "
                            "semantic_intent=%s text=%r",
                            session.call_id,
                            current_stage_before,
                            semantic_intent,
                            customer_text[:60],
                        )
                        semantic_confusion_veto = True
                    if (
                        not semantic_menu_veto
                        and semantic_match.get("choice")
                        and infer_answer_type(current_stage) == "menu"
                        and not _utterance_names_semantic_choice(
                            current_stage.get("choices") or {},
                            semantic_intent,
                            customer_text,
                        )
                        and answers_another_question(
                            config, current_stage_before, customer_text
                        )
                    ):
                        logger.info(
                            "SEMANTIC_CROSS_STAGE_VETO call_id=%s stage=%s "
                            "semantic_intent=%s text=%r",
                            session.call_id,
                            current_stage_before,
                            semantic_intent,
                            customer_text[:60],
                        )
                        semantic_menu_veto = True
                    if semantic_menu_veto:
                        logger.info(
                            "SEMANTIC_MENU_VETO call_id=%s stage=%s "
                            "semantic_intent=%s text=%r",
                            session.call_id,
                            current_stage_before,
                            semantic_intent,
                            customer_text[:60],
                        )
                    if semantic_menu_veto or semantic_confusion_veto:
                        intent = "unknown"
                        intent_match = {
                            "intent": "unknown",
                            "confidence": 0.0,
                            "priority": 0,
                            "source": (
                                "semantic_confusion_veto"
                                if semantic_confusion_veto
                                else "semantic_menu_veto"
                            ),
                            "matched_phrase": customer_text,
                        }
                    if not (
                        semantic_menu_veto or semantic_confusion_veto
                    ) and (
                        isinstance(choices, dict)
                        and semantic_intent
                        in {
                            canonical_intent(name)
                            for name in choices.keys()
                        }
                    ):
                        matched_choice_name = next(
                            (
                                str(name)
                                for name in choices.keys()
                                if canonical_intent(name)
                                == semantic_intent
                            ),
                            semantic_intent,
                        )

                        raw_choice = choices.get(
                            matched_choice_name
                        )

                        choice_route = None

                        if isinstance(raw_choice, dict):
                            choice_route = (
                                raw_choice.get("next")
                                or raw_choice.get("route")
                            )

                        stage_choice = {
                            "choice": semantic_intent,
                            "intent": semantic_intent,
                            "confidence": semantic_match.get(
                                "confidence",
                                0.0,
                            ),
                            "source": resolved_source,
                            "matched_phrase": customer_text,
                            "route": (
                                _safe_name(
                                    choice_route,
                                    str(choice_route),
                                )
                                if choice_route
                                else None
                            ),
                        }

                else:
                    # Keep the intent unknown so the customer reaches
                    # the final grounded-answer fallback below.
                    intent_match = {
                        "intent": "unknown",
                        "confidence": semantic_match.get(
                            "confidence",
                            0.0,
                        ),
                        "priority": 0,
                        "source": "gemini_intent_unmapped",
                        "matched_phrase": customer_text,
                    }

                    intent = "unknown"

        # ----------------------------------------------------------
        # LOCAL APPROVED BUSINESS ANSWER FAST PATH
        #
        # Works for BOTH:
        #
        #   direct campaign phrase match
        #   Gemini classifier -> existing campaign intent
        #
        # If an approved answer exists in campaign YAML, use it
        # immediately. Do not make a second Gemini generation call.
        # ----------------------------------------------------------
        local_intent_def = (
            config.get("local_intents")
            or {}
        ).get(intent)

        if isinstance(
            local_intent_def,
            dict,
        ):
            local_answer = (
                localized_local_intent_answer(
                    local_intent_def,
                    session.preferred_language,
                    fallback_language=str(
                        config.get(
                            "default_language"
                        )
                        or "en-IN"
                    ),
                )
            )

            if local_answer:
                local_answer = safe_format(
                    local_answer,
                    session.variables,
                ).strip()

                resume_after_answer = bool(
                    local_intent_def.get(
                        "resume_after_answer",
                        True,
                    )
                )

                if resume_after_answer:
                    resume_prompt = stage_resume_prompt(
                        current_stage,
                        session.preferred_language,
                        session.variables,
                        fallback_language=str(
                            config.get("default_language") or "en-IN"
                        ),
                    )

                    # Append only when it is genuinely a
                    # different pending conversation prompt.
                    (
                        local_answer,
                        local_answer_segments,
                    ) = compose_reply_with_prompt(
                        local_answer,
                        resume_prompt,
                    )
                else:
                    local_answer_segments = [local_answer]

                return self._bot_reply(
                    session,
                    intent,
                    "play_audio",
                    local_answer,
                    source=(
                        intent_match.get(
                            "source",
                            "campaign_local_answer",
                        )
                    ),
                    segments=local_answer_segments,
                    debug={
                        "current_stage_before": (
                            current_stage_before
                        ),
                        "detected_intent": intent,
                        "matched_source": (
                            intent_match.get(
                                "source"
                            )
                        ),
                        "matched_phrase": (
                            intent_match.get(
                                "matched_phrase",
                                "",
                            )
                        ),
                        "local_answer_used": True,
                        "resume_after_answer": (
                            resume_after_answer
                        ),
                        "current_stage_after": (
                            session.stage
                        ),
                    },
                )

        captured_value: Optional[str] = None
        selected_next_stage: Optional[str] = None

        if stage_choice:
            captured_value = stage_choice["choice"]
            selected_next_stage = stage_choice.get("route")
            if not selected_next_stage:
                selected_next_stage = routes.get(stage_choice["choice"])
            # A choice name is the answer for a MENU. A callback stage's
            # "choices" are sample TIME phrasings the compiler emits, all in
            # one bucket named after the next stage -- so this stored
            # callback_time="callback_saved" while the caller's actual words
            # sat in __raw (2026-09-10 simulation replay of
            # LOCAL-54f50873605b). The caller's own words are the time.
            if action == "capture_callback" or _stage_asks_for_callback(
                current_stage
            ):
                captured_value = customer_text
            # A universal yes/no match arrives canonical ("affirm"), but
            # campaigns often name their buckets "yes"/"no" and route them
            # separately: storing "affirm" mixed two spellings in one data
            # column and routes.get("affirm") missed the campaign's own
            # "yes" route (DIGITAL_BANKING, 2026-09-04).
            if captured_value in {"affirm", "negate"}:
                bucket = _campaign_bucket_for_intent(
                    current_stage, captured_value
                )
                if bucket:
                    captured_value = bucket
                    if selected_next_stage is None:
                        selected_next_stage = routes.get(bucket)

        # What this question can legitimately be answered with. Capture used
        # to ignore it, so any reply that survived the junk filters was
        # written into whichever slot the call happened to be sitting on. The
        # 2026-09-04 client transcript stored "अंडे" (eggs) as whether an SMS
        # arrived, "मध्य प्रदेश" as whether a grievance number was received,
        # and a bare "जी" as the grievance *channel*. Wrong answers are worse
        # than missing ones: they are indistinguishable from real data in the
        # client's results.
        answer_type = (
            infer_answer_type(current_stage) if capture_key else ""
        )

        # A bare "हां" does not answer "portal, seva kendra, or district
        # officer?". Refusing to store it is only half the job: the turn also
        # has to be treated as unroutable, or the call neither advances nor
        # counts the failure, and the same clarification plays forever.
        # Routing it through the unknown guard reuses the rotation, the
        # grounded-answer path and the polite close.
        if (
            capture_key
            and answer_type == "menu"
            and intent in {"affirm", "negate"}
            and not stage_choice
        ):
            intent = "unknown"

        # A caller who does not know the answer, twice, on a question whose
        # options do not include not knowing. Asking a third time is the one
        # thing that cannot help, so the survey records that the answer is
        # not known -- which is true, and useful -- and moves on.
        dont_know_advance = ""
        if (
            capture_key
            and answer_type in {"menu", "binary"}
            and not stage_choice
            and is_dont_know(customer_text)
            and not stage_has_dont_know_bucket(current_stage)
        ):
            attempts_key = f"_dont_know_{current_stage_before}"
            attempts = int(session.answers.get(attempts_key) or 0) + 1
            session.answers[attempts_key] = attempts
            if attempts >= DONT_KNOW_ATTEMPTS_BEFORE_ADVANCE:
                dont_know_advance = survey_advance_stage(current_stage) or ""
                logger.info(
                    "DONT_KNOW_ADVANCE call_id=%s stage=%s slot=%s "
                    "attempts=%s next=%s",
                    session.call_id,
                    current_stage_before,
                    capture_key,
                    attempts,
                    dont_know_advance or "-",
                )

        # A caller saying the question does not apply to them. No second
        # attempt, unlike not-knowing: re-asking a first-time voter which
        # party he voted for last time is the one thing that cannot work, and
        # on LOCAL-9b0c573c17e8 it was done five times.
        #
        # Gated on intent == "unknown" and on no stage_choice, so this is the
        # last local option before the model rather than a competing one.
        # Every real answer path -- the stage's phrase bank, a common intent,
        # a mid-sentence yes/no -- has already had its turn and declined, so
        # this cannot take a question away from an answer that fits it. That
        # ordering also leaves "कभी नहीं" to binary_polarity on a yes/no
        # question, where never-having-done-it IS the no.
        not_applicable_bucket = ""
        not_applicable_advance = ""
        not_applicable_value = ""
        if (
            capture_key
            and answer_type in {"menu", "binary"}
            and not stage_choice
            and intent == "unknown"
        ):
            if is_not_applicable(customer_text):
                not_applicable_value = "not_applicable"
            elif (
                answer_type == "menu"
                and stage_asks_about_problems(current_stage)
                and is_all_well(customer_text)
            ):
                # "Which problem is biggest?" answered with "there is no
                # problem". Recorded distinctly: no-issue is a finding, not
                # a failure to apply (LOCAL-895ebc5d37d4, 2026-09-09).
                not_applicable_value = "no_issue"
        if not_applicable_value:
            not_applicable_bucket = (
                not_applicable_bucket_name(current_stage) or ""
            )
            not_applicable_advance = (
                (
                    routes.get(not_applicable_bucket)
                    if not_applicable_bucket
                    else None
                )
                or survey_advance_stage(current_stage)
                or ""
            )
            logger.info(
                "NOT_APPLICABLE_ADVANCE call_id=%s stage=%s slot=%s "
                "bucket=%s next=%s text=%r",
                session.call_id,
                current_stage_before,
                capture_key,
                not_applicable_bucket or "-",
                not_applicable_advance or "-",
                str(customer_text)[:60],
            )

        # A callback stage's other routes (agent, "is this genuine", DNC) are
        # side exits, not rival answers, so a reply that reads as a time
        # cannot misroute the call by being captured.
        callback_time_reply = bool(
            (
                action == "capture_callback"
                or _stage_asks_for_callback(current_stage)
            )
            and looks_like_callback_time(customer_text)
        )
        free_text_usable = bool(
            action in {"capture_answer", "capture_callback"}
            and clean_text(customer_text)
            and not looks_like_customer_question(customer_text)
            and free_text_is_substantive(customer_text)
            and (
                callback_time_reply
                or free_text_answer_is_safe(current_stage, routes)
            )
            and intent not in SAFETY_INTENTS
        )

        if capture_key and captured_value is None:
            if dont_know_advance:
                # Recorded as not known rather than left blank: a blank slot
                # reads as "never asked", and the client needs to see that
                # the question was put and the caller could not answer it.
                captured_value = "unknown"
                selected_next_stage = dont_know_advance
            elif intent in {"affirm", "negate"}:
                # A yes/no is an answer to a yes/no question, not to "which
                # of these three?". A bare "जी" was stored as the grievance
                # *channel*.
                if answer_type != "menu":
                    # Stored under the campaign's own bucket name when one
                    # exists (see the stage_choice branch above).
                    bucket = _campaign_bucket_for_intent(
                        current_stage, intent
                    )
                    captured_value = bucket or intent
                    if bucket and selected_next_stage is None:
                        selected_next_stage = routes.get(bucket)
            elif intent != "unknown" and intent not in SAFETY_INTENTS:
                # A matched choice name is the answer for a MENU. A callback
                # stage's "choices" are sample TIME phrasings the compiler
                # emits ("kal subah gyarah baje..."), all in one bucket named
                # after the next stage -- so storing the bucket name filed
                # callback_time="callback_saved" while the caller's actual
                # words sat in __raw (2026-09-10 simulation replay of
                # LOCAL-54f50873605b). The caller's own words are the time.
                if action == "capture_callback" or _stage_asks_for_callback(
                    current_stage
                ):
                    captured_value = customer_text
                    if not looks_like_callback_time(customer_text):
                        session.answers[
                            f"{capture_key}__unvalidated"
                        ] = True
                else:
                    captured_value = intent
            elif answer_type == "binary" and binary_polarity(customer_text):
                # A yes/no question whose answer carried the polarity in the
                # middle of the sentence. Without this the stage re-asked
                # itself after the model had already answered it correctly,
                # and the data only landed because the caller repeated
                # herself.
                polarity = binary_polarity(customer_text)
                bucket = _campaign_bucket_for_intent(current_stage, polarity)
                captured_value = bucket or polarity
                if selected_next_stage is None:
                    selected_next_stage = routes.get(
                        bucket or polarity
                    ) or routes.get(polarity)
            elif not_applicable_advance:
                # Stored, not left blank: an empty slot reads as "never
                # asked", and never having voted is a finding the client
                # wants to be able to count.
                captured_value = not_applicable_bucket or not_applicable_value
                selected_next_stage = not_applicable_advance
            elif free_text_usable and answer_type not in {"binary", "menu"}:
                # Open questions take the caller's own words. Binary and menu
                # questions have a fixed answer space, and text that matched
                # neither did not answer them.
                # A callback time is NEAR-free text -- "kal subah", "after
                # six" -- but it must at least look like a time or an
                # availability: on LOCAL-54f50873605b (2026-09-09) a child
                # said "पटिया" and that word was saved as the callback time.
                # A junk time goes through the same one-re-ask-then-flag
                # path as every other structured slot.
                is_callback_slot = (
                    action == "capture_callback"
                    or _stage_asks_for_callback(current_stage)
                )
                answer_format = (
                    FREE
                    if is_callback_slot
                    else stage_answer_format(current_stage, str(capture_key))
                )
                if answer_format == FREE and (
                    not is_callback_slot
                    or looks_like_callback_time(customer_text)
                ):
                    captured_value = customer_text
                else:
                    # A slot holding a structured value takes the value out
                    # of the sentence, not the sentence. The client's
                    # postal_code held "जी जी, समझ गया समझ गया। पोस्टल कोड है
                    # 201304।" and his geyser_capacity held "यहां तक।", which
                    # is not an answer at all -- and accepting it advanced the
                    # stage, so his real capacity ("20 litre") was filed as
                    # the quantity and every field after it shifted by one
                    # (2026-09-08).
                    extracted = (
                        None
                        if answer_format == FREE
                        else extract_answer(answer_format, customer_text)
                    )
                    if extracted is not None:
                        captured_value = extracted
                    else:
                        # Leaving it unset makes the stage ask again. The
                        # budget is what keeps that from becoming the loop
                        # the client kept hitting: once it runs out the words
                        # are stored, flagged for review, and the call moves
                        # on rather than trapping the caller.
                        retry_key = f"_format_retries_{capture_key}"
                        retries = int(
                            session.answers.get(retry_key) or 0
                        ) + 1
                        session.answers[retry_key] = retries
                        logger.info(
                            "ANSWER_FORMAT_REJECT call_id=%s stage=%s "
                            "slot=%s format=%s attempt=%s text=%r",
                            session.call_id,
                            session.stage,
                            capture_key,
                            answer_format,
                            retries,
                            str(customer_text)[:60],
                        )
                        if retries > ANSWER_FORMAT_MAX_RETRIES:
                            captured_value = customer_text
                            session.answers[
                                f"{capture_key}__unvalidated"
                            ] = True

        if (
            intent == "not_interested"
            and capture_key
            and captured_value is None
            and selected_next_stage is None
            and "dont_know" in (current_stage.get("choices") or {})
            and withholds_answer(customer_text)
            and detect_common_intent(customer_text).get("intent")
            != "not_interested"
        ):
            logger.info(
                "QUESTION_WITHHELD call_id=%s stage=%s text=%r",
                session.call_id,
                current_stage_before,
                str(customer_text)[:80],
            )
            intent = "dont_know"
            captured_value = "dont_know"
            selected_next_stage = routes.get("dont_know") or current_stage.get(
                "next"
            )

        if capture_key and captured_value is not None:
            session.answers[str(capture_key)] = captured_value
            session.answers[f"{capture_key}__raw"] = customer_text
        elif capture_key and free_text_usable:
            # Keep what was said for later analysis without letting it pose
            # as the answer. The slot stays empty, which reads as "no answer"
            # rather than as a wrong one.
            session.answers[f"{capture_key}__raw"] = customer_text

        if selected_next_stage is None:
            selected_next_stage = routes.get(intent)

        # A campaign compiled before the precondition contract has no route
        # for this, and leaving it unrouted means the survey grinds on asking
        # about a grievance the caller never filed. Close the call politely
        # using whatever exit the campaign does have.
        if selected_next_stage is None and intent == "precondition_denied":
            selected_next_stage = safe_terminal_stage(
                config,
                ("precondition_not_met", "closing", "not_interested"),
            )

        # No campaign routes a hang-up request, so resolve it the same way:
        # closing first, since it thanks the caller without recording them as
        # uninterested or on a do-not-call list.
        if selected_next_stage is None and intent == "end_call_request":
            stages_available = config.get("stages") or {}
            for candidate in ("closing", "not_interested", "stop_dnc"):
                if candidate in stages_available:
                    selected_next_stage = candidate
                    break

        # Declining must exit the survey. Mid-survey stages carry no
        # not_interested route, so without this the refusal fell through to
        # the stage's own `next` and the questions continued.
        if selected_next_stage is None and intent == "not_interested":
            stages_available = config.get("stages") or {}
            for candidate in ("not_interested", "closing"):
                if candidate in stages_available:
                    selected_next_stage = candidate
                    break

        if (
            current_stage_before == "transfer_confirmation"
            and intent == "negate"
        ):
            selected_next_stage = str(
                session.answers.pop("_return_stage_after_transfer_decline", "",)
                or selected_next_stage
                or "closing"
            )

        if selected_next_stage is None and capture_key and captured_value is not None:
            selected_next_stage = current_stage.get("next")

        # The caller has already asked to be called back; the exact time is a
        # nicety. Interrogating a busy caller for one -- the simulator's
        # callback persona answered "ठीक है" and was asked again -- is worse
        # than recording the request without a time.
        #
        # But not before ONE more try: this rule used to advance on the very
        # first junk answer, so the child's "पटिया" (LOCAL-54f50873605b,
        # 2026-09-09) sailed past the time validation into "हमने आपका समय
        # नोट कर लिया है" -- a claimed note with an empty slot. One re-ask is
        # the same budget every structured slot gets; after it the call
        # moves on and the raw words are stored flagged for review.
        if (
            selected_next_stage is None
            and action == "capture_callback"
            and current_stage.get("next")
        ):
            reask_pending = (
                capture_key
                and captured_value is None
                and int(
                    session.answers.get(
                        f"_format_retries_{capture_key}"
                    ) or 0
                ) <= ANSWER_FORMAT_MAX_RETRIES
            )
            if not reask_pending:
                selected_next_stage = str(current_stage.get("next"))

        # A "no" at the identity question hangs up. On the 2026-10-16 17:04
        # batch 17 calls ended this way and 11 callers then said हाँ/हेलो
        # into the goodbye: the "no" had been "कोई बात नहीं", an STT garble,
        # or a word to someone in the room. Unless the caller actually said
        # the person is not there, the question is asked once more; a
        # second no ends the call as before. Universal wrong_person phrases
        # ("उनकी पत्नी बोल रही हूं") never reach here -- they end directly.
        if (
            selected_next_stage == "wrong_person"
            and not explicit_wrong_person(customer_text)
            and not session.answers.get("_identity_confirm_asked")
        ):
            session.answers["_identity_confirm_asked"] = True
            question = stage_question_reask(session.last_bot_text or "")
            logger.info(
                "IDENTITY_CONFIRM_BEFORE_END call_id=%s stage=%s intent=%s "
                "text=%r",
                session.call_id,
                current_stage_before,
                intent,
                customer_text[:80],
            )
            if question:
                return self._bot_reply(
                    session,
                    "identity_confirm",
                    "play_audio",
                    f"माफ़ कीजिए, {question}",
                    source="dynamic_engine",
                    debug={"identity_confirm": True, "detected_intent": intent},
                )
            return self._speak_stage(
                session,
                config,
                current_stage_before,
                "identity_confirm",
                "dynamic_engine",
                lead_in="माफ़ कीजिए, एक बार फिर से।",
            )

        # Unknown replies must not automatically advance the stage.

        if selected_next_stage:
            return self._speak_stage(
                session,
                config,
                selected_next_stage,
                intent=intent if intent != "unknown" else "captured_answer",
                source=intent_match.get("source", "runtime"),
                debug={
                    "current_stage_before": current_stage_before,
                    "detected_intent": intent,
                    "matched_source": intent_match.get("source"),
                    "matched_phrase": intent_match.get("matched_phrase", ""),
                    "captured_key": capture_key,
                    "captured_value": captured_value,
                    "selected_next_stage": selected_next_stage,
                },
            )

        # The classifier timed out or errored. A grounded answer would be a
        # second call to the same failing backend, and "मुझे ठीक से समझ नहीं
        # आया" tells a caller who answered plainly that he was not understood:
        # he repeats himself into the same outage (2026-10-08, 20-120s
        # Gemini stalls). At a survey menu his words are kept for review and
        # the next question is asked; consent and other yes/no stages keep
        # the clarification, since advancing there would assume a yes.
        if (
            gemini_unavailable
            and intent == "unknown"
            and capture_key
            and infer_answer_type(current_stage) == "menu"
            and not campaign_purpose_answer(
                config, customer_text, session.preferred_language
            )
        ):
            # Under load the outage is a single 429, not a 20s stall: on
            # LOCAL-5d4ad7dd9930 (2026-10-16, 110 calls/min) one failed
            # classify skipped the law-and-order question outright. Read the
            # options back once -- no model needed -- and only advance if the
            # next reply fails the same way.
            _unavail_reask = options_reask(session.last_bot_text or "")
            if (
                _unavail_reask
                and session.answers.get("_gemini_unavailable_reask_stage")
                != current_stage_before
            ):
                session.answers["_gemini_unavailable_reask_stage"] = (
                    current_stage_before
                )
                logger.info(
                    "GEMINI_UNAVAILABLE_REASK call_id=%s stage=%s text=%r",
                    session.call_id,
                    current_stage_before,
                    str(customer_text)[:80],
                )
                return self._bot_reply(
                    session,
                    "gemini_unavailable_reask",
                    "play_audio",
                    _unavail_reask,
                    source="gemini_unavailable",
                    debug={"current_stage_before": current_stage_before},
                )
            advanced = advance_on_no_answer(session, config)
            if advanced:
                next_stage, _ = advanced
                session.answers[f"{capture_key}__raw"] = customer_text
                for counter in (
                    "_last_unknown_stage",
                    "_repeated_unknown_count",
                    "_grounded_answer_count",
                    "_fragment_unknown_count",
                    "_garbled_reask_done",
                ):
                    session.answers.pop(counter, None)
                logger.info(
                    "GEMINI_UNAVAILABLE_ADVANCE call_id=%s stage=%s "
                    "next=%s text=%r",
                    session.call_id,
                    current_stage_before,
                    next_stage,
                    str(customer_text)[:80],
                )
                return self._speak_stage(
                    session,
                    config,
                    next_stage,
                    "gemini_unavailable_advance",
                    "gemini_unavailable",
                    debug={
                        "current_stage_before": current_stage_before,
                        "captured_key": capture_key,
                    },
                )

        # Resolve the grounded answer before the loop guard runs. The guard used
        # to return early, which made this path unreachable once a caller had
        # been misunderstood a few times: the bot could answer off-script
        # questions right up to the moment it most needed to.
        grounded_answer: Optional[str] = None
        if intent == "unknown" and customer_text.strip():
            if not gemini_unavailable:
                grounded_answer = gemini_dynamic_answer(
                    config,
                    current_stage_before,
                    current_stage,
                    customer_text,
                    session.variables,
                    session.preferred_language,
                    spoken_lines=[
                        str(turn.get("text") or "")
                        for turn in session.transcript
                        if str(turn.get("speaker") or "").upper() == "BOT"
                    ],
                )
            # "ठीक है।" to the satisfaction question and "हां जी सर आप!" to
            # "माफ़ कीजिए, खराब?" were both judged not addressed to us on
            # LOCAL-ec676127ba21 (2026-10-10), and a clear speaker was told
            # twice that his voice was not coming through.
            if (
                grounded_answer
                and "NOISE_NOT_ADDRESSED" in grounded_answer
                and reply_speaks_to_the_question(current_stage, customer_text)
            ):
                logger.info(
                    "NOISE_SENTINEL_OVERRULED call_id=%s stage=%s text=%r",
                    session.call_id,
                    current_stage_before,
                    str(customer_text)[:80],
                )
                grounded_answer = options_reask(session.last_bot_text)
            if grounded_answer and "NOISE_NOT_ADDRESSED" in grounded_answer:
                # The model judged this speech not addressed to the bot:
                # song lyrics, TV dialogue, people talking to each other in
                # the room. Bounded ladder (behavior table agreed with the
                # client, 2026-09-10, after LOCAL-9d02b0c0718e):
                #   1st event at a stage -> one audibility check-in; the
                #       pending question stays pending instead of being
                #       replayed at a television.
                #   2nd event -> honest "voice not clear" plus the pending
                #       question, once.
                #   3rd event -> polite close; answers already given are
                #       kept and ended_reason records why.
                logger.info(
                    "NOISE_NOT_ADDRESSED call_id=%s stage=%s text=%r",
                    session.call_id,
                    current_stage_before,
                    str(customer_text)[:80],
                )
                noise_stage = str(
                    session.answers.get("_noise_event_stage") or ""
                )
                noise_count = int(
                    session.answers.get("_noise_event_count") or 0
                )
                if noise_stage != current_stage_before:
                    noise_count = 0
                noise_count += 1
                session.answers["_noise_event_stage"] = current_stage_before
                session.answers["_noise_event_count"] = noise_count

                if noise_count >= 3:
                    session.answers["_ended_reason"] = "no_usable_audio"
                    logger.info(
                        "NOISE_CLOSE call_id=%s stage=%s events=%d",
                        session.call_id,
                        current_stage_before,
                        noise_count,
                    )
                    return self._speak_stage(
                        session,
                        config,
                        "closing",
                        "no_usable_audio",
                        "noise_policy",
                        debug={
                            "current_stage_before": current_stage_before,
                            "noise_event_count": noise_count,
                        },
                    )

                if noise_count == 1:
                    # When the media layer measured substantial voiced audio
                    # this turn, the caller plainly spoke and OUR pipeline
                    # shredded it -- asking "क्या आप मेरी बात सुन पा रहे
                    # हैं?" blames them for our failure (three times to one
                    # clear speaker on LOCAL-1abc7e664dd2, 2026-09-16). Own
                    # it: apologize and re-ask. The check-in is reserved for
                    # audio that really was faint or absent.
                    voiced_hint = 0.0
                    try:
                        voiced_hint = float(
                            session.answers.get("_last_turn_voiced_ms")
                            or 0.0
                        )
                    except (TypeError, ValueError):
                        voiced_hint = 0.0
                    if voiced_hint >= 400.0:
                        # The apology alone left callers waiting for a
                        # question that never came (2026-10-09: 11s, then
                        # "दोबारा रिप्लाई कीजिए", on LOCAL-4acc09427860).
                        apology_prompt = stage_question_reask(
                            safe_format(
                                localized_stage_text(
                                    current_stage,
                                    session.preferred_language,
                                    fallback_language=str(
                                        config.get("default_language")
                                        or "en-IN"
                                    ),
                                ),
                                session.variables,
                            )
                        ).strip()
                        apology_text, apology_segments = (
                            compose_reply_with_prompt(
                                not_clear_line(session.preferred_language),
                                apology_prompt,
                            )
                        )
                        return self._bot_reply(
                            session,
                            "stt_apology",
                            "play_audio",
                            apology_text,
                            source="noise_policy",
                            segments=apology_segments,
                            debug={
                                "current_stage_before": current_stage_before,
                                "noise_event_count": noise_count,
                                "voiced_ms": voiced_hint,
                            },
                        )
                    # An affirmation right after this line answers the
                    # check-in, not the pending question (see the
                    # _audio_checkin_stage hook in handle_turn).
                    session.answers["_audio_checkin_stage"] = (
                        current_stage_before
                    )
                    return self._bot_reply(
                        session,
                        "audio_checkin",
                        "play_audio",
                        audio_checkin_line(session.preferred_language),
                        source="noise_policy",
                        debug={
                            "current_stage_before": current_stage_before,
                            "noise_event_count": noise_count,
                        },
                    )

                # Second event: the honest line; the stage question replays
                # after it via the grounded-answer resume path below.
                grounded_answer = not_clear_line(
                    session.preferred_language
                )
            elif not grounded_answer:
                # Gemini returning nothing must not mean the caller gets
                # nothing. The commonest off-script question has a
                # deterministic answer sitting in the config.
                grounded_answer = campaign_purpose_answer(
                    config,
                    customer_text,
                    session.preferred_language,
                )

        if intent == "unknown" and routes:
            last_unknown_stage = str(
                session.answers.get("_last_unknown_stage") or ""
            )
            repeated_count = int(
                session.answers.get("_repeated_unknown_count") or 0
            )
            answered_count = int(
                session.answers.get("_grounded_answer_count") or 0
            )
            fragment_count = int(
                session.answers.get("_fragment_unknown_count") or 0
            )
            if current_stage_before != last_unknown_stage:
                repeated_count = 0
                answered_count = 0
                fragment_count = 0
                session.answers.pop("_garbled_reask_done", None)

            if (
                grounded_answer
                and answered_count >= STAGE_GROUNDED_ANSWER_BUDGET
            ):
                # The caller keeps circling this stage on questions. Stop
                # answering and let the guard move the call along.
                grounded_answer = None

            # Answering a question is progress, so it must not advance the stuck
            # counter. Only turns we could not serve at all count toward it.
            if grounded_answer:
                answered_count += 1
            else:
                repeated_count += 1
                # A one-or-two-word shred is what a dropping line leaves of
                # a sentence ("महंगाई" arriving as "हां, गई।" on
                # LOCAL-76da54ce0e8b). Counted separately so the advance
                # guard below can tell a shredded caller from a rambling
                # one: a real-but-unmatched sentence is >2 tokens and keeps
                # today's behaviour.
                if len(clean_text(customer_text).split()) <= 2:
                    fragment_count += 1

            session.answers["_last_unknown_stage"] = current_stage_before
            session.answers["_repeated_unknown_count"] = repeated_count
            session.answers["_grounded_answer_count"] = answered_count
            session.answers["_fragment_unknown_count"] = fragment_count

            asked_total = repeated_count + answered_count
            if asked_total >= STAGE_REASK_MAX_TURNS:
                # About to give up on this question -- but when at least two
                # of the strikes were one-or-two-word shreds, the caller was
                # almost certainly answering into a breaking line, not
                # failing to answer. Lalit lost FOUR consecutive questions
                # this way on LOCAL-76da54ce0e8b (2026-09-12): every stage
                # burned its two clarifications on fragments like "इसमें" /
                # "हां, गई।" / "यस!" and advanced with no_answer. One honest
                # line naming the network problem plus one final re-ask is
                # bounded (once per stage, the flag below) and is the last
                # chance to record a real answer instead of a blank.
                if (
                    fragment_count >= 2
                    and not session.answers.get("_garbled_reask_done")
                    and session.answers.get("_garbled_line_events")
                ):
                    session.answers["_ended_reason"] = "bad_line"
                    session.ended = True
                    return self._bot_reply(
                        session,
                        "bad_line_close",
                        "end_call",
                        _BAD_LINE_CLOSE.get(
                            normalize_dialogue_language(
                                session.preferred_language
                            ),
                            _BAD_LINE_CLOSE["en-IN"],
                        ),
                        source="bad_line_guard",
                        debug={
                            "current_stage_before": current_stage_before,
                            "fragment_unknown_count": fragment_count,
                        },
                    )
                if (
                    fragment_count >= 2
                    and not session.answers.get("_garbled_reask_done")
                ):
                    session.answers["_garbled_reask_done"] = True
                    session.answers["_garbled_line_events"] = int(
                        session.answers.get("_garbled_line_events") or 0
                    ) + 1
                    garbled_line = _GARBLED_LINE_REASK.get(
                        normalize_dialogue_language(
                            session.preferred_language
                        ),
                        _GARBLED_LINE_REASK["en-IN"],
                    )
                    resume_prompt = stage_question_reask(
                        safe_format(
                            localized_stage_text(
                                current_stage,
                                session.preferred_language,
                                fallback_language=str(
                                    config.get("default_language")
                                    or "en-IN"
                                ),
                            ),
                            session.variables,
                        )
                    ).strip()
                    garbled_text, garbled_segments = (
                        compose_reply_with_prompt(
                            garbled_line, resume_prompt
                        )
                    )
                    return self._bot_reply(
                        session,
                        "garbled_line_reask",
                        "play_audio",
                        garbled_text,
                        source="garbled_reask",
                        segments=garbled_segments,
                        debug={
                            "current_stage_before": current_stage_before,
                            "fragment_unknown_count": fragment_count,
                            "repeated_unknown_count": repeated_count,
                            "asked_total": asked_total,
                        },
                    )
                # Move to the next question rather than ask a fourth time.
                #
                # Answering a question counted as progress, so a caller who
                # kept talking could be asked the same thing up to nine
                # times before any guard fired -- and the guard then ended
                # the call, losing every question after it. On
                # UP_Election_Survey_2026 (2026-09-09) one caller was asked
                # which local issue mattered most six times in 84 seconds
                # and hung up; the bot had already said out loud that it
                # understood him. Two callers, two hangups, one answer
                # between them.
                #
                # The reply is kept as the raw slot and the answer is
                # marked unanswered, which is the same contract as
                # advance_on_no_answer -- the client asked for exactly this
                # for silence (2026-09-08); a caller who talks but cannot
                # be matched is the same problem with more noise.
                advanced = advance_on_no_answer(session, config)
                if advanced:
                    next_stage, _ = advanced
                    session.answers.pop("_last_unknown_stage", None)
                    session.answers.pop("_repeated_unknown_count", None)
                    session.answers.pop("_grounded_answer_count", None)
                    session.answers.pop("_fragment_unknown_count", None)
                    session.answers.pop("_garbled_reask_done", None)
                    return self._speak_stage(
                        session,
                        config,
                        next_stage,
                        "unmatched_advance",
                        "unmatched_advance",
                        debug={
                            "current_stage_before": current_stage_before,
                            "asked_total": asked_total,
                            "grounded_answer_count": answered_count,
                        },
                    )

            if not grounded_answer:
                if repeated_count >= STAGE_UNKNOWN_CLOSE_TURNS:
                    return self._speak_stage(
                        session,
                        config,
                        "closing",
                        "unresolved_stage",
                        "stage_loop_guard",
                        debug={
                            "current_stage_before": current_stage_before,
                            "repeated_unknown_count": repeated_count,
                            "grounded_answer_count": answered_count,
                        },
                    )

                if repeated_count >= STAGE_UNKNOWN_CLARIFY_TURNS:
                    # Invite the caller to speak naturally. Dictating a yes/no
                    # menu is what made the bot feel like an IVR, and it failed
                    # callers whose reply was neither. The second time round
                    # the wording changes and the offer to call back is made
                    # concrete: hearing the identical sentence twice is what
                    # made the bot sound broken on the 2026-09-04 MD call.
                    second_try = (
                        repeated_count > STAGE_UNKNOWN_CLARIFY_TURNS
                    )
                    # Blaming the line is only honest when we actually got
                    # nothing. Chaitanya was told "the line does not seem
                    # clear" while STT was transcribing him perfectly
                    # (2026-09-07); to a caller who can hear himself being
                    # understood, that is the bot sounding broken.
                    repeat_ask = second_try and not customer_text.strip()
                    # The wording must still change on the second try even
                    # when we did hear them, or the bot repeats one sentence
                    # verbatim -- the stuck-record defect the flow_sim
                    # invariant guards.
                    stalled_ask = second_try and not repeat_ask
                    if session.preferred_language == "hi-IN":
                        clarification = (
                            "माफ़ कीजिए, मैं ठीक से समझ नहीं पाई। "
                            "आप अपनी बात अपने शब्दों में दोबारा कह सकते हैं, "
                            "कोई सवाल पूछ सकते हैं, "
                            "या मैं बाद में कॉल कर सकती हूँ।"
                        )
                        if repeat_ask:
                            clarification = (
                                "लगता है आवाज़ साफ़ नहीं आ रही। "
                                "अगर आप चाहें तो कहिए — मैं बाद में कॉल "
                                "करूँ, या अब कॉल समाप्त कर दूँ?"
                            )
                        elif stalled_ask:
                            clarification = (
                                "मैं इसमें आपकी मदद नहीं कर पाई। "
                                "बताइए — अगला सवाल पूछूँ, "
                                "या मैं बाद में कॉल करूँ?"
                            )
                    else:
                        clarification = (
                            "Sorry, I did not quite catch that. You can tell me "
                            "again in your own words, ask me a question, or I "
                            "can call you back later."
                        )
                        if repeat_ask:
                            clarification = (
                                "The line does not seem clear. Just tell me "
                                "-- should I call you back later, or end the "
                                "call now?"
                            )
                        elif stalled_ask:
                            clarification = (
                                "I could not help with that one. Tell me -- "
                                "should I go on to the next question, or "
                                "call you back later?"
                            )
                    return self._bot_reply(
                        session,
                        "route_clarification",
                        "play_audio",
                        clarification,
                        source="stage_loop_guard",
                        debug={
                            "current_stage_before": current_stage_before,
                            "repeated_unknown_count": repeated_count,
                            "grounded_answer_count": answered_count,
                            "current_stage_after": session.stage,
                        },
                    )

        if grounded_answer:
            # Resume with only the stage question: the caller just heard the
            # answer; re-playing the whole stage script re-introduced the bot
            # after every side question.
            resume_prompt = stage_resume_prompt(
                current_stage,
                session.preferred_language,
                session.variables,
                fallback_language=str(
                    config.get("default_language") or "en-IN"
                ),
            )

            grounded_answer = str(grounded_answer).strip()

            # The model narrows a re-ask to "the two options closest to what
            # they said" even when the reply was close to none: "हाँ", "नो,
            # कुछ नहीं" and "भैया भी" all drew "माफ़ कीजिए, बीजेपी या
            # समाजवादी पार्टी?" on LOCAL-5d95728d77cb (2026-10-14), the third
            # time at the past-vote question, dropping BSP and "कोई और".
            if (
                infer_answer_type(current_stage) == "menu"
                and str(session.preferred_language or "").startswith("hi")
            ):
                question = safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                        fallback_language=str(
                            config.get("default_language") or "en-IN"
                        ),
                    ),
                    session.variables,
                )
                full_reask = options_reask(question)
                if (
                    full_reask
                    and offers_only_some_options(grounded_answer, question)
                    and not reply_fits_several_options(
                        current_stage, customer_text
                    )
                ):
                    logger.info(
                        "GROUNDED_REASK_WIDENED call_id=%s stage=%s "
                        "model=%r text=%r",
                        session.call_id,
                        current_stage_before,
                        grounded_answer[:80],
                        str(customer_text)[:80],
                    )
                    grounded_answer = (
                        full_reask
                        if full_reask != session.last_bot_text
                        else question
                    )

            (
                grounded_answer,
                grounded_segments,
            ) = compose_reply_with_prompt(
                grounded_answer,
                resume_prompt,
            )

            return self._bot_reply(
                session,
                "gemini_grounded_answer",
                "play_audio",
                grounded_answer,
                source="gemini",
                segments=grounded_segments,
                debug={
                    "current_stage_before": current_stage_before,
                    "detected_intent": intent,
                    "matched_source": intent_match.get("source"),
                    "current_stage_after": session.stage,
                },
            )

        # A bare "हां जी" / "बोलिए" at a multiple-choice question means "go
        # on", usually said over the options. LOCAL-3af99effa743 (2026-10-09)
        # cut the satisfaction question with "हां जी!" and was told "मुझे ठीक
        # से समझ नहीं आया"; he had not answered anything. Once per stage.
        if (
            infer_answer_type(current_stage) == "menu"
            and detect_common_intent(customer_text).get("intent") == "affirm"
            and session.answers.get("_backchannel_reask_stage")
            != current_stage_before
        ):
            pending_question = stage_question_reask(
                safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                        fallback_language=str(
                            config.get("default_language") or "en-IN"
                        ),
                    ),
                    session.variables,
                )
            ).strip()
            if pending_question:
                session.answers["_backchannel_reask_stage"] = (
                    current_stage_before
                )
                return self._bot_reply(
                    session,
                    "question_reask_backchannel",
                    "play_audio",
                    pending_question,
                    source="stage_clarification",
                    debug={
                        "current_stage_before": current_stage_before,
                        "detected_intent": intent,
                    },
                )

        # "मुझे ठीक से समझ नहीं आया" with no options left Lalit repeating
        # "ठीक-ठाक" three times (LOCAL-ec676127ba21, 2026-10-10); a human
        # surveyor reads the choices back.
        if (
            infer_answer_type(current_stage) == "menu"
            and str(session.preferred_language or "").startswith("hi")
        ):
            options_line = options_reask(
                safe_format(
                    localized_stage_text(
                        current_stage,
                        session.preferred_language,
                        fallback_language=str(
                            config.get("default_language") or "en-IN"
                        ),
                    ),
                    session.variables,
                )
            )
            if options_line and options_line != session.last_bot_text:
                return self._bot_reply(
                    session,
                    "clarification",
                    "listen_again",
                    options_line,
                    source="stage_clarification",
                    debug={
                        "current_stage_before": current_stage_before,
                        "detected_intent": intent,
                    },
                )

        return self._bot_reply(
            session,
            "clarification",
            "listen_again",
            local_clarification(
                session.preferred_language,
                yes_no=bool(
                    {
                        "affirm",
                        "negate",
                    }
                    & set(routes)
                ),
                # Re-word on a repeat instead of replaying the same sentence.
                attempt=int(
                    session.answers.get("_repeated_unknown_count") or 0
                ),
                # We are here holding the caller's words, so the line worked
                # and only our comprehension failed. Blaming the audio in
                # that case reads as evasion.
                audio_suspect=not clean_text(customer_text),
            ),
            source="stage_clarification",
            debug={
                "current_stage_before": current_stage_before,
                "detected_intent": intent,
                "matched_source": intent_match.get("source"),
                "available_routes": routes,
                "current_stage_after": session.stage,
            },
        )

    def _speak_stage(
        self,
        session: CallSession,
        config: Dict[str, Any],
        stage_name: str,
        intent: str,
        source: str,
        debug: Optional[Dict[str, Any]] = None,
        lead_in: Optional[str] = None,
    ) -> Dict[str, Any]:
        """lead_in: a short line spoken ahead of the stage text, as its own
        segment so the stage still plays its prerecorded clip."""
        stages = config.get("stages") or {}
        stage_def = stages.get(stage_name)

        # A yes/no confirmation about a value this call does not have is an
        # unanswerable question: with an empty district the PM-KISAN flow
        # asked "क्या आप अपने ज़िले से हैं?" -- "are you from your district?"
        # -- which no fallback wording can rescue. Identity was already
        # confirmed by name at the greeting, and confirming an unknown value
        # verifies nothing, so such a stage is skipped along its affirm route.
        start_stage = (
            "greeting" if "greeting" in stages else next(iter(stages), "")
        )
        fallback_language = str(
            config.get("default_language") or "en-IN"
        )
        missing_names = [
            str(name)
            for name in (
                session.variables.get("_missing_sip_vars") or []
            )
            if str(name).strip()
        ]
        salvaged_intros: List[str] = []
        hops = 0
        while stage_def and hops < 3:
            # The opening stage is never skipped: it introduces the bot, and
            # a call that opens mid-survey sounds broken no matter what data
            # is missing.
            if stage_name == start_stage:
                break
            skip_target = confirm_stage_skip_for_missing_variable(
                stage_def, session.variables
            )
            if not skip_target or skip_target not in stages:
                break
            # The skipped stage may carry the campaign's mandatory statement
            # fused ahead of its unanswerable question; those sentences must
            # still be spoken or the call opens with question one and never
            # says who is calling (client tests, 2026-09-04).
            salvage = salvage_skipped_stage_intro(
                localized_stage_text(
                    stage_def,
                    session.preferred_language,
                    fallback_language=fallback_language,
                ),
                missing_names,
            )
            if salvage:
                salvaged_intros.append(
                    safe_format(salvage, session.variables)
                )
            logger.info(
                "STAGE_SKIPPED_MISSING_VARIABLE call_id=%s stage=%s -> %s "
                "salvaged_chars=%s",
                session.call_id,
                stage_name,
                skip_target,
                len(salvage),
            )
            if debug is not None:
                debug.setdefault("skipped_stages", []).append(stage_name)
            stage_name = skip_target
            stage_def = stages.get(stage_name)
            hops += 1

        if not stage_def:
            return self._bot_reply(
                session,
                "invalid_route",
                "listen_again",
                "I could not continue that flow. Please repeat your answer.",
                source="runtime_error",
                debug={
                    "invalid_stage": stage_name,
                    "current_stage_after": session.stage,
                },
            )

        previous_stage = session.stage
        session.stage = stage_name
        session.ended = bool(stage_def.get("end", False))
        session.transfer_required = bool(stage_def.get("transfer", False))

        if stage_name != previous_stage:
            # Real progress: the stall bookkeeping restarts per stage.
            session.answers.pop("_universal_stall_stage", None)
            session.answers.pop("_universal_stall_count", None)
            session.answers.pop("_stage_turn_stage", None)
            session.answers.pop("_stage_turn_count", None)

            # ...which is exactly why a loop between two stages escapes every
            # one of those guards: each arrival looks like progress and wipes
            # the counters. Entries per stage survive the reset, and
            # handle_turn reads them as its cycle backstop.
            visits = session.answers.get("_stage_visits")
            if not isinstance(visits, dict):
                visits = {}
            visits[stage_name] = int(visits.get(stage_name) or 0) + 1
            session.answers["_stage_visits"] = visits

        def spoken_text(definition: Dict[str, Any]) -> str:
            return safe_format(
                localized_stage_text(
                    definition,
                    session.preferred_language,
                    fallback_language=fallback_language,
                ),
                session.variables,
            )

        # Salvaged intro sentences first, then the landing stage's own text:
        # separate segments so the landing stage still hits its prerecorded
        # clip while only the salvage pays live TTS.
        segment_texts = [*salvaged_intros, spoken_text(stage_def)]
        if str(lead_in or "").strip():
            segment_texts.insert(0, str(lead_in).strip())

        # Acknowledgement/info stages with one onward target are spoken and
        # flowed through in the same turn instead of waiting for a caller
        # reply they never asked for.
        visited = {stage_name}
        chained_from = stage_name
        while (
            not session.ended
            and not session.transfer_required
            and len(visited) <= 4
        ):
            target = stage_auto_continue_target(session.stage, stage_def)
            if not target or target in visited:
                break
            target_def = stages.get(target)
            if not isinstance(target_def, dict):
                break
            visited.add(target)
            session.stage = target
            session.ended = bool(target_def.get("end", False))
            session.transfer_required = bool(
                target_def.get("transfer", False)
            )
            chained_text = spoken_text(target_def)
            if chained_text:
                segment_texts.append(chained_text)
            stage_def = target_def
            stage_name = target

        segment_texts = [text for text in segment_texts if text]
        bot_text = " ".join(segment_texts)
        if not bot_text:
            bot_text = "Please continue."
            segment_texts = [bot_text]

        action = str(stage_def.get("action") or "speak")
        if session.transfer_required:
            action = "transfer"
        elif session.ended:
            action = "end_call"
        elif action == "speak":
            action = "play_audio"

        debug_data = dict(debug or {})
        debug_data.setdefault("current_stage_before", previous_stage)
        debug_data["current_stage_after"] = stage_name
        if stage_name != chained_from:
            debug_data["auto_continued_from"] = chained_from
        debug_data["stage_action"] = stage_def.get("action", "speak")
        debug_data["available_routes"] = stage_def.get("routes") or {}
        debug_data["capture_key"] = stage_def.get("capture")

        return self._bot_reply(
            session,
            intent,
            action,
            bot_text,
            source=source,
            segments=segment_texts if len(segment_texts) > 1 else None,
            debug=debug_data,
        )

    def _bot_reply(
        self,
        session: CallSession,
        intent: str,
        action: str,
        bot_text: str,
        source: str = "dynamic_engine",
        segments: Optional[List[str]] = None,
        debug: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        gender = "female"
        try:
            gender = campaign_voice_gender(
                self.store.get_campaign(session.campaign_id).config
            )
        except Exception:
            pass
        bot_text = enforce_bot_gender_hindi(bot_text, gender)
        session.last_bot_text = str(bot_text or "")
        self._add_turn(session, "BOT", bot_text, session.stage, intent, source=source)
        return self._response(
            session,
            intent,
            action,
            bot_text,
            source=source,
            segments=[
                enforce_bot_gender_hindi(part, gender)
                for part in (segments or [])
                if str(part or "").strip()
            ],
            debug=debug,
        )

    @staticmethod
    def _times_asked(session: CallSession, stage: str) -> int:
        """How many bot lines have been spoken at this stage."""
        return sum(
            1
            for turn in session.transcript
            if str(turn.get("speaker") or "").upper() == "BOT"
            and str(turn.get("stage") or "") == stage
            and str(turn.get("text") or "").strip()
        )

    def _add_turn(
        self,
        session: CallSession,
        speaker: str,
        text: str,
        stage: str,
        intent: str,
        source: str = "system",
    ) -> None:
        session.turn_no += 1
        session.transcript.append({
            "turn_no": session.turn_no,
            "speaker": speaker,
            "text": text,
            "stage": stage,
            "intent": intent,
            "source": source,
            "time": time.time(),
        })

    def _response(
        self,
        session: CallSession,
        intent: str,
        action: str,
        bot_text: str,
        source: str = "dynamic_engine",
        segments: Optional[List[str]] = None,
        debug: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        debug_data = dict(debug or {})
        debug_data["turn_no"] = session.turn_no
        debug_data["answers"] = dict(session.answers)
        debug_data["transcript"] = session.transcript[-8:]

        spoken_segments = [
            str(part).strip()
            for part in (segments or [])
            if str(part or "").strip()
        ]

        return {
            "call_id": session.call_id,
            "campaign_id": session.campaign_id,
            "stage": session.stage,
            "intent": intent,
            "action": action,
            "bot_text": bot_text,
            # Routing origin so the live handler can log local_hit / gemini_used
            # and the runtime scorer can measure local answer rate.
            "source": source,
            # Individually cacheable parts of bot_text, in speaking order.
            "speech_segments": spoken_segments or (
                [bot_text] if str(bot_text or "").strip() else []
            ),
            "end_call": session.ended,
            "transfer_required": session.transfer_required,
            "reply_language": session.preferred_language,
            "detected_language": session.preferred_language,
            "content_language": session.preferred_language,
            "localized_by_engine": True,
            "debug": debug_data,
        }
