from __future__ import annotations

import re
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Tuple,
)


LOCAL_DIALOGUE_VERSION = "en-hi-local-v1"
LOCAL_DIALOGUE_LANGUAGES = ("en-IN", "hi-IN")

# Every language the precompiled-dialogue layer can carry. en-IN and hi-IN
# remain the platform baseline appended to every campaign; the others are
# included when a campaign requests them (ECI Telugu was the first: Gemini
# wrote Telugu lines and _clean_map silently deleted them).
KNOWN_DIALOGUE_LANGUAGES = (
    "en-IN", "hi-IN", "te-IN", "ta-IN", "kn-IN", "ml-IN",
)

_LANGUAGE_NAMES = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "te-IN": "Telugu",
    "ta-IN": "Tamil",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
}

# Native-script sanity check per language (en has none: Latin is fine).
_LANGUAGE_SCRIPTS = {
    "hi-IN": re.compile(r"[\u0900-\u097f]"),
    "te-IN": re.compile(r"[\u0c00-\u0c7f]"),
    "ta-IN": re.compile(r"[\u0b80-\u0bff]"),
    "kn-IN": re.compile(r"[\u0c80-\u0cff]"),
    "ml-IN": re.compile(r"[\u0d00-\u0d7f]"),
}


def dialogue_requirements_prompt(
    languages: Iterable[str] = LOCAL_DIALOGUE_LANGUAGES,
) -> str:
    """Compilation prompt block for an arbitrary target language set."""

    codes = [
        code for code in KNOWN_DIALOGUE_LANGUAGES
        if code in set(languages)
    ] or list(LOCAL_DIALOGUE_LANGUAGES)
    names = ", ".join(
        f"{_LANGUAGE_NAMES[code]} ({code})" for code in codes
    )
    example_lines = ",\n".join(
        f'     "{code}": "Natural {_LANGUAGE_NAMES[code]} sentence"'
        for code in codes
    )
    answer_lines = ",\n".join(
        f'     "{code}": "Natural {_LANGUAGE_NAMES[code]} answer"'
        for code in codes
    )
    return f"""
LOCAL MULTILINGUAL DIALOGUE REQUIREMENTS:

1. Precompile every spoken stage in ALL of these languages: {names}.
   Runtime translation must not be required for the normal campaign flow.
2. Keep "bot" as the English sentence for backward compatibility and add
   "bot_by_language" with one key per language listed above:

   "bot": "English sentence",
   "bot_by_language": {{
{example_lines}
   }}

3. Keep FAQ "answer" as English and add "answer_by_language" with the same
   language keys:

   "answer_by_language": {{
{answer_lines}
   }}

4. Add natural customer phrases in each language to every campaign-specific
   local intent. Non-English phrases must use the language's native script.
5. Preserve all product names, amounts, percentages, dates, eligibility,
   charges, exclusions, and placeholders in every language version.
6. The same placeholders must appear in every language variant.
7. Spoken values must be customer-facing dialogue only. Never put authoring
   instructions such as "greet the customer" or "explain the offer" in them.
8. Do not translate customer names, product names, identifiers, dates, or
   numeric values unless the source explicitly provides a localized form.
9. Use concise, natural telephone language. Ask only one question per stage.
10. Return the exact multilingual fields shown above for every stage and FAQ.
11. Each non-English line must be natural spoken dialogue in that language's
    native script, never a transliteration and never a copy of the English.
"""


BILINGUAL_COMPILATION_REQUIREMENTS = dialogue_requirements_prompt(
    LOCAL_DIALOGUE_LANGUAGES
)


STANDARD_STAGE_DIALOGUE: Dict[str, Dict[str, str]] = {
    "greeting": {
        "en-IN": "Hello, am I speaking with {customer_name}?",
        "hi-IN": "नमस्ते, क्या मैं {customer_name} से बात कर रही हूँ?",
        "te-IN": "నమస్తే, నేను {customer_name} గారితో మాట్లాడుతున్నానా?",
    },
    "callback_request": {
        "en-IN": "Please tell me a convenient date and time for the callback.",
        "hi-IN": "कृपया दोबारा कॉल करने के लिए सुविधाजनक तारीख और समय बताइए।",
        "te-IN": "మళ్ళీ కాల్ చేయడానికి మీకు అనుకూలమైన తేదీ, సమయం చెప్పండి.",
    },
    "callback_saved": {
        "en-IN": "Thank you. Your callback request has been recorded.",
        "hi-IN": "धन्यवाद। आपकी कॉलबैक रिक्वेस्ट दर्ज कर ली गई है।",
        "te-IN": "ధన్యవాదాలు. మీ కాల్ బ్యాక్ అభ్యర్థన నమోదు చేసుకున్నాము.",
    },
    "not_interested": {
        "en-IN": "Understood. Thank you for your time.",
        "hi-IN": "ठीक है। अपना समय देने के लिए धन्यवाद।",
        "te-IN": "సరే. మీ సమయానికి ధన్యవాదాలు.",
    },
    "stop_dnc": {
        "en-IN": "Understood. We will record your request and end this call. Thank you.",
        "hi-IN": "समझ गई। हम आपकी अनुरोध दर्ज करके यह कॉल समाप्त कर रहे हैं। धन्यवाद।",
        "te-IN": "అర్థమైంది. మీ అభ్యర్థన నమోదు చేసి ఈ కాల్ ముగిస్తున్నాము. ధన్యవాదాలు.",
    },
    "wrong_person": {
        "en-IN": "I apologize for the inconvenience. I will end the call now.",
        "hi-IN": "असुविधा के लिए क्षमा कीजिए। मैं अब यह कॉल समाप्त कर रही हूँ।",
        "te-IN": "అసౌకర్యానికి క్షమించండి. ఇప్పుడు కాల్ ముగిస్తున్నాను.",
    },
    "transfer_confirmation": {
        "en-IN": "Would you like me to connect you to a representative now?",
        "hi-IN": "क्या आप चाहेंगे कि मैं अभी आपकी बात एक प्रतिनिधि से करवाऊँ?",
        "te-IN": "మిమ్మల్ని ఇప్పుడే మా ప్రతినిధితో కలపమంటారా?",
    },
    "transfer": {
        "en-IN": "Please stay on the line while I connect you to a representative.",
        "hi-IN": "कृपया लाइन पर बने रहें। मैं आपकी बात एक प्रतिनिधि से करवा रही हूँ।",
        "te-IN": "దయచేసి లైన్‌లో ఉండండి. మిమ్మల్ని మా ప్రతినిధితో కలుపుతున్నాను.",
    },
    "closing": {
        "en-IN": "Thank you for your time.",
        "hi-IN": "अपना समय देने के लिए धन्यवाद।",
        "te-IN": "మీ సమయానికి ధన్యవాదాలు.",
    },
}


def normalize_dialogue_language(value: Any, fallback: str = "en-IN") -> str:
    text = str(value or "").strip().replace("_", "-").lower()
    aliases = {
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
    # An empty fallback means "drop unknown languages" (_clean_map); mapping
    # unknowns to en-IN there would let a stray language key overwrite the
    # English line.
    if text in aliases:
        return aliases[text]
    if not fallback:
        return ""
    return fallback if fallback in KNOWN_DIALOGUE_LANGUAGES else "en-IN"


def _clean_map(value: Any) -> Dict[str, str]:
    if not isinstance(value, Mapping):
        return {}

    result: Dict[str, str] = {}
    for raw_language, raw_text in value.items():
        language = normalize_dialogue_language(raw_language, fallback="")
        text = str(raw_text or "").strip()
        if language in KNOWN_DIALOGUE_LANGUAGES and text:
            result[language] = text
    return result


def stage_dialogue_map(stage: Mapping[str, Any]) -> Dict[str, str]:
    result = _clean_map(
        stage.get("bot_by_language")
        or stage.get("bot_i18n")
        or stage.get("localized_bot")
    )
    raw_bot = stage.get("bot")
    if isinstance(raw_bot, Mapping):
        for language, text in _clean_map(raw_bot).items():
            result.setdefault(language, text)
    else:
        text = str(raw_bot or "").strip()
        if text:
            result.setdefault("en-IN", text)
    return result


def faq_dialogue_map(item: Mapping[str, Any]) -> Dict[str, str]:
    result = _clean_map(
        item.get("answer_by_language")
        or item.get("answer_i18n")
        or item.get("localized_answer")
    )
    raw_answer = item.get("answer")
    if isinstance(raw_answer, Mapping):
        for language, text in _clean_map(raw_answer).items():
            result.setdefault(language, text)
    else:
        text = str(raw_answer or "").strip()
        if text:
            result.setdefault("en-IN", text)
    return result


def normalize_stage_dialogue(stage: MutableMapping[str, Any]) -> None:
    dialogue = stage_dialogue_map(stage)
    stage["bot_by_language"] = dialogue
    stage["bot"] = dialogue.get("en-IN") or str(stage.get("bot") or "").strip()


def normalize_faq_dialogue(item: MutableMapping[str, Any]) -> None:
    dialogue = faq_dialogue_map(item)
    item["answer_by_language"] = dialogue
    item["answer"] = dialogue.get("en-IN") or str(item.get("answer") or "").strip()


def ensure_standard_stage_dialogue(
    stages: MutableMapping[str, MutableMapping[str, Any]],
    languages: Optional[Iterable[str]] = None,
) -> None:
    # A stock line in a language the campaign does not speak is never played,
    # but validation still compares its placeholders with the compiled English
    # line and fails the compile.
    allowed = (
        {normalize_dialogue_language(value, fallback="") for value in languages}
        if languages
        else None
    )
    for stage_name, fallback_dialogue in STANDARD_STAGE_DIALOGUE.items():
        stage = stages.get(stage_name)
        if not isinstance(stage, MutableMapping):
            continue
        dialogue = stage_dialogue_map(stage)
        for language, text in fallback_dialogue.items():
            if allowed is None or language in allowed:
                dialogue.setdefault(language, text)
        stage["bot_by_language"] = dialogue
        stage["bot"] = dialogue.get("en-IN", "")


def localized_stage_text(
    stage: Mapping[str, Any],
    language: Any,
    fallback_language: str = "en-IN",
) -> str:
    dialogue = stage_dialogue_map(stage)
    requested = normalize_dialogue_language(language)
    fallback = normalize_dialogue_language(fallback_language)
    return (
        dialogue.get(requested)
        or dialogue.get(fallback)
        or dialogue.get("en-IN")
        or next(iter(dialogue.values()), "")
    )


def localized_faq_text(
    item: Mapping[str, Any],
    language: Any,
    fallback_language: str = "en-IN",
) -> str:
    dialogue = faq_dialogue_map(item)
    requested = normalize_dialogue_language(language)
    fallback = normalize_dialogue_language(fallback_language)
    return (
        dialogue.get(requested)
        or dialogue.get(fallback)
        or dialogue.get("en-IN")
        or next(iter(dialogue.values()), "")
    )


# Clarification wordings, rotated by attempt so a retry never repeats
# verbatim. Key is (language, yes_no).
#
# Split by what actually went wrong. "understanding" admits we did not follow
# the answer; "audio" blames the line, and may only be used when the line is
# genuinely suspect. Rotating blindly across both told a caller whose words
# had arrived perfectly that we could not hear him: on 2026-09-08
# (LOCAL-6a7158b7b1fc) he asked "आप बात कहां से कर रहे हैं?" -- transcribed
# cleanly -- and got back "क्षमा कीजिए, आवाज़ साफ़ नहीं आई", which reads as
# the bot dodging a fair question about who is calling.
_CLARIFICATION_VARIANTS: Dict[Tuple[str, bool], Dict[str, List[str]]] = {
    ("hi-IN", True): {
        "understanding": [
            "माफ़ कीजिए, मैं ठीक से समझ नहीं पाई। "
            "आप अपने शब्दों में बता सकते हैं, या हाँ / नहीं भी कह सकते हैं।",
            "मुझे अभी ठीक से समझ नहीं आया। आप हाँ या नहीं कह दीजिए, "
            "या अपने शब्दों में बता दीजिए।",
        ],
        "audio": [
            "शायद आवाज़ साफ़ नहीं आ रही। आप हाँ या नहीं कह दीजिए, "
            "या अपने शब्दों में बता दीजिए।",
        ],
    },
    ("hi-IN", False): {
        "understanding": [
            "माफ़ कीजिए, मैं समझ नहीं पाई। कृपया अपना जवाब दोबारा बताइए।",
            "मुझे ठीक से समझ नहीं आया। कृपया एक बार फिर बताइए।",
        ],
        "audio": [
            "क्षमा कीजिए, आवाज़ साफ़ नहीं आई। कृपया एक बार फिर बताइए।",
        ],
    },
    ("te-IN", True): {
        "understanding": [
            "క్షమించండి, నాకు సరిగా అర్థం కాలేదు. "
            "మీ మాటల్లో చెప్పవచ్చు, లేదా అవును / కాదు అని కూడా చెప్పవచ్చు.",
            "నాకు ఇప్పుడు సరిగా అర్థం కాలేదు. అవును లేదా కాదు అని చెప్పండి, "
            "లేదా మీ మాటల్లో చెప్పండి.",
        ],
        "audio": [
            "మీ స్వరం స్పష్టంగా వినిపించలేదు. అవును లేదా కాదు అని చెప్పండి, "
            "లేదా మీ మాటల్లో చెప్పండి.",
        ],
    },
    ("te-IN", False): {
        "understanding": [
            "క్షమించండి, నాకు అర్థం కాలేదు. దయచేసి మీ సమాధానం మళ్ళీ చెప్పండి.",
            "నాకు సరిగా అర్థం కాలేదు. దయచేసి ఒకసారి మళ్ళీ చెప్పండి.",
        ],
        "audio": [
            "క్షమించండి, స్పష్టంగా వినిపించలేదు. దయచేసి ఒకసారి మళ్ళీ చెప్పండి.",
        ],
    },
    ("en-IN", True): {
        "understanding": [
            "Sorry, I did not quite catch that. You can tell me in your own "
            "words, or just say yes or no.",
            "I did not follow that. You can simply say yes or no, or tell me "
            "in your own words.",
        ],
        "audio": [
            "The line may not be clear. You can simply say yes or no, or "
            "tell me in your own words.",
        ],
    },
    ("en-IN", False): {
        "understanding": [
            "I did not understand that clearly. Please repeat your answer.",
            "I did not quite follow that. Could you say it once more?",
        ],
        "audio": [
            "Sorry, that did not come through clearly. Could you say it once "
            "more?",
        ],
    },
}


def local_clarification(
    language: Any,
    yes_no: bool = False,
    attempt: int = 0,
    audio_suspect: bool = True,
) -> str:
    """Ask again without dictating the shape of the answer.

    The yes/no variant used to order the caller to reply haan or nahin. Callers
    answering a question about themselves say the thing itself — a district, a
    place, a reason — so the demand rejected the very answers it was asking for
    and callers simply repeated themselves. Offering yes/no as one option keeps
    the affordance for callers who want it, without refusing everyone else.

    `attempt` rotates the wording. Hearing the identical sentence twice in a
    row reads as a broken recording -- the client MD got the same two
    sentences back to back on the 2026-09-04 call -- so a repeat re-words the
    request and names the likely cause instead.

    `audio_suspect` gates the wordings that blame the line. Pass False when
    the recognizer returned clear text, because then the line was fine and we
    simply did not understand; claiming otherwise reads as the bot dodging
    the question. See _CLARIFICATION_VARIANTS.
    """

    requested = normalize_dialogue_language(language)
    pools = (
        _CLARIFICATION_VARIANTS.get((requested, bool(yes_no)))
        or _CLARIFICATION_VARIANTS[("en-IN", bool(yes_no))]
    )
    variants = list(pools.get("understanding") or [])
    if audio_suspect:
        variants.extend(pools.get("audio") or [])
    if not variants:
        variants = list(
            _CLARIFICATION_VARIANTS[("en-IN", bool(yes_no))]["understanding"]
        )
    try:
        index = max(0, int(attempt)) % len(variants)
    except (TypeError, ValueError):
        index = 0
    return variants[index]


def local_identity_response(config: Mapping[str, Any], language: Any) -> str:
    identity = config.get("bot_identity") or {}
    name = str(identity.get("name") or "Avni").strip()
    company = str(identity.get("company") or "the organization").strip()
    purpose = str(
        identity.get("purpose")
        or config.get("campaign_name")
        or "this campaign"
    ).strip()
    requested = normalize_dialogue_language(language)
    if requested == "hi-IN":
        spoken_name = "अवनी" if name.lower() == "avni" else name
        return (
            f"मैं {spoken_name}, {company} की ऑटोमेटेड वर्चुअल असिस्टेंट हूँ। "
            f"मैं {purpose} के बारे में बात करने के लिए कॉल कर रही हूँ।"
        )
    if requested == "te-IN":
        return (
            f"నేను {name}, {company} తరపున ఆటోమేటెడ్ వర్చువల్ అసిస్టెంట్‌ని. "
            f"{purpose} గురించి మాట్లాడటానికి కాల్ చేస్తున్నాను."
        )
    return (
        f"I am {name}, an automated assistant representing {company} "
        f"for {purpose}."
    )


def local_universal_service_response(intent: str, language: Any) -> str:
    """Fact-free replies for campaign-independent conversation controls."""

    requested = normalize_dialogue_language(language)
    responses = {
        "please_hold": {
            "en-IN": "Of course. Please take your time; I am here.",
            "hi-IN": "ज़रूर। आप आराम से समय लीजिए, मैं लाइन पर हूँ।",
            "te-IN": "తప్పకుండా. మీరు నిదానంగా చూసుకోండి, నేను లైన్‌లో ఉన్నాను.",
        },
        "audio_check": {
            "en-IN": "Yes, I can hear you clearly. Please go ahead.",
            "hi-IN": "जी, आपकी आवाज़ साफ़ आ रही है। आप बताइए।",
            "te-IN": "అవును, మీ మాట స్పష్టంగా వినిపిస్తోంది. చెప్పండి.",
        },
        # When the caller says outright that WE are inaudible, the line
        # above answers the wrong half: it reassures them about their own
        # audio. A caller who says "आवाज़ नहीं आ रही" wants the question
        # again, not to be told they are coming through fine.
        "cannot_hear": {
            "en-IN": "Sorry about that. Let me say it again.",
            "hi-IN": "माफ़ कीजिए। मैं दोबारा कहती हूँ।",
            "te-IN": "క్షమించండి. మళ్ళీ చెబుతాను.",
        },
        "social_greeting": {
            # No greeting word here: this line answers a mid-call "हेलो?",
            # and the ladder's per-stage reset means it can play at several
            # stages of one call. With "नमस्ते।" in front the bot re-greeted
            # the caller at every question they hello'd into (2026-09-11
            # ramp: 175 social_greeting turns in the first hour,
            # LOCAL-0f7e1f15d4c5 heard namaste at three separate stages).
            # The campaign's opening line owns the one real namaste.
            "en-IN": "Yes, I am here.",
            "hi-IN": "जी, मैं लाइन पर हूँ।",
            "te-IN": "నేను లైన్‌లో ఉన్నాను.",
        },
        "confusion": {
            "en-IN": (
                "Of course. Let me explain more clearly. "
                "Which part would you like me to clarify?"
            ),
            "hi-IN": (
                "ज़रूर। मैं इसे और आसान तरीके से समझाती हूँ। "
                "आप किस हिस्से के बारे में जानना चाहते हैं?"
            ),
            "te-IN": (
                "తప్పకుండా. మరింత స్పష్టంగా వివరిస్తాను. "
                "ఏ భాగం గురించి తెలుసుకోవాలనుకుంటున్నారు?"
            ),
        },
        "misheard_complaint": {
            "en-IN": (
                "I am sorry I missed your point. "
                "Please say it once more, and I will listen carefully."
            ),
            "hi-IN": (
                "माफ़ कीजिए, मैं आपकी बात ठीक से नहीं समझ पाई। "
                "कृपया एक बार फिर बताइए, मैं ध्यान से सुनूँगी।"
            ),
            "te-IN": (
                "క్షమించండి, మీ మాట సరిగా అర్థం కాలేదు. "
                "దయచేసి మరోసారి చెప్పండి, జాగ్రత్తగా వింటాను."
            ),
        },
        "multiple_calls": {
            "en-IN": (
                "I am sorry about the repeated calls. "
                "Would you like to continue now, or should we stop?"
            ),
            "hi-IN": (
                "बार-बार कॉल आने के लिए माफ़ कीजिए। "
                "क्या आप अभी बात जारी रखना चाहेंगे, या हम रुक जाएँ?"
            ),
            "te-IN": (
                "పదే పదే కాల్స్ వచ్చినందుకు క్షమించండి. "
                "ఇప్పుడు కొనసాగించమంటారా, లేదా ఆపేయమంటారా?"
            ),
        },
        # Goodbye for a call closed by the stall guard: the caller gave no
        # answers, so the campaign's "thank you for your opinion" is wrong.
        "stall_close": {
            "en-IN": (
                "Sorry, we could not connect properly on this call. "
                "Thank you for your time."
            ),
            "hi-IN": (
                "माफ़ कीजिए, इस कॉल पर ठीक से बात नहीं हो पाई। "
                "आपका समय देने के लिए धन्यवाद।"
            ),
            "te-IN": (
                "క్షమించండి, ఈ కాల్‌లో సరిగ్గా మాట్లాడలేకపోయాము. "
                "మీ సమయానికి ధన్యవాదాలు."
            ),
        },
    }
    dialogue = responses.get(str(intent or ""), {})
    return (
        dialogue.get(requested)
        or dialogue.get("en-IN")
        or local_clarification(requested)
    )


def _placeholders(text: str) -> set[str]:
    return set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", str(text or "")))


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097f]", str(text or "")))


def _contains_instruction(text: str) -> bool:
    value = str(text or "").lower()
    patterns = (
        "greet the customer",
        "use customer_name",
        "introduce the purpose",
        "explain the offer",
        "if the customer",
        "capture the callback",
        "offer to connect",
        "ask the customer",
    )
    return any(pattern in value for pattern in patterns)


_SENSITIVE_TERMS = re.compile(
    r"\b(otp|pin|cvv|password|upi\s*pin|verification\s*code|full\s*card)\b"
)

# A line may name a credential only when it explicitly negates asking for it,
# which is exactly what an anti-fraud assurance does. Hindi places the negation
# after the verb ("हम आपसे OTP कभी नहीं मांगते"), so contiguous markers such as
# "कभी नहीं" miss natural word order and rejected compliant assurances.
_NEVER_ASK_ASSURANCE = re.compile(
    r"never\s+ask|will\s+not\s+ask|do\s+not\s+share|don'?t\s+share|"
    r"नहीं\s*(?:मांग|माँग|पूछ)|"
    r"(?:मांग|माँग|पूछ)\w*\s*नहीं|"
    r"साझा\s*(?:न|नहीं)|"
    r"मत\s*(?:बताइए|बताएं|बताइये|बताना|दें)|"
    r"कभी\s*नहीं"
)


def _sensitive_request_term(text: str) -> str:
    """Return the credential a line names without a never-ask assurance."""

    value = str(text or "").lower()
    match = _SENSITIVE_TERMS.search(value)
    if not match:
        return ""
    if _NEVER_ASK_ASSURANCE.search(value):
        return ""
    return match.group(1)


def _validate_dialogue_pair(
    label: str,
    dialogue: Mapping[str, str],
    errors: List[str],
    required_languages: Iterable[str] = LOCAL_DIALOGUE_LANGUAGES,
) -> None:
    for language in required_languages:
        if not str(dialogue.get(language) or "").strip():
            errors.append(f"{label} is missing {language} customer-facing text.")

    english = str(dialogue.get("en-IN") or "")
    for language, text in dialogue.items():
        script = _LANGUAGE_SCRIPTS.get(language)
        if text and script and not script.search(text):
            errors.append(
                f"{label} {language} text must contain natural "
                f"{_LANGUAGE_NAMES.get(language, language)} dialogue in its "
                "native script."
            )
        if (
            english
            and text
            and language != "en-IN"
            and _placeholders(english) != _placeholders(text)
        ):
            errors.append(
                f"{label} uses different placeholders in en-IN and {language}."
            )
    for language, text in dialogue.items():
        if _contains_instruction(text):
            errors.append(
                f"{label} {language} contains authoring instructions instead of dialogue."
            )
        sensitive_term = _sensitive_request_term(text)
        if sensitive_term:
            errors.append(
                f"{label} {language} names '{sensitive_term}' without an "
                "explicit never-ask assurance. Remove the term, or state "
                "plainly that the bot never asks for it."
            )


def validate_bilingual_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    version = str(config.get("local_dialogue_version") or "").strip()
    if not version:
        warnings.append(
            "Legacy campaign has no local_dialogue_version; runtime translation remains enabled."
        )
        return {
            "validation_passed": True,
            "errors": errors,
            "warnings": warnings,
        }

    if version != LOCAL_DIALOGUE_VERSION:
        errors.append(
            f"Unsupported local_dialogue_version='{version}'. "
            f"Expected '{LOCAL_DIALOGUE_VERSION}'."
        )

    supported = {
        normalize_dialogue_language(value, fallback="")
        for value in (config.get("supported_languages") or [])
    }
    for language in LOCAL_DIALOGUE_LANGUAGES:
        if language not in supported:
            errors.append(f"supported_languages is missing {language}.")

    # Every declared language must actually be spoken by every stage,
    # not just the en/hi baseline: the first Telugu campaign compiled
    # with zero Telugu lines because only en/hi were checked.
    required_languages = tuple(
        code for code in KNOWN_DIALOGUE_LANGUAGES
        if code in supported or code in LOCAL_DIALOGUE_LANGUAGES
    )

    stages = config.get("stages") or {}
    if isinstance(stages, Mapping):
        for stage_name, stage in stages.items():
            if not isinstance(stage, Mapping):
                continue
            _validate_dialogue_pair(
                f"Stage '{stage_name}'",
                stage_dialogue_map(stage),
                errors,
                required_languages,
            )

    faq = config.get("faq") or {}
    if isinstance(faq, Mapping):
        for faq_name, item in faq.items():
            if not isinstance(item, Mapping):
                continue
            _validate_dialogue_pair(
                f"FAQ '{faq_name}'",
                faq_dialogue_map(item),
                errors,
                required_languages,
            )

    local_intents = config.get("local_intents") or {}
    if isinstance(local_intents, Mapping):
        for intent_name, item in local_intents.items():
            if not isinstance(item, Mapping):
                continue
            phrases = [
                str(value or "").strip()
                for value in (item.get("phrases") or [])
                if str(value or "").strip()
            ]
            if phrases and not any(_has_devanagari(value) for value in phrases):
                warnings.append(
                    f"Local intent '{intent_name}' has no Hindi example phrase."
                )

    return {
        "validation_passed": not errors,
        "errors": list(dict.fromkeys(errors)),
        "warnings": list(dict.fromkeys(warnings)),
    }
