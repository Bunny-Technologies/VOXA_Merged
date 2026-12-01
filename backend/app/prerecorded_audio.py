"""Content-addressed bilingual audio metadata for campaign pre-recording."""

from __future__ import annotations

import hashlib
import io
import re
import wave
from typing import Any, Dict, Iterable, Mapping


PRERECORD_LANGUAGES = ("en-IN", "hi-IN")
_PLACEHOLDER = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")

# System lines the engine speaks on every campaign (idle guard, give-up).
# They live here so the prewarm build and the live engine use byte-identical
# text: the runtime cache is keyed on exact text, so any wording drift would
# silently turn a prerecorded line back into a live TTS call.
SYSTEM_LINES: Dict[str, Dict[str, str]] = {
    "idle_reprompt": {
        "en-IN": "Hello, are you there? Please say something.",
        "hi-IN": "हेलो, क्या आप लाइन पर हैं? कृपया बोलिए।",
        "te-IN": "హలో, మీరు లైన్‌లో ఉన్నారా? దయచేసి మాట్లాడండి.",
        "ta-IN": "ஹலோ, நீங்கள் இணைப்பில் இருக்கிறீர்களா? தயவுசெய்து பேசுங்கள்.",
        "kn-IN": "ಹಲೋ, ನೀವು ಲೈನ್‌ನಲ್ಲಿ ಇದ್ದೀರಾ? ದಯವಿಟ್ಟು ಮಾತನಾಡಿ.",
        "ml-IN": "ഹലോ, നിങ്ങൾ ലൈനിൽ ഉണ്ടോ? ദയവായി സംസാരിക്കൂ.",
    },
    # Spoken when a caller who is plainly still on the line does not answer
    # a survey question, in place of ending the call. Phrased so it carries
    # no blame and no gender: "चलते हैं" rather than "पूछती हूँ".
    "no_answer_advance": {
        "en-IN": "That's alright. Let's move on to the next question.",
        "hi-IN": "कोई बात नहीं। अगले सवाल पर चलते हैं।",
        "te-IN": "ఫర్వాలేదు. తదుపరి ప్రశ్నకు వెళ్దాం.",
        "ta-IN": "பரவாயில்லை. அடுத்த கேள்விக்குச் செல்வோம்.",
        "kn-IN": "ಪರವಾಗಿಲ್ಲ. ಮುಂದಿನ ಪ್ರಶ್ನೆಗೆ ಹೋಗೋಣ.",
        "ml-IN": "സാരമില്ല. അടുത്ത ചോദ്യത്തിലേക്ക് പോകാം.",
    },
    # Spoken when the media layer detects faint speech: voiced audio with
    # clear 2-8 Hz syllable rhythm but a collapsed level (speakerphone AGC,
    # handset distance). The caller IS talking, so "are you there?" reads
    # as an insult -- on LOCAL-249ddb0c972a (2026-09-10) the caller finally
    # asked "क्या मैं इतना ज़ोर से बोला है?". Say what we actually observed.
    "faint_speech": {
        "en-IN": (
            "Your voice is coming through very faintly. Please hold the "
            "phone a little closer and say that again."
        ),
        "hi-IN": (
            "आपकी आवाज़ बहुत धीमी आ रही है। कृपया फ़ोन को थोड़ा पास "
            "रखकर दोबारा बोलिए।"
        ),
        "te-IN": (
            "మీ గొంతు చాలా మెల్లగా వినిపిస్తోంది. దయచేసి ఫోన్‌ను కాస్త "
            "దగ్గరగా పెట్టుకుని మళ్లీ చెప్పండి."
        ),
        "ta-IN": (
            "உங்கள் குரல் மிகவும் மெதுவாகக் கேட்கிறது. தயவுசெய்து "
            "போனை சற்று அருகில் வைத்து மீண்டும் சொல்லுங்கள்."
        ),
        "kn-IN": (
            "ನಿಮ್ಮ ಧ್ವನಿ ತುಂಬಾ ಕ್ಷೀಣವಾಗಿ ಕೇಳಿಸುತ್ತಿದೆ. ದಯವಿಟ್ಟು ಫೋನನ್ನು "
            "ಸ್ವಲ್ಪ ಹತ್ತಿರ ಹಿಡಿದು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ."
        ),
        "ml-IN": (
            "നിങ്ങളുടെ ശബ്ദം വളരെ നേർത്തതായി കേൾക്കുന്നു. ദയവായി ഫോൺ "
            "അൽപ്പം അടുത്തു പിടിച്ച് വീണ്ടും പറയൂ."
        ),
    },
    "idle_give_up": {
        "en-IN": (
            "I could not hear a response. I will end this call now. "
            "Thank you for your time."
        ),
        "hi-IN": (
            "कोई उत्तर नहीं मिल पा रहा है, इसलिए मैं यह कॉल समाप्त "
            "कर रही हूँ। धन्यवाद।"
        ),
        "te-IN": (
            "సమాధానం వినిపించడం లేదు, కాబట్టి ఈ కాల్ ముగిస్తున్నాను. "
            "మీ సమయానికి ధన్యవాదాలు."
        ),
        "ta-IN": (
            "பதில் எதுவும் கேட்கவில்லை, எனவே இந்த அழைப்பை முடிக்கிறேன். "
            "நன்றி."
        ),
        "kn-IN": (
            "ಯಾವುದೇ ಉತ್ತರ ಕೇಳಿಸುತ್ತಿಲ್ಲ, ಆದ್ದರಿಂದ ಈ ಕರೆಯನ್ನು "
            "ಮುಗಿಸುತ್ತಿದ್ದೇನೆ. ಧನ್ಯವಾದಗಳು."
        ),
        "ml-IN": (
            "മറുപടിയൊന്നും കേൾക്കുന്നില്ല, അതിനാൽ ഈ കോൾ അവസാനിപ്പിക്കുന്നു. "
            "നന്ദി."
        ),
    },
}


def system_line(kind: str, language: str) -> str:
    """The engine's spoken system line for a language, English fallback."""

    bank = SYSTEM_LINES.get(kind) or {}
    return bank.get(str(language)) or bank.get("en-IN") or ""


def campaign_prerecord_languages(config: Mapping[str, Any]) -> tuple:
    """Every language this campaign can speak, so prewarm covers them all.

    The original hardcoded EN/HI pair left Telugu (and every other regional)
    campaign with zero prerecorded audio, paying live TTS on each stage line.
    """

    languages: list = []
    default = str(config.get("default_language") or "").strip()
    if default:
        languages.append(default)
    supported = config.get("supported_languages")
    if isinstance(supported, (list, tuple)):
        for language in supported:
            value = str(language or "").strip()
            if value and value not in languages:
                languages.append(value)
    for language in PRERECORD_LANGUAGES:
        if language not in languages:
            languages.append(language)
    return tuple(languages)


def normalize_audio_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def is_static_text(text: Any) -> bool:
    value = normalize_audio_text(text)
    return bool(value) and not _PLACEHOLDER.search(value)


def audio_text_hash(text: str, language: str, voice_name: str) -> str:
    payload = "\n".join(
        (
            str(language or "").strip(),
            str(voice_name or "").strip(),
            normalize_audio_text(text),
        )
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def campaign_audio_object(
    prefix: str,
    campaign_key: str,
    language: str,
    text_hash: str,
) -> str:
    root = str(prefix or "campaigns").strip(" /")
    return (
        f"{root}/{campaign_key}/audio/{language}/"
        f"{text_hash}.wav"
    )


def _dialogue_map(
    item: Mapping[str, Any],
    map_keys: Iterable[str],
    fallback_key: str,
) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for map_key in map_keys:
        raw = item.get(map_key)
        if not isinstance(raw, Mapping):
            continue
        for language, text in raw.items():
            value = normalize_audio_text(text)
            if value:
                result[str(language)] = value
        if result:
            break
    fallback = item.get(fallback_key)
    if isinstance(fallback, Mapping):
        for language, text in fallback.items():
            value = normalize_audio_text(text)
            if value:
                result.setdefault(str(language), value)
    else:
        value = normalize_audio_text(fallback)
        if value:
            result.setdefault("en-IN", value)
    return result


def iter_static_campaign_audio(
    config: Mapping[str, Any],
) -> Iterable[Dict[str, str]]:
    """Yield deduplicable static stage and local-answer audio entries."""

    collections = (
        (
            "stage",
            config.get("stages") or {},
            ("bot_by_language", "bot_i18n", "localized_bot"),
            "bot",
        ),
        (
            "intent",
            config.get("local_intents") or {},
            ("answer_by_language", "answer_i18n", "localized_answer"),
            "answer",
        ),
        (
            "faq",
            config.get("faq") or {},
            ("answer_by_language", "answer_i18n", "localized_answer"),
            "answer",
        ),
    )
    languages = campaign_prerecord_languages(config)
    seen = set()
    for kind, raw_items, map_keys, fallback_key in collections:
        if not isinstance(raw_items, Mapping):
            continue
        for name, item in raw_items.items():
            if not isinstance(item, Mapping):
                continue
            dialogue = _dialogue_map(item, map_keys, fallback_key)
            for language in languages:
                text = dialogue.get(language, "")
                if not is_static_text(text):
                    continue
                identity = (language, text)
                if identity in seen:
                    continue
                seen.add(identity)
                yield {
                    "kind": kind,
                    "name": str(name),
                    "language": language,
                    "text": text,
                }

    # Engine system lines (idle guard etc.) in every campaign language.
    for kind, bank in SYSTEM_LINES.items():
        for language in languages:
            text = normalize_audio_text(bank.get(language, ""))
            if not text:
                continue
            identity = (language, text)
            if identity in seen:
                continue
            seen.add(identity)
            yield {
                "kind": "system",
                "name": kind,
                "language": language,
                "text": text,
            }


def wav_to_pcm(wav_bytes: bytes) -> bytes:
    """Return PCM frames from a mono LINEAR16 WAV."""

    with wave.open(io.BytesIO(bytes(wav_bytes)), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError("Prerecorded WAV must be mono 16-bit PCM")
        return wav_file.readframes(wav_file.getnframes())
