"""Deterministic depth scoring for compiled campaigns.

A thin client document produces a structurally valid but shallow campaign:
few local intents, no numeric facts, English-only. Those campaigns pass the
structural validator yet make the bot fall back to the LLM on almost every
caller question, which is slow, costly, and vague. This module turns "depth"
into a single reproducible number so ops can see it and, when configured,
refuse hollow campaigns instead of shipping them.

Pure standard library so it can be unit-tested without the FastAPI / GCP
import stack.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Set


# A bot that says "the six-digit postal code" has stated the approved fact
# "6-Digit Indian Postal Code" -- and says it better, because a TTS voice
# reading a spelled-out number sounds like a person. Matching only digits
# rejected the geyser recompile on 2026-09-09 for exactly that improvement.
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
    "शून्य": "0", "एक": "1", "दो": "2", "तीन": "3", "चार": "4",
    "पांच": "5", "पाँच": "5", "छह": "6", "छः": "6", "सात": "7",
    "आठ": "8", "नौ": "9", "दस": "10", "ग्यारह": "11", "बारह": "12",
    "पंद्रह": "15", "बीस": "20", "पच्चीस": "25", "तीस": "30",
    "चालीस": "40", "पचास": "50", "साठ": "60", "सत्तर": "70",
    "अस्सी": "80", "नब्बे": "90", "सौ": "100",
    "ek": "1", "do": "2", "teen": "3", "char": "4", "paanch": "5",
    "chah": "6", "chhah": "6", "saat": "7", "aath": "8", "nau": "9",
    "das": "10", "pandrah": "15", "bees": "20", "pachees": "25",
    "sau": "100",
}

_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)

_INFLECTIONS = ("ing", "ed", "es", "s")


def word_stem(word: str) -> str:
    """Fold an English inflection so one word is not counted as three.

    Deliberately crude: this only decides whether an approved fact is
    audible in the dialogue, where "cancelling" and "cancelled" must both
    reach "cancel". Over-stemming a rare word costs nothing here, because
    both sides of the comparison are stemmed the same way.
    """

    word = str(word or "")
    for suffix in _INFLECTIONS:
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            stem = word[: -len(suffix)]
            # "cancelling" -> "cancell" -> "cancel"
            if (
                len(stem) > 3
                and stem[-1] == stem[-2]
                and stem[-1] not in "aeiou"
            ):
                stem = stem[:-1]
            return stem
    return word


def spoken_number_words(text: str) -> Set[str]:
    """The digits a line states in words, as digit strings."""

    return {
        _NUMBER_WORDS[word]
        for word in _WORD_RE.findall(str(text or "").lower())
        if word in _NUMBER_WORDS
    }


# Fallback local-intent target, used only for campaigns compiled before the
# adaptive depth contract. Newer compiles carry `expected_local_intents`, which
# is derived from the campaign's own source (always-applicable objection +
# empathy bank, plus the process/upgrade intents the document supports, plus its
# extractable fact categories). Deriving it per campaign avoids both a magic
# constant and the unfairness of holding a thin brief to a rich brief's depth.
# A fact-rich brief now reaches ~37 grounded local intents.
LOCAL_INTENT_TARGET = 20
FAQ_TARGET = 8

# Component weights (sum to 100). Local intents and facts dominate because
# they are what actually make the bot fast and grounded.
_WEIGHTS = {
    "structure": 20,
    "facts": 25,
    "local_intents": 30,
    "faq": 10,
    "bilingual": 15,
}

_REQUIRED_STAGES = {
    "greeting",
    "main_pitch",
    "callback_request",
    "not_interested",
    "transfer_confirmation",
    "transfer",
    "closing",
}

# Function words ignored when measuring whether an approved fact is actually
# spoken. Mirrors the list used by the structural validator.
_IGNORED_FACT_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "for", "from", "has", "have", "in", "is", "it", "of",
    "on", "or", "that", "the", "this", "to", "with", "will",
}

_NON_ENGLISH_LANGUAGES = {
    "hi-IN", "te-IN", "ta-IN", "kn-IN", "ml-IN",
}


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _clean_lang_map(value: Any) -> Dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    result: Dict[str, str] = {}
    for raw_language, raw_text in value.items():
        language = str(raw_language or "").strip()
        text = str(raw_text or "").strip()
        if language and text:
            result[language] = text
    return result


def _stage_dialogue(stage: Mapping[str, Any]) -> Dict[str, str]:
    result = _clean_lang_map(
        stage.get("bot_by_language")
        or stage.get("bot_i18n")
        or stage.get("localized_bot")
    )
    raw_bot = stage.get("bot")
    if isinstance(raw_bot, Mapping):
        for language, text in _clean_lang_map(raw_bot).items():
            result.setdefault(language, text)
    else:
        text = str(raw_bot or "").strip()
        if text:
            result.setdefault("en-IN", text)
    return result


def _intent_dialogue(item: Mapping[str, Any]) -> Dict[str, str]:
    result = _clean_lang_map(
        item.get("answer_by_language")
        or item.get("answer_i18n")
        or item.get("localized_answer")
    )
    raw_answer = item.get("answer")
    if isinstance(raw_answer, Mapping):
        for language, text in _clean_lang_map(raw_answer).items():
            result.setdefault(language, text)
    else:
        text = str(raw_answer or "").strip()
        if text:
            result.setdefault("en-IN", text)
    return result


def _fact_tokens(text: str) -> set:
    words = set(
        re.findall(r"[a-z0-9]+", str(text or "").lower())
    ) - _IGNORED_FACT_WORDS
    # Same reason as the approval gate: "cancelling" must reach "cancel",
    # or a rule the bot plainly speaks scores as unstated.
    return {word_stem(word) for word in words}


def _structure_score(stages: Mapping[str, Any]) -> float:
    if not stages:
        return 0.0
    present = _REQUIRED_STAGES & set(stages.keys())
    return len(present) / len(_REQUIRED_STAGES)


def _facts_score(
    config: Mapping[str, Any],
    spoken_text: str,
) -> float:
    business_rules = [
        str(item).strip()
        for item in _as_list(config.get("business_rules"))
        if str(item).strip()
    ]
    mandatory = [
        str(item).strip()
        for item in _as_list(config.get("mandatory_statements"))
        if str(item).strip()
    ]

    factual_text = " ".join(business_rules + mandatory)
    factual_numbers = set(
        re.findall(r"(?<!\w)\d+(?:[.,]\d+)?", factual_text)
    )
    # A number spoken as a word states the fact: "the six-digit postal code".
    spoken_numbers = set(
        re.findall(r"(?<!\w)\d+(?:[.,]\d+)?", spoken_text)
    ) | spoken_number_words(spoken_text)

    if factual_numbers:
        numeric_cov = len(factual_numbers & spoken_numbers) / len(
            factual_numbers
        )
    else:
        numeric_cov = 0.0

    spoken_tokens = _fact_tokens(spoken_text)
    scored_rules = 0
    covered_rules = 0
    for rule in business_rules:
        rule_tokens = _fact_tokens(rule)
        if len(rule_tokens) < 2:
            continue
        scored_rules += 1
        required = max(2, (len(rule_tokens) + 1) // 2)
        if len(rule_tokens & spoken_tokens) >= required:
            covered_rules += 1

    rule_cov = covered_rules / scored_rules if scored_rules else 0.0

    if not factual_numbers and not scored_rules:
        # No approved facts at all: this is the thin-document signature.
        return 0.0

    # Average only the components that actually exist so a fact set with
    # rules but no numbers is not unfairly halved.
    present_components = []
    if factual_numbers:
        present_components.append(numeric_cov)
    if scored_rules:
        present_components.append(rule_cov)
    return sum(present_components) / len(present_components)


def _local_intent_target(config: Mapping[str, Any]) -> int:
    """Depth target for this campaign: source-derived when available."""

    raw = config.get("expected_local_intents")
    try:
        expected = int(raw)
    except (TypeError, ValueError):
        return LOCAL_INTENT_TARGET
    # A campaign must still clear a real bar: the derived value is only trusted
    # when it asks for at least as much as the legacy floor, so an unusually
    # bare document cannot lower its own passing grade.
    return max(expected, LOCAL_INTENT_TARGET)


def _usable_local_intents(local_intents: Mapping[str, Any]) -> List[str]:
    usable: List[str] = []
    for name, item in local_intents.items():
        if not isinstance(item, Mapping):
            continue
        phrases = [
            str(phrase).strip()
            for phrase in _as_list(item.get("phrases"))
            if str(phrase).strip()
        ]
        dialogue = _intent_dialogue(item)
        answer = dialogue.get("en-IN") or ""
        if len(phrases) >= 2 and answer:
            usable.append(str(name))
    return usable


def _bilingual_score(
    config: Mapping[str, Any],
    stages: Mapping[str, Any],
    local_intents: Mapping[str, Any],
) -> float:
    supported = {
        str(code).strip()
        for code in _as_list(config.get("supported_languages"))
        if str(code).strip()
    }
    needs_non_english = bool(supported & _NON_ENGLISH_LANGUAGES)
    if not needs_non_english:
        # English-only campaign: bilingual coverage is not required.
        return 1.0

    total = 0
    covered = 0
    for stage in stages.values():
        if not isinstance(stage, Mapping):
            continue
        dialogue = _stage_dialogue(stage)
        if not dialogue.get("en-IN"):
            continue
        total += 1
        if any(dialogue.get(code) for code in _NON_ENGLISH_LANGUAGES):
            covered += 1

    for item in local_intents.values():
        if not isinstance(item, Mapping):
            continue
        dialogue = _intent_dialogue(item)
        if not dialogue.get("en-IN"):
            continue
        total += 1
        if any(dialogue.get(code) for code in _NON_ENGLISH_LANGUAGES):
            covered += 1

    return covered / total if total else 0.0


def compute_compile_depth(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Score how deep (fast + grounded) a compiled campaign is, 0-100."""

    stages = config.get("stages")
    if not isinstance(stages, Mapping):
        stages = {}

    local_intents = config.get("local_intents")
    if not isinstance(local_intents, Mapping):
        local_intents = {}

    faq = config.get("faq")
    faq_count = len(faq) if isinstance(faq, Mapping) else len(_as_list(faq))

    spoken_bits: List[str] = []
    for stage in stages.values():
        if isinstance(stage, Mapping):
            spoken_bits.extend(_stage_dialogue(stage).values())
    spoken_text = " ".join(spoken_bits)

    usable_intents = _usable_local_intents(local_intents)
    target = _local_intent_target(config)

    fractions = {
        "structure": _structure_score(stages),
        "facts": _facts_score(config, spoken_text),
        "local_intents": min(
            1.0, len(usable_intents) / target
        ),
        "faq": min(1.0, faq_count / FAQ_TARGET),
        "bilingual": _bilingual_score(config, stages, local_intents),
    }

    breakdown = {
        name: round(fraction * _WEIGHTS[name], 1)
        for name, fraction in fractions.items()
    }
    score = int(round(sum(breakdown.values())))

    return {
        "score": score,
        "breakdown": breakdown,
        "fractions": {
            name: round(value, 3)
            for name, value in fractions.items()
        },
        "usable_local_intents": len(usable_intents),
        "local_intent_target": target,
        "faq_count": faq_count,
    }
