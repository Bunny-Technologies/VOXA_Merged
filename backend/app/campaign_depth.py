"""Fact-seeded campaign depth analysis.

The compiler uses this module before Gemini so generated intents are driven by
facts present in the client source rather than by a generic prompt. The same
metadata is retained in compiled YAML so approval can deterministically prove
that every extractable fact has a bilingual local answer.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence


MIN_INTENT_PHRASES = 8
REQUIRED_DIALOGUE_LANGUAGES = ("en-IN", "hi-IN")

_CATEGORY_RULES = (
    (
        "ask_price",
        "price, premium, rate, EMI, or payable amount",
        r"\b(?:price|premium|cost|amount|emi|instal+ment|rate|payable)\b|"
        r"(?:₹|rs\.?|inr)\s*\d",
    ),
    (
        "ask_charges",
        "fees, charges, penalties, or taxes",
        r"\b(?:fee|fees|charge|charges|penalty|tax|processing fee)\b",
    ),
    (
        "ask_eligibility",
        "eligibility or qualification conditions",
        r"\b(?:eligible|eligibility|qualif(?:y|ies|ication)|age limit|"
        r"income requirement|who can apply)\b",
    ),
    (
        "ask_inclusions",
        "included benefits, features, or coverage",
        r"\b(?:benefit|benefits|include|included|inclusion|cover|coverage|"
        r"feature|features|entitlement)\b",
    ),
    (
        "ask_exclusions",
        "exclusions, restrictions, or items not covered",
        r"\b(?:exclude|excluded|exclusion|not covered|restriction|"
        r"not eligible|does not include|does not cover)\b",
    ),
    (
        "ask_validity",
        "validity, tenure, waiting period, deadline, or dates",
        r"\b(?:valid|validity|tenure|duration|waiting period|deadline|"
        r"expires?|expiry|effective date)\b|"
        r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|thirty|sixty|ninety|hundred|a|an)\s+(?:days?|months?|years?)\b",
    ),
    (
        "ask_process",
        "application, activation, service, or claim process",
        r"\b(?:process|procedure|steps?|apply|application|activate|"
        r"activation|claim|redeem|register|registered|registration|how to)\b",
    ),
    (
        "ask_documents",
        "documents or proofs required",
        r"\b(?:document|documents|proof|kyc|aadhaar|pan card|identity card)\b",
    ),
    (
        "ask_payment_methods",
        "supported payment methods",
        r"\b(?:payment method|pay by|credit card|debit card|upi|net banking|"
        r"cash|cheque|autopay)\b",
    ),
    (
        "ask_refund_cancellation",
        "refund or cancellation conditions",
        r"\b(?:refund|refundable|cancel|cancellation|terminate|termination)\b",
    ),
)

_UNIVERSAL_INTENTS = {
    "affirm",
    "negate",
    "callback",
    "callback_request",
    "repeat",
    "stop",
    "stop_dnc",
    "not_interested",
    "transfer",
    "transfer_request",
    "bot_identity",
    "identity",
    "wrong_person",
    "language_switch",
    "silence",
    "please_hold",
    "audio_check",
    "social_greeting",
    "goodbye",
    "confusion",
    "misheard_complaint",
    "multiple_calls",
    "service_issue",
    "voicemail",
}

_STAGE_ROUTE_PHRASES = {
    "affirm": (
        "yes",
        "yes please",
        "sure",
        "okay",
        "correct",
        "right",
        "hmm",
        "hm",
        "hmmm",
        "mhm",
        "mm hmm",
        "uh huh",
        "haan",
        "haan ji",
        "हाँ",
        "जी",
        "हम्म",
        # chirp_3 often returns English "yes" transliterated into Devanagari.
        "यस",
        "येस",
    ),
    "negate": (
        "no",
        "no thanks",
        "not now",
        "do not continue",
        "I do not want this",
        "nahi",
        "nahi chahiye",
        "abhi nahi",
        "नहीं",
        "नहीं चाहिए",
        "अभी नहीं",
    ),
    "callback": (
        "call me later",
        "can you call later",
        "call back later",
        "I am busy",
        "not a good time",
        "baad mein call karein",
        "abhi busy hoon",
        "बाद में कॉल करें",
        "अभी व्यस्त हूँ",
        "कॉल मी लेटर",
        "कैन यू कॉल लेटर",
    ),
}

_AFFIRM_CONTEXT_PHRASES = {
    "identity": (
        "speaking",
        "yes speaking",
        "yes I am",
        "this is me",
        "that is correct",
        "ji speaking",
        "main bol raha hoon",
        "main bol rahi hoon",
        "हाँ मैं बोल रहा हूँ",
        "हाँ मैं बोल रही हूँ",
        "यस आई एम स्पीकिंग",
        "येस आई एम स्पीकिंग",
        "यस स्पीकिंग",
        "स्पीकिंग",
        "बोल रहा हूँ",
        "बोल रही हूँ",
    ),
    "permission": (
        "go ahead",
        "please go ahead",
        "tell me",
        "please tell me",
        "please share",
        "you can share",
        "yes you can",
        "sure you can",
        "bataiye",
        "aap bataiye",
        "हाँ बताइए",
        "जी बताइए",
        "बताइए",
        "बोलिए",
        "बोलिये",
        "कंटिन्यू",
        "यू कैन कंटिन्यू",
        "प्लीज शेयर",
        "यस यू कैन",
    ),
}

_IDENTITY_IMPLICIT_PERMISSION_PHRASES = (
    "tell me",
    "continue",
    "please continue",
    "you can continue",
    "बताइए",
    "बोलिए",
    "बोलिये",
    "कंटिन्यू",
    "यू कैन कंटिन्यू",
)

_QUESTIONNAIRE = {
    "ask_price": "What exact price, premium, rate, EMI, or amount may the bot quote?",
    "ask_charges": "Which fees, taxes, penalties, or processing charges apply?",
    "ask_eligibility": "Who is eligible, and what conditions must they meet?",
    "ask_inclusions": "Which benefits, features, or items are included?",
    "ask_exclusions": "Which exclusions, restrictions, or non-covered items must be disclosed?",
    "ask_validity": "What validity, tenure, waiting period, or deadline applies?",
    "ask_process": "What exact steps should the customer follow?",
    "ask_documents": "Which documents or proofs are required?",
    "ask_payment_methods": "Which payment methods are accepted?",
    "ask_refund_cancellation": "What are the refund and cancellation conditions?",
}

_OFFER_EXPECTED = (
    "ask_price",
    "ask_eligibility",
    "ask_inclusions",
    "ask_exclusions",
    "ask_validity",
    "ask_process",
    "ask_charges",
)

# Surveys and grievance-feedback calls only gather input, so they get no
# objection-handling bank. Every other type persuades the caller toward an
# action (buy, pay, renew, subscribe, retain) and earns the full bank.
# Deny-list by design: Gemini sometimes returns a campaign_type outside the
# documented enum (e.g. "renewal"), and an allow-list silently stripped that
# campaign's entire conversational depth instead of failing loudly.
_INPUT_ONLY_CAMPAIGN_TYPES = {
    "survey",
    "grievance_feedback",
}


def seeds_conversational_depth(campaign_type: str) -> bool:
    """True when the campaign persuades and therefore earns the full bank."""

    return (
        str(campaign_type or "").strip().lower()
        not in _INPUT_ONLY_CAMPAIGN_TYPES
    )


# What a citizen actually asks when a government or institutional survey
# rings them. Input-only campaigns were excluded from the persuasion bank and
# given nothing in its place, so a survey carried no conversational intents at
# all and every one of these questions fell through to Gemini -- which
# answered some and returned nothing for others, leaving the bot to blame the
# line and re-ask (client calls 2026-09-07). A survey does not need objection
# rebuttals; it needs to explain itself.
#
# Not source-gated, for the same reason objection rebuttals are not: the
# answer comes from the campaign's own approved fields -- objective,
# bot_identity, business_rules, mandatory_statements, prohibited_claims -- not
# from a fact snippet in the document. That is also what keeps them safe: a
# survey may not promise an outcome, so 'will_this_help' has to be answered
# from prohibited_claims.
_CIVIC_INTENTS = {
    "survey_purpose": (
        "Caller asks what this call or survey is for, why it is being "
        "conducted, or what will be done with their feedback."
    ),
    "survey_who_is_calling": (
        "Caller asks which office, department, or organisation is calling "
        "and whether it is genuine."
    ),
    "survey_how_got_number": (
        "Caller asks how their phone number or details were obtained."
    ),
    "survey_will_this_help": (
        "Caller asks whether answering will actually get their problem "
        "solved. Must acknowledge honestly without promising an outcome."
    ),
    "survey_when_resolved": (
        "Caller asks when their pending matter will be resolved or paid. "
        "Must not commit a date the source does not state."
    ),
    "survey_data_privacy": (
        "Caller asks whether their answers are confidential, recorded, or "
        "shared, or worries about misuse."
    ),
    "survey_how_long": (
        "Caller asks how long the survey will take or how many questions "
        "remain."
    ),
    "survey_who_sees_answers": (
        "Caller asks who reads the feedback or whether an officer will see "
        "their complaint about the process."
    ),
}

# Objection rebuttals are UNIVERSAL to selling: every outbound persuasion call
# meets "too costly", "cheaper elsewhere", "let me think", "already have one",
# etc. Unlike fact intents they are not gated on a matching source snippet -
# they are seeded for every conversational campaign so the bot answers them
# locally (near-zero latency) instead of falling to the LLM. The *rebuttal* is
# campaign-specific persuasion the compiler writes from the value proposition,
# under a hard guardrail: it may reason about value/continuity/risk but must
# not state any new number, price, discount, percentage, guarantee, or benefit
# that is not already in the client source. This mirrors the HDFC gold script,
# whose depth is dominated by ~21 objection intents.
_OBJECTION_INTENTS = {
    "objection_price_high": (
        "Caller feels the price, premium, or amount is too high or "
        "hard to justify."
    ),
    "objection_cheaper_elsewhere": (
        "Caller says another provider or competitor offers it cheaper."
    ),
    "objection_think_about_it": (
        "Caller wants time to think or will decide later."
    ),
    "objection_consult_family": (
        "Caller needs to consult a spouse, partner, or family before deciding."
    ),
    "objection_already_have": (
        "Caller says they already have a similar product or service."
    ),
    "objection_no_need": (
        "Caller does not see a need or feels satisfied without it."
    ),
    "objection_trust": (
        "Caller doubts the call is genuine, fears fraud, or hesitates to "
        "pay or share anything online."
    ),
    "objection_send_info": (
        "Caller asks to just be sent details or a brochure instead of "
        "discussing now."
    ),
    "objection_affordability": (
        "Caller has a genuine financial constraint right now."
    ),
    "objection_switch_leave": (
        "Caller wants to cancel, discontinue, port out, or switch away."
    ),
}

# Empathy / service intents acknowledge a grievance and route safely. Their
# answer is acknowledgement plus the campaign's approved safe next step
# (human handoff or care channel); it must not invent facts either.
_EMPATHY_INTENTS = {
    "service_bad_experience": (
        "Caller reports a past bad experience or poor service."
    ),
    "service_complaint": (
        "Caller raises an active complaint or grievance."
    ),
    "service_already_done": (
        "Caller says they already paid or already completed the action."
    ),
    "service_too_many_calls": (
        "Caller is annoyed at receiving repeated calls."
    ),
}

# Process / how-to guidance. The HDFC gold script devotes ~24 intents to walking
# the caller through a channel step by step, which is what makes it feel like a
# real agent. These are SOURCE-GATED: unlike an objection rebuttal, a process
# answer asserts how something actually works, so it may only be authored when
# the client source describes that channel or step. Omitting an inapplicable one
# is correct behaviour, not a depth failure.
_PROCESS_INTENTS = {
    "process_how_to_pay": (
        "How to make the payment or complete the required action."
    ),
    "process_online_steps": (
        "Step-by-step guidance through the website or customer portal."
    ),
    "process_app_steps": (
        "Step-by-step guidance through the mobile app."
    ),
    "process_action_link": (
        "Caller wants the payment or action link sent or resent."
    ),
    "process_documents_receive": (
        "How the caller receives documents, a receipt, or a copy."
    ),
    "process_update_details": (
        "How to update contact or personal details on the record."
    ),
    "process_kyc_verification": (
        "Identity or KYC verification, including a name mismatch."
    ),
    "process_technical_issue": (
        "A page, link, or transaction is failing and the caller is stuck."
    ),
    "process_otp_issue": (
        "The caller has not received the OTP or verification message."
    ),
    "process_modify_or_cancel": (
        "How to modify, add, remove, or cancel part of the arrangement."
    ),
    "process_service_request": (
        "How to raise a claim, ticket, or service request."
    ),
    "process_status_check": (
        "How to check the status of a payment, request, or claim."
    ),
}

# Optional upgrade / add-on pitch, source-gated the same way.
_UPSELL_INTENTS = {
    "upsell_upgrade_available": (
        "An upgrade, higher tier, or enhancement is available."
    ),
    "upsell_addon_details": (
        "Details of an optional add-on, rider, or extra benefit."
    ),
}

_VERTICAL_TEMPLATES = {
    "insurance": {
        "markers": ("policy", "premium", "claim", "hospital", "insured"),
        "expected": (
            "ask_price",
            "ask_eligibility",
            "ask_inclusions",
            "ask_exclusions",
            "ask_validity",
            "ask_process",
            "ask_documents",
        ),
    },
    "lending": {
        "markers": ("loan", "emi", "interest rate", "credit", "borrow"),
        "expected": (
            "ask_price",
            "ask_charges",
            "ask_eligibility",
            "ask_validity",
            "ask_process",
            "ask_documents",
            "ask_payment_methods",
        ),
    },
    "service": {
        "markers": ("service", "repair", "warranty", "subscription", "visit"),
        "expected": (
            "ask_price",
            "ask_inclusions",
            "ask_exclusions",
            "ask_validity",
            "ask_process",
            "ask_refund_cancellation",
        ),
    },
}


# Every name owned by some campaign type's bank. Used to spot an intent that
# leaked in from a bank this campaign does not use -- the only case safe to
# drop automatically, since a campaign-specific intent could legitimately
# carry any name at all.
_ALL_BANK_INTENTS = frozenset(
    re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    for name in (
        *_OBJECTION_INTENTS,
        *_EMPATHY_INTENTS,
        *_PROCESS_INTENTS,
        *_UPSELL_INTENTS,
        *_CIVIC_INTENTS,
    )
)


def canonical_intent_name(value: Any) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower())
    return name.strip("_")


def _as_list_local(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def is_universal_intent(value: Any) -> bool:
    return canonical_intent_name(value) in _UNIVERSAL_INTENTS


# Authors annotate scripts with flow directions the caller never hears:
# '➔ [Call Terminate / end_call]', '(Wait for response)', '[branch to Q5]'.
# These were being read as client facts. The PM-KISAN grievance script says
# '[Call Terminate / end_call]' twice, and the word "terminate" matches the
# refund/cancellation category pattern, so a government feedback survey
# compiled with exactly one "fact category" -- 'refund or cancellation
# conditions' -- whose facts were the bot's two goodbye lines. That single
# spurious match then satisfied analyze_fact_coverage, which only inspects
# the skeleton, and the campaign was approved with no grounded intents at all
# (found 2026-09-07 auditing PM_KISAN_GRIEVANCE_SURVEY_UAT_005).
#
# The spoken text on the line is kept; only the direction is removed.
_STAGE_DIRECTION_RE = re.compile(
    r"""
      \s*[➔→⇒>]+\s*\[[^\]]*\]   # arrow into a bracketed direction
    | \[[^\]]*\]                 # any bracketed direction
    | \(\s*(?:wait|pause|repeat|loop|branch|goto|go\s+to|if\b)[^)]*\)
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)


def _strip_stage_directions(line: str) -> str:
    """Drop author flow annotations, keeping the words the caller hears."""

    return re.sub(r"\s+", " ", _STAGE_DIRECTION_RE.sub(" ", line)).strip(
        " \t-*•:"
    )


# A business rule tells the bot what is TRUE ("installation is free within
# 30 days"); a stage direction tells it what to DO ("the bot confirms
# cancellation and closes the call politely"). Only the first can be spoken,
# so only the first can be required to appear in customer-facing dialogue.
# Requiring the second is unsatisfiable: there is no wording that puts
# "the bot closes the call politely" into a line a caller hears, so the
# repair loop burns every attempt on it and the compile fails. That is what
# blocked the client's INDO_GYSER_INSTALLATION compile on 2026-09-08
# (422 after two repairs, compile_depth_score 95).
#
# The discriminator is the third-person reference to the bot itself. A real
# fact can mention an "agent" ("a service agent will visit in 48 hours") and
# must keep being checked, so "agent" alone is deliberately not a signal.
_BOT_ACTOR_RE = re.compile(
    r"\b(?:the\s+|this\s+|our\s+)?"
    r"(?:bot|voice\s?bot|chat\s?bot|ivr|virtual\s+assistant|"
    r"ai\s+assistant|automated\s+(?:assistant|system|agent|caller))\b",
    flags=re.IGNORECASE,
)


def describes_bot_behaviour(text: str) -> bool:
    """True when a rule directs the bot rather than stating a fact."""

    return bool(_BOT_ACTOR_RE.search(str(text or "")))




def _source_units(source_text: str) -> List[Dict[str, Any]]:
    units: List[Dict[str, Any]] = []
    source_id = "source"
    for line_number, raw_line in enumerate(
        str(source_text or "").splitlines(),
        start=1,
    ):
        line = re.sub(r"\s+", " ", raw_line).strip(" \t-*•")
        if not line:
            continue
        source_marker = re.fullmatch(
            r"\[SOURCE:\s*([A-Za-z0-9._-]+)\]",
            line,
            flags=re.IGNORECASE,
        )
        if source_marker:
            source_id = source_marker.group(1)
            continue
        line = _strip_stage_directions(line)
        if not line:
            continue
        for part in re.split(r"(?<=[.!?])\s+", line):
            text = part.strip()
            if len(text) < 8:
                continue
            units.append(
                {
                    "text": text[:600],
                    "source_ref": f"{source_id}:line:{line_number}",
                }
            )
    return units


# Distinguish author instructions and social closings from customer facts.
_NON_FACT_DIRECTIVE = re.compile(
    r"^(?:do not|don't|never|avoid)\s+(?:invent|fabricate|claim that|promise|"
    r"pressure|mislead)\b|"
    r"^(?:wait for (?:the )?(?:customer|caller|response|answer)|ask one question|end the call|only call authorized)\b|"
    r"^if\s+(?:the\s+)?(?:customer|caller)\s+(?:asks to stop|opts out)\b",
    re.IGNORECASE,
)
_SOCIAL_CLOSING = re.compile(
    r"^(?:have a (?:great|good|nice|wonderful|lovely|pleasant) "
    r"(?:day|evening|week|weekend)|goodbye|bye|thank you|thanks)"
    r"[.! ]*$", re.IGNORECASE,
)


def _fact_source_units(source_text: str) -> List[Dict[str, Any]]:
    """Keep original line references; exclude only clear non-fact utterances."""
    result = []
    for unit in _source_units(source_text):
        text = re.sub(r"^(?:bot|agent|assistant)\s*:\s*", "", unit["text"], flags=re.I)
        if _NON_FACT_DIRECTIVE.search(text) or _SOCIAL_CLOSING.fullmatch(text):
            continue
        result.append(unit)
    return result


def extract_fact_skeleton(source_text: str) -> List[Dict[str, Any]]:
    """Extract fact categories and auditable source snippets."""

    units = _fact_source_units(source_text)
    skeleton: List[Dict[str, Any]] = []
    for intent, description, pattern in _CATEGORY_RULES:
        matches = [
            unit
            for unit in units
            if re.search(pattern, unit["text"], flags=re.IGNORECASE)
        ]
        if not matches:
            continue
        skeleton.append(
            {
                "intent": intent,
                "description": description,
                "facts": matches[:8],
            }
        )
    return skeleton


def infer_vertical(source_text: str) -> str:
    value = " ".join(unit["text"] for unit in _fact_source_units(source_text)).lower()
    scores = {
        name: sum(1 for marker in template["markers"]
                  if re.search(r"\b" + re.escape(marker) + r"\b", value))
        for name, template in _VERTICAL_TEMPLATES.items()
    }
    vertical, score = max(scores.items(), key=lambda item: item[1])
    # One ambiguous word is insufficient to establish an industry.
    return vertical if score >= 2 and list(scores.values()).count(score) == 1 else "generic"


def build_fact_questionnaire(
    fact_skeleton: Sequence[Mapping[str, Any]],
    campaign_type: str,
    vertical: str = "generic",
) -> List[Dict[str, str]]:
    """Return client questions for common offer facts absent from the source."""

    if not seeds_conversational_depth(campaign_type):
        return []
    present = {
        canonical_intent_name(item.get("intent"))
        for item in fact_skeleton
        if isinstance(item, Mapping)
    }
    expected = tuple(
        _VERTICAL_TEMPLATES.get(vertical, {}).get(
            "expected",
            (),
        )
    )
    return [
        {
            "intent": intent,
            "question": _QUESTIONNAIRE[intent],
            "reason": "No approved source fact was found.",
        }
        for intent in expected
        if intent not in present
    ]


def fact_skeleton_prompt(skeleton: Sequence[Mapping[str, Any]]) -> str:
    """Build a concise deterministic instruction block for Gemini."""

    if not skeleton:
        return (
            "No campaign-specific fact category was deterministically extracted. "
            "This is valid for a feedback, intake, or other fact-light campaign. "
            "Do not invent local answers or report missing facts unless required "
            "by the actual source objective."
        )
    lines = [
        "REQUIRED FACT-SEEDED LOCAL INTENTS:",
        "Use these exact intent keys. Every key needs at least 8 varied phrases "
        "(English, Hinglish, and Devanagari), en-IN + hi-IN answers, "
        "resume_after_answer=true, and the listed source_ref values.",
    ]
    for item in skeleton:
        facts = item.get("facts") or []
        refs = ", ".join(
            str(fact.get("source_ref") or "")
            for fact in facts
            if isinstance(fact, Mapping)
        )
        snippets = " | ".join(
            str(fact.get("text") or "")[:240]
            for fact in facts
            if isinstance(fact, Mapping)
        )
        lines.append(
            f"- {item.get('intent')}: {item.get('description')}; "
            f"source_refs=[{refs}]; approved_facts={snippets}"
        )
    return "\n".join(lines)


# A source-gated intent is only expected when the client document actually
# describes that channel or step. These markers make "does the source support
# it?" deterministic, so the depth target is derived from the document instead
# of a hand-picked constant.
_GATED_SOURCE_MARKERS = {
    "process_how_to_pay": r"\b(?:pay|payment|premium|renew|instal+ment|due)\b",
    "process_online_steps": (
        r"\b(?:website|portal|online|log ?in|sign ?in)\b|\.com\b"
    ),
    "process_app_steps": r"\b(?:app|mobile app|application)\b",
    "process_action_link": r"\blink\b",
    "process_documents_receive": (
        r"\b(?:document|documents|receipt|policy copy|hard copy|certificate)\b"
    ),
    "process_update_details": (
        r"\b(?:update|change)\b[^.]{0,40}"
        r"\b(?:contact|mobile|email|address|detail|details)\b"
    ),
    "process_kyc_verification": (
        r"\b(?:kyc|name mismatch|identity|pehchaan|aadhaar|verification)\b"
    ),
    "process_technical_issue": (
        r"\b(?:glitch|not working|fails?|failed|error|retry|try again|"
        r"clear browsing)\b"
    ),
    "process_otp_issue": r"\botp\b",
    "process_modify_or_cancel": (
        r"\b(?:cancel|cancellation|modify|remove|delete|add(?:ed|ing)? "
        r"(?:a )?member|downgrade|terminate)\b"
    ),
    "process_service_request": (
        r"\b(?:claim|ticket|service request|complaint|grievance)\b"
    ),
    "process_status_check": r"\bstatus\b",
    "upsell_upgrade_available": (
        r"\b(?:upgrade|higher sum|enhance|top ?up|superior)\b"
    ),
    "upsell_addon_details": r"\b(?:rider|add[- ]?on|addon|optional cover)\b",
}


def supported_gated_intents(
    source_text: str,
    campaign_type: str,
) -> List[str]:
    """Source-gated conversational intents the client document can support."""

    if not seeds_conversational_depth(campaign_type):
        return []
    value = " ".join(unit["text"] for unit in _fact_source_units(source_text))
    return [
        intent
        for intent, pattern in _GATED_SOURCE_MARKERS.items()
        if re.search(pattern, value, flags=re.IGNORECASE)
    ]


def expected_local_intent_count(
    source_text: str,
    campaign_type: str,
) -> int:
    """Depth target for THIS campaign, derived from its own source.

    Full depth = the always-applicable objection + empathy bank, plus every
    source-gated process/upgrade intent the document supports, plus every fact
    category extractable from the document. A thin brief is therefore not
    punished for facts it does not contain, and a rich brief is held to the full
    ~37-intent depth the compiler can now reach.
    """

    seeds = standard_conversational_intents(campaign_type)
    unconditional = len(
        [seed for seed in seeds if not seed["source_gated"]]
    )
    gated = len(supported_gated_intents(source_text, campaign_type))
    facts = len(extract_fact_skeleton(source_text))
    return unconditional + gated + facts


def standard_conversational_intents(
    campaign_type: str,
) -> List[Dict[str, str]]:
    """Objection + empathy intents seeded for every persuasion campaign.

    Returns an empty list for survey / grievance-feedback campaigns, which only
    collect input and must not carry a sales objection bank.
    """

    if not seeds_conversational_depth(campaign_type):
        # An input-only campaign gets its own bank rather than nothing. It
        # asks questions instead of selling, so it needs to explain itself,
        # not rebut objections.
        return [
            {
                "intent": intent,
                "family": "civic",
                "description": description,
                "source_gated": False,
            }
            for intent, description in _CIVIC_INTENTS.items()
        ]
    seeds: List[Dict[str, str]] = []
    for family, bank, gated in (
        ("objection", _OBJECTION_INTENTS, False),
        ("empathy", _EMPATHY_INTENTS, False),
        ("process", _PROCESS_INTENTS, True),
        ("upsell", _UPSELL_INTENTS, True),
    ):
        for intent, description in bank.items():
            seeds.append(
                {
                    "intent": intent,
                    "family": family,
                    "description": description,
                    "source_gated": gated,
                }
            )
    return seeds


def conversational_intent_prompt(campaign_type: str) -> str:
    """Deterministic instruction block for the objection + empathy bank."""

    seeds = standard_conversational_intents(campaign_type)
    if not seeds:
        return ""
    mandatory = [seed for seed in seeds if not seed["source_gated"]]
    gated = [seed for seed in seeds if seed["source_gated"]]
    lines = [
        "OPTIONAL CAMPAIGN-RELEVANT CONVERSATIONAL LOCAL INTENTS:",
        "These make the bot handle push-back, grievances, and how-to questions "
        "locally instead of falling back to the LLM. Author relevant entries as a "
        "local_intent with a clear description, at least 8 varied customer "
        "phrases (English, Hinglish, and Devanagari), en-IN + hi-IN answers, "
        "priority 70-85, and resume_after_answer=true.",
        "",
        "A. OPTIONAL (objection handling + empathy). Use only entries relevant "
        "to the source objective:",
    ]
    for seed in mandatory:
        lines.append(
            f"- {seed['intent']} [{seed['family']}]: {seed['description']}"
        )
    lines.extend(
        [
            "",
            "B. AUTHOR ONLY WHERE THE CLIENT SOURCE DESCRIBES IT (process "
            "guidance + upgrades). A process answer asserts how something "
            "actually works, so skip any that the document does not cover - "
            "skipping is correct, inventing steps is not:",
        ]
    )
    for seed in gated:
        lines.append(
            f"- {seed['intent']} [{seed['family']}]: {seed['description']}"
        )
    lines.extend(
        [
            "",
            "GROUNDING GUARDRAIL: a rebuttal or acknowledgement may reason "
            "about value, continuity, peace of mind, and risk in general "
            "terms, but it MUST NOT introduce any number, price, discount, "
            "percentage, timeline, guarantee, benefit, or eligibility rule "
            "that is not already in the client source. Never counter a price "
            "objection by inventing a discount or a price-match. Never "
            "promise an outcome. Honour prohibited_claims.",
            "CREDENTIAL RULE: the trust rebuttal is the one place a credential "
            "may be named, and only as an explicit assurance - state that the "
            "bot never asks for an OTP, PIN, CVV, or password. Never phrase it "
            "as a request, and never name a credential anywhere else.",
            "TONE: warm, unhurried, never pressuring. End each answer with a "
            "soft check-in that invites the caller's decision or next "
            "question.",
        ]
    )
    # The compile prompt is assembled before campaign_type is known -- Gemini
    # decides the type in the same pass -- so both banks are emitted and the
    # model is told which one applies. Section C used to be absent entirely,
    # which is why surveys were authored with sales-empathy intents like
    # service_bad_experience and had nothing to answer a citizen's actual
    # questions with.
    lines.extend(
        [
            "",
            "C. FOR survey AND grievance_feedback CAMPAIGNS ONLY: author "
            "RELEVANT intents below INSTEAD OF lists A and B. A survey does not "
            "sell, so it has no objections to rebut; what it must do is "
            "explain itself to the person answering. Same depth "
            "requirements as above (8+ varied phrases per intent, both "
            "languages).",
        ]
    )
    for intent, description in _CIVIC_INTENTS.items():
        lines.append(f"- {intent} [civic]: {description}")
    lines.extend(
        [
            "",
            "SURVEY GROUNDING GUARDRAIL: answer from the campaign's own "
            "objective, bot_identity, mandatory_statements and "
            "business_rules. A survey may NOT promise that answering will "
            "resolve the caller's matter, and may NOT state a resolution or "
            "payment date the source does not give. Acknowledge honestly, "
            "say what the feedback is used for, and return to the question.",
        ]
    )
    return "\n".join(lines)


_CURRENCY_NUMBER_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s*%|"
    r"\b\d[\d,]*(?:\.\d+)?\b",
    flags=re.IGNORECASE,
)


def _grounding_number_tokens(text: str) -> set:
    tokens = set()
    for match in _CURRENCY_NUMBER_RE.findall(str(text or "")):
        digits = re.sub(r"[^\d.]", "", match)
        if digits:
            tokens.add(digits.rstrip("."))
    return tokens


def grounding_number_universe(config: Mapping[str, Any]) -> set:
    """Numeric tokens the bot is approved to speak, drawn from the config.

    Grounds the anti-hallucination check without the raw source: extracted
    fact snippets, business rules, mandatory statements, and every FAQ answer
    are the client-approved fact universe.
    """

    parts: List[str] = []
    for rule in _as_list_local(config.get("business_rules")):
        parts.append(str(rule))
    for rule in _as_list_local(config.get("mandatory_statements")):
        parts.append(str(rule))
    skeleton = config.get("fact_skeleton")
    if isinstance(skeleton, Sequence) and not isinstance(skeleton, (str, bytes)):
        for seed in skeleton:
            if not isinstance(seed, Mapping):
                continue
            for fact in seed.get("facts") or []:
                if isinstance(fact, Mapping):
                    parts.append(str(fact.get("text") or ""))
    faq = config.get("faq")
    if isinstance(faq, Mapping):
        for item in faq.values():
            if isinstance(item, Mapping):
                parts.extend(_answer_map(item).values())
    numbers: set = set()
    for part in parts:
        numbers |= _grounding_number_tokens(part)
    return numbers


def ungrounded_conversational_numbers(
    config: Mapping[str, Any],
) -> List[Dict[str, str]]:
    """Objection/empathy answers must invent no numeric facts.

    Returns one entry per conversational intent whose answer states a number,
    currency amount, or percentage that never appears in the client-approved
    fact universe. Callers surface these as review warnings so a persuasion
    rebuttal can never silently fabricate a discount, price, or guarantee.
    """

    local_intents = config.get("local_intents")
    if not isinstance(local_intents, Mapping):
        return []
    conversational = {
        canonical_intent_name(seed["intent"])
        for seed in standard_conversational_intents(
            str(config.get("campaign_type") or "generic")
        )
    }
    source_numbers = grounding_number_universe(config)
    findings: List[Dict[str, str]] = []
    for name, item in local_intents.items():
        if canonical_intent_name(name) not in conversational:
            continue
        if not isinstance(item, Mapping):
            continue
        answer_numbers: set = set()
        for text in _answer_map(item).values():
            answer_numbers |= _grounding_number_tokens(text)
        invented = sorted(answer_numbers - source_numbers)
        if invented:
            findings.append(
                {
                    "intent": canonical_intent_name(name),
                    "invented_values": ", ".join(invented),
                }
            )
    return findings


def _answer_map(item: Mapping[str, Any]) -> Dict[str, str]:
    raw = item.get("answer_by_language")
    answers = {
        str(language): str(text or "").strip()
        for language, text in (raw.items() if isinstance(raw, Mapping) else [])
        if str(text or "").strip()
    }
    answer = str(item.get("answer") or "").strip()
    if answer:
        answers.setdefault("en-IN", answer)
    return answers


_IDENTITY_STAGE_MARKERS = (
    "am i speaking",
    "speaking with",
    "is this ",
)

_PERMISSION_STAGE_MARKERS = (
    "may i",
    "shall i",
    "can i",
    "would you like me",
    "go ahead",
    "share",
    "send",
    "continue",
    "minutes of your time",
)


def universal_route_phrases(stage_def: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Universal yes/no/callback vocabulary for a stage's routes.

    This is application-layer conversation vocabulary (the same "yes", "no",
    "call me later" in every campaign), so it lives in one place and is applied
    at match time. Campaigns do not carry a copy in their compiled YAML; the
    compiler authors only the campaign-specific contextual phrasing. Which
    context bank an affirm route uses is inferred from the line the bot actually
    speaks, so an identity question accepts "speaking" and a permission question
    accepts "please share".
    """

    if not isinstance(stage_def, Mapping):
        return {}
    routes = stage_def.get("routes")
    if not isinstance(routes, Mapping):
        return {}

    stage_text = " ".join(
        (
            str(stage_def.get("capture") or ""),
            str(stage_def.get("bot") or ""),
        )
    ).lower()

    result: Dict[str, List[str]] = {}
    for raw_route in routes:
        route = canonical_intent_name(raw_route)
        phrases = list(_STAGE_ROUTE_PHRASES.get(route) or ())
        if route == "affirm":
            if any(m in stage_text for m in _IDENTITY_STAGE_MARKERS):
                phrases.extend(_AFFIRM_CONTEXT_PHRASES["identity"])
                # Callers often answer an identity question implicitly with
                # "tell me" / "you can continue". That grants permission and
                # confirms the person strongly enough to enter the pitch.
                phrases.extend(_IDENTITY_IMPLICIT_PERMISSION_PHRASES)
            elif any(m in stage_text for m in _PERMISSION_STAGE_MARKERS):
                phrases.extend(_AFFIRM_CONTEXT_PHRASES["permission"])
        if phrases:
            result[route] = list(dict.fromkeys(phrases))
    return result


def universal_phrase_set() -> set:
    """Every universal route phrase, lowercased, for collision checks.

    The compile-time intent-deepening pass must never add a phrase to a
    campaign bucket that the application-layer universal bank already owns,
    because universals are matched first and a duplicate would only invite
    cross-route ambiguity.
    """

    out: set = set()
    for phrases in _STAGE_ROUTE_PHRASES.values():
        out.update(str(p).strip().lower() for p in phrases)
    for phrases in _AFFIRM_CONTEXT_PHRASES.values():
        out.update(str(p).strip().lower() for p in phrases)
    out.update(
        str(p).strip().lower()
        for p in _IDENTITY_IMPLICIT_PERMISSION_PHRASES
    )
    return out


def normalize_depth_content(
    config: MutableMapping[str, Any],
    source_text: str,
) -> None:
    """Strip universal pollution, add provenance, and create FAQ twins."""

    skeleton = extract_fact_skeleton(source_text)
    vertical = infer_vertical(source_text)
    campaign_type = str(config.get("campaign_type") or "generic")
    config["depth_contract_version"] = 2
    config["fact_skeleton"] = skeleton
    config["vertical_template"] = vertical
    config["fact_questionnaire"] = build_fact_questionnaire(
        skeleton,
        campaign_type,
        vertical,
    )
    conversational_seeds = standard_conversational_intents(campaign_type)
    config["conversational_intents"] = conversational_seeds
    config["supported_gated_intents"] = supported_gated_intents(
        source_text,
        campaign_type,
    )
    config["expected_local_intents"] = expected_local_intent_count(
        source_text,
        campaign_type,
    )
    family_by_intent = {
        canonical_intent_name(seed["intent"]): seed["family"]
        for seed in conversational_seeds
    }

    raw_intents = config.get("local_intents")
    if not isinstance(raw_intents, Mapping):
        raw_intents = {}
    local_intents: Dict[str, Dict[str, Any]] = {}
    dropped_ungrounded: List[str] = []
    skeleton_by_intent = {
        canonical_intent_name(item.get("intent")): item
        for item in skeleton
    }
    for raw_name, raw_item in raw_intents.items():
        name = canonical_intent_name(raw_name)
        if is_universal_intent(name) or not isinstance(raw_item, Mapping):
            continue
        item = dict(raw_item)
        family = family_by_intent.get(name)
        if family:
            item.setdefault("intent_family", family)
        elif "intent_family" not in item:
            item["intent_family"] = "fact"
        seed = skeleton_by_intent.get(name)
        if seed:
            item["source_refs"] = list(
                dict.fromkeys(
                    str(fact.get("source_ref") or "")
                    for fact in seed.get("facts") or []
                    if isinstance(fact, Mapping)
                    and str(fact.get("source_ref") or "")
                )
            )
        # Cross-contamination: an intent belonging to some OTHER campaign
        # type's bank, carrying no source reference. That is how a farmer
        # feedback survey ended up with service_bad_experience,
        # service_complaint, service_already_done and service_too_many_calls
        # -- retail service-desk intents authored because the compile prompt
        # offered the persuasion bank to every campaign.
        #
        # Deliberately narrow. The first cut dropped anything without
        # source_refs, which broke a genuine case: refs are only attached
        # when an intent's NAME matches a fact-skeleton category, so a
        # legitimately document-grounded intent under its own name (e.g.
        # coverage_details) has none and would have been discarded. Only
        # names owned by a bank this campaign does not use are removed;
        # campaign-specific intents are always kept.
        #
        # Dropped rather than blocked because the model has produced these on
        # essentially every campaign, so refusing the compile would fail
        # ordinary campaigns over content that is worthless anyway. The
        # reviewer still sees it, and the advisory repair pass gets a chance
        # to author a grounded replacement.
        if (
            name in _ALL_BANK_INTENTS
            and name not in family_by_intent
            and not item.get("source_refs")
        ):
            dropped_ungrounded.append(name)
            continue
        local_intents[name] = item
    config["local_intents"] = local_intents
    config["dropped_ungrounded_intents"] = dropped_ungrounded

    faq: Dict[str, Dict[str, Any]] = {}
    raw_faq = config.get("faq")
    if isinstance(raw_faq, Mapping):
        # The FAQ is matched at runtime in its own right, so a dropped intent
        # that kept its FAQ twin would still serve the ungrounded answer. All
        # five PM-KISAN intents survived in the FAQ on the first cut of this
        # change; dropping the intent has to drop the twin with it.
        faq.update(
            {
                str(name): dict(item)
                for name, item in raw_faq.items()
                if isinstance(item, Mapping)
                and canonical_intent_name(name) not in set(dropped_ungrounded)
            }
        )
    for name, item in local_intents.items():
        answers = _answer_map(item)
        if not answers:
            continue
        faq[name] = {
            "keywords": list(
                dict.fromkeys(
                    str(phrase).strip()
                    for phrase in item.get("phrases") or []
                    if str(phrase).strip()
                )
            ),
            "answer": answers.get("en-IN", ""),
            "answer_by_language": answers,
            "source_refs": list(item.get("source_refs") or []),
            "local_intent": name,
        }
    config["faq"] = faq


def analyze_local_intent_grounding(
    config: Mapping[str, Any],
) -> List[Dict[str, str]]:
    """Local intents that are neither document-grounded nor bank-sanctioned.

    analyze_fact_coverage only iterates fact_skeleton, so an intent the model
    invented outside the skeleton was never inspected at all. PM-KISAN shipped
    with four retail service-desk intents carrying source_refs=[] -- nothing
    tied them to the client's document and nothing objected
    (audit 2026-09-07).

    A local intent is legitimate on exactly two grounds:

    * it cites the document (non-empty source_refs), or
    * it belongs to the sanctioned conversational bank for this campaign
      type, whose answers come from the campaign's own approved fields
      rather than from a source snippet.

    Anything else is an intent the bot will answer from, with no traceable
    basis. Returns one finding per offender.
    """

    local_intents = config.get("local_intents")
    if not isinstance(local_intents, Mapping):
        return []

    campaign_type = str(config.get("campaign_type") or "generic")
    sanctioned = {
        canonical_intent_name(seed["intent"])
        for seed in standard_conversational_intents(campaign_type)
    }

    findings: List[Dict[str, str]] = []
    for raw_name, item in local_intents.items():
        name = canonical_intent_name(raw_name)
        if name in sanctioned or is_universal_intent(name):
            continue
        if not isinstance(item, Mapping):
            continue
        if item.get("source_refs"):
            continue
        # Only bank-owned names. A campaign-specific intent may carry any
        # name, and source_refs are attached only when the name matches a
        # fact-skeleton category, so demanding refs from every intent would
        # flag legitimate content (see normalize_depth_content).
        if name not in _ALL_BANK_INTENTS:
            continue
        findings.append(
            {
                "intent": name,
                "reason": (
                    "cites no source_refs and is not part of the "
                    f"sanctioned intent bank for a '{campaign_type}' "
                    "campaign, so it leaked in from another campaign "
                    "type's bank with nothing tying its answer to the "
                    "client document"
                ),
            }
        )
    return findings


def analyze_fact_coverage(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Verify every extracted fact category has a rich bilingual local intent."""

    skeleton = config.get("fact_skeleton")
    if not isinstance(skeleton, Sequence) or isinstance(skeleton, (str, bytes)):
        skeleton = []
    local_intents = config.get("local_intents")
    if not isinstance(local_intents, Mapping):
        local_intents = {}

    gaps: List[Dict[str, str]] = []
    covered: List[str] = []
    for seed in skeleton:
        if not isinstance(seed, Mapping):
            continue
        name = canonical_intent_name(seed.get("intent"))
        item = local_intents.get(name)
        if not isinstance(item, Mapping):
            gaps.append(
                {
                    "intent": name,
                    "reason": "Missing local intent for extracted source facts.",
                }
            )
            continue
        phrases = {
            str(phrase).strip().lower()
            for phrase in item.get("phrases") or []
            if str(phrase).strip()
        }
        answers = _answer_map(item)
        missing_languages = [
            language
            for language in REQUIRED_DIALOGUE_LANGUAGES
            if not answers.get(language)
        ]
        source_refs = [
            str(value).strip()
            for value in item.get("source_refs") or []
            if str(value).strip()
        ]
        reasons = []
        if len(phrases) < MIN_INTENT_PHRASES:
            reasons.append(
                f"needs at least {MIN_INTENT_PHRASES} distinct phrases"
            )
        if missing_languages:
            reasons.append(
                "missing answers for " + ", ".join(missing_languages)
            )
        if not source_refs:
            reasons.append("missing source_refs")
        if reasons:
            gaps.append({"intent": name, "reason": "; ".join(reasons)})
        else:
            covered.append(name)

    required = len(
        [
            seed
            for seed in skeleton
            if isinstance(seed, Mapping)
            and canonical_intent_name(seed.get("intent"))
        ]
    )
    return {
        "required": required,
        "covered": len(covered),
        "coverage": 1.0 if required == 0 else len(covered) / required,
        "covered_intents": covered,
        "fact_gaps": gaps,
        "questionnaire": list(config.get("fact_questionnaire") or []),
    }
