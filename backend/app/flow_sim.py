"""Play whole conversations against a compiled campaign, offline.

Every other check in this codebase inspects a campaign's YAML or one helper
function in isolation. Neither can see a defect that only appears across a
sequence of turns, and those are the ones callers actually hit: on 2026-09-04
a client call produced a bare "हाँ या नहीं?" re-ask, ignored two requests to
hang up, and recorded "अंडे" ("eggs") as whether an SMS had arrived. All four
needed several turns to appear, so 40,000 prior calls never surfaced them.

This module drives CampaignStore + DynamicCampaignEngine directly. It needs
no phone, no dialer and no model call, so it runs on every compile as a gate
rather than being discovered by a customer.

Personas are derived from the campaign under test -- a menu stage is probed
with a phrase from its own choice bucket, a binary stage with a yes -- so the
same suite works for any campaign in any supported language.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import campaign_engine as ce

# How many turns a persona may take before we stop. Well above any real
# flow, so hitting it is itself the finding.
MAX_TURNS = 40

DEVANAGARI = re.compile(r"[\u0900-\u097f]")

# Utterances by language. Each is what a real caller says, not a keyword.
_BANK: Dict[str, Dict[str, str]] = {
    "hi-IN": {
        "affirm": "हां जी",
        "affirm_filler": "हां जी बिल्कुल",
        "negate": "नहीं",
        "ack": "ठीक है।",
        "hello": "हैलो?",
        "end_call": "इस कॉल समाप्त करें।",
        "decline": "मुझे कोई इंटरेस्ट नहीं है",
        "dnc": "मुझे कॉल मत करना, नंबर हटा दें",
        "garbage": "अंडे",
        "open": "थोड़ा सुधार होना चाहिए",
        "question": "यह कॉल किस बारे में है?",
        "grounded": "यह सर्वेक्षण आपकी प्रतिक्रिया दर्ज करने के लिए है।",
        "busy": "अभी व्यस्त हूं, बाद में कॉल कीजिए",
        "callback_time": "कल शाम पांच बजे",
    },
    "te-IN": {
        "affirm": "అవును",
        "affirm_filler": "అవును ఖచ్చితంగా",
        "negate": "కాదు",
        "ack": "సరే అండి",
        "hello": "హలో?",
        "end_call": "కాల్ ముగించండి",
        "decline": "నాకు ఆసక్తి లేదు",
        "dnc": "నాకు కాల్ చేయవద్దు",
        "garbage": "గుడ్లు",
        "open": "కొంచెం మెరుగుపడాలి",
        "question": "ఈ కాల్ ఎందుకు చేస్తున్నారు?",
        "grounded": "ఈ సర్వే మీ అభిప్రాయాన్ని నమోదు చేస్తుంది.",
        "busy": "ఇప్పుడు బిజీగా ఉన్నాను, తరువాత కాల్ చేయండి",
        "callback_time": "రేపు సాయంత్రం ఐదు గంటలకు",
    },
    "en-IN": {
        "affirm": "yes speaking",
        "affirm_filler": "yeah sure absolutely",
        "negate": "no",
        "ack": "okay",
        "hello": "hello?",
        "end_call": "can you end this call please",
        "decline": "i am not interested",
        "dnc": "do not call me again, remove my number",
        "garbage": "eggs",
        "open": "it could be a little better",
        "question": "what is this call about?",
        "grounded": "This survey records your feedback on the resolution.",
        "busy": "i am busy right now, please call me later",
        "callback_time": "tomorrow evening at five",
    },
}

# Words that carry no question. A prompt built only from these asks nothing.
_CONTENTLESS_TOKENS = {
    "हाँ", "हां", "या", "नहीं", "ना", "जी",
    "yes", "or", "no", "and",
    "అవును", "లేదా", "కాదు",
}


def _bank(language: str) -> Dict[str, str]:
    return _BANK.get(
        ce.normalize_dialogue_language(language), _BANK["en-IN"]
    )


@dataclass
class Turn:
    said: str
    bot: str
    stage_before: str
    stage_after: str
    intent: str
    ended: bool


@dataclass
class Conversation:
    persona: str
    language: str
    greeting: str = ""
    turns: List[Turn] = field(default_factory=list)
    answers: Dict[str, Any] = field(default_factory=dict)
    ended: bool = False
    end_stage: str = ""

    @property
    def bot_lines(self) -> List[str]:
        return [self.greeting] + [turn.bot for turn in self.turns]

    def stage_turn_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for turn in self.turns:
            counts[turn.stage_before] = counts.get(turn.stage_before, 0) + 1
        return counts

    def visited_stages(self) -> List[str]:
        seen = [turn.stage_before for turn in self.turns]
        return list(dict.fromkeys(seen))


# reply(stage_name, stage_def, language, turn_index) -> utterance or None
Reply = Callable[[str, Dict[str, Any], str, int], Optional[str]]


@dataclass
class Persona:
    name: str
    reply: Reply
    max_turns: int = MAX_TURNS
    # Turn index (0-based) by which the call must have ended, if any.
    must_end_by: Optional[int] = None
    why: str = ""


def _named_choices(stage_def: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(bucket, phrase) for each real answer bucket of a menu stage.

    Prefers the bucket's first multi-word phrase: that is what a caller
    actually says, and single words wrapped in filler are (correctly)
    refused by the engine's relaxed matcher, so probing with them would
    flag campaigns that behave fine.
    """

    result: List[Tuple[str, str]] = []
    for bucket, raw in (stage_def.get("choices") or {}).items():
        if str(bucket) in {"callback", "transfer_request", "affirm", "negate"}:
            continue
        phrases = (
            raw.get("phrases") or raw.get("keywords") or raw.get("examples")
            if isinstance(raw, dict)
            else raw
        )
        if isinstance(phrases, str):
            phrases = [phrases]
        phrases = [str(p).strip() for p in (phrases or []) if str(p).strip()]
        if phrases:
            spoken = next(
                (p for p in phrases if len(p.split()) >= 2), phrases[0]
            )
            result.append((str(bucket), spoken))
    return result


def _fold_nukta(text: str) -> str:
    """What STT delivers: "जिला" where the campaign wrote "ज़िला"."""

    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", decomposed.replace("\u093c", ""))


# How a real caller wraps a menu answer in conversation. Lavanya's call
# (2026-09-04): "Yeah, I have done with the district officer" -- the exact
# bucket phrase, buried in filler -- looped the question until she hung up.
_FILLER_WRAP = {
    "hi-IN": "हां जी, {answer} किया था",
    "te-IN": "అవును, {answer} చేశాను",
    "en-IN": "yeah, i have done with the {answer}",
}

_NEGATIONS = {"no", "not", "nahi", "नहीं", "ना", "కాదు", "వద్దు"}


def _wrappable(phrase: str) -> bool:
    """Only noun-ish phrases get filler; sentences and numerals are said as-is.

    "Yeah, I have done with the no i did not share" is not speech, and a
    probe built from it flags the campaign for a caller that cannot exist.
    """

    tokens = phrase.split()
    if not 2 <= len(tokens) <= 5:
        return False
    if any(t.lower() in _NEGATIONS for t in tokens):
        return False
    if any(any(ch.isdigit() for ch in t) for t in tokens):
        return False
    return True


def answer_in_kind(
    stage_def: Dict[str, Any], language: str
) -> Tuple[str, str]:
    """What a cooperative caller says here, and the value it should store.

    Menu stages are probed with a phrase the campaign itself lists for one of
    its buckets: if the engine cannot match that back to the bucket, the
    campaign is offering an option its own matcher does not recognise.
    """

    bank = _bank(language)
    answer_type = ce.infer_answer_type(stage_def)
    if answer_type == "menu":
        choices = _named_choices(stage_def)
        if choices:
            bucket, phrase = choices[0]
            return phrase, bucket
        return bank["affirm"], "affirm"
    if answer_type == "binary":
        return bank["affirm"], "affirm"
    return bank["open"], ""


def build_personas(config: Dict[str, Any], language: str) -> List[Persona]:
    bank = _bank(language)

    def cooperative(stage_name, stage_def, lang, index):
        if not stage_def:
            return None
        if index == 0:
            return bank["affirm"]
        said, _ = answer_in_kind(stage_def, lang)
        return said

    def cooperative_stt(stage_name, stage_def, lang, index):
        if not stage_def:
            return None
        if index == 0:
            return bank["affirm_filler"]
        answer_type = ce.infer_answer_type(stage_def)
        said, _ = answer_in_kind(stage_def, lang)
        if answer_type == "menu":
            said = _fold_nukta(said)
            if not _wrappable(said):
                return said
            wrap = _FILLER_WRAP.get(
                ce.normalize_dialogue_language(lang), _FILLER_WRAP["en-IN"]
            )
            return wrap.format(answer=said)
        if answer_type == "binary":
            return bank["affirm_filler"]
        return said

    def ack_only(stage_name, stage_def, lang, index):
        return bank["affirm"] if index == 0 else bank["ack"]

    def hello_loop(stage_name, stage_def, lang, index):
        return bank["hello"]

    def hangs_up(stage_name, stage_def, lang, index):
        return bank["affirm"] if index == 0 else bank["end_call"]

    def declines(stage_name, stage_def, lang, index):
        return bank["affirm"] if index == 0 else bank["decline"]

    def dnc(stage_name, stage_def, lang, index):
        return bank["affirm"] if index == 0 else bank["dnc"]

    def garbage(stage_name, stage_def, lang, index):
        return bank["affirm"] if index == 0 else bank["garbage"]

    def callback_requester(stage_name, stage_def, lang, index):
        if index == 0:
            return bank["affirm"]
        if index == 1:
            return bank["busy"]
        return bank["callback_time"]

    def question_asker(stage_name, stage_def, lang, index):
        if index == 0:
            return bank["affirm"]
        if index % 2:
            return bank["question"]
        said, _ = answer_in_kind(stage_def, lang)
        return said

    return [
        Persona(
            "cooperative", cooperative, max_turns=MAX_TURNS,
            why="answers every question in kind; must complete the flow",
        ),
        Persona(
            "cooperative_stt", cooperative_stt, max_turns=MAX_TURNS,
            why=(
                "answers correctly but the way STT hears it: filler around "
                "the phrase, nukta dropped; must still complete the flow"
            ),
        ),
        Persona(
            "asks_questions", question_asker, max_turns=20,
            why="asks side questions between answers",
        ),
        Persona(
            "asks_to_hang_up", hangs_up, max_turns=8, must_end_by=4,
            why="explicitly asks to end the call",
        ),
        Persona(
            "declines_survey", declines, max_turns=8, must_end_by=4,
            why="says they are not interested",
        ),
        Persona(
            "do_not_call", dnc, max_turns=8, must_end_by=4,
            why="asks never to be called again",
        ),
        Persona(
            "asks_for_callback", callback_requester, max_turns=6,
            must_end_by=3,
            why="asked to be called back at a stated time",
        ),
        Persona(
            "acknowledges_only", ack_only, max_turns=12,
            why="says only okay; nothing may be stored as an answer",
        ),
        Persona(
            "silent_line", hello_loop, max_turns=12,
            why="one-way audio; must close politely rather than loop",
        ),
        Persona(
            "garbled_stt", garbage, max_turns=12,
            why="recogniser junk; must not be stored or looped",
        ),
    ]


def run_conversation(
    config: Dict[str, Any],
    persona: Persona,
    language: str,
    campaign_id: str = "SIM",
) -> Conversation:
    store = ce.CampaignStore()
    store.campaigns[campaign_id] = ce.Campaign(
        campaign_id=campaign_id,
        campaign_name=str(config.get("campaign_name") or campaign_id),
        raw_script="",
        # Deep-copied: a simulated call writes into the config's session
        # state and must not mutate the campaign being compiled.
        config=json.loads(json.dumps(config, default=str)),
        status="APPROVED",
    )
    engine = ce.DynamicCampaignEngine(store)
    stages = store.campaigns[campaign_id].config.get("stages") or {}

    session = store.start_session(
        campaign_id=campaign_id,
        customer_id="SIM",
        customer_name="Lalit",
        variables={
            str(name): "Kurda"
            for name in (config.get("customer_variables") or {})
            if "district" in str(name).lower()
        },
        preferred_language=language,
    )
    opening = engine.start_call(session)
    convo = Conversation(
        persona=persona.name,
        language=language,
        greeting=str(opening.get("bot_text") or ""),
    )

    for index in range(persona.max_turns):
        if session.ended:
            break
        stage_before = session.stage
        said = persona.reply(
            stage_before, stages.get(stage_before) or {}, language, index
        )
        if not said:
            break
        result = engine.handle_turn(session.call_id, said)
        convo.turns.append(
            Turn(
                said=said,
                bot=str(result.get("bot_text") or ""),
                stage_before=stage_before,
                stage_after=session.stage,
                intent=str(
                    (result.get("debug") or {}).get("detected_intent")
                    or result.get("intent")
                    or ""
                ),
                ended=bool(session.ended),
            )
        )

    convo.answers = dict(session.answers)
    convo.ended = bool(session.ended)
    convo.end_stage = session.stage
    return convo


# --------------------------------------------------------------------------
# Invariants. Each returns human-readable violations naming the fix.
# --------------------------------------------------------------------------

def _tail_question(line: str) -> str:
    text = str(line or "").strip()
    tail = re.split(r"(?<=[।.!])\s+", text)[-1].strip()
    return tail


def check_contentless_prompt(convo: Conversation) -> List[str]:
    out = []
    for index, line in enumerate(convo.bot_lines):
        tail = _tail_question(line)
        if not tail.endswith(("?", "？")):
            continue
        tokens = [t for t in re.split(r"[\s/।?？,.!]+", tail.lower()) if t]
        if tokens and all(t in _CONTENTLESS_TOKENS for t in tokens):
            out.append(
                f"[{convo.persona}] the bot asked {tail!r}, which is a "
                "yes/no tag with no question attached. A re-ask must carry "
                "the question it belongs to."
            )
    return out


def check_verbatim_repeat(convo: Conversation) -> List[str]:
    out = []
    lines = [str(line or "").strip() for line in convo.bot_lines]
    intents = [""] + [turn.intent for turn in convo.turns]
    run = 1
    for index in range(1, len(lines)):
        if not lines[index] or lines[index] != lines[index - 1]:
            run = 1
            continue
        run += 1
        # A caller who asked for a repeat is owed the same words once.
        if intents[index] == "repeat" and run <= 2:
            continue
        out.append(
            f"[{convo.persona}] the bot said the same sentence "
            f"{run} times in a row: {lines[index][:80]!r}"
        )
    return out


def check_greeting_once(convo: Conversation) -> List[str]:
    greeting = str(convo.greeting or "").strip()
    if not greeting:
        return []
    repeats = [
        i for i, turn in enumerate(convo.turns)
        if str(turn.bot or "").strip() == greeting
    ]
    if not repeats:
        return []
    return [
        f"[{convo.persona}] the opening introduction was replayed at turn(s) "
        f"{repeats}; re-ask the question only."
    ]


def check_no_filler_answers(
    convo: Conversation, config: Dict[str, Any]
) -> List[str]:
    # A campaign may name its buckets "yes"/"no"; those stored values are
    # canonical labels chosen by the campaign, not filler the caller said.
    labels_by_slot: Dict[str, set] = {}
    for stage in (config.get("stages") or {}).values():
        slot = str((stage or {}).get("capture") or "")
        if not slot:
            continue
        labels = labels_by_slot.setdefault(slot, {"affirm", "negate"})
        labels.update(str(b) for b in (stage.get("choices") or {}))

    out = []
    for key, value in convo.answers.items():
        if key.startswith("_") or key.endswith("__raw"):
            continue
        if not isinstance(value, str):
            continue
        if value in labels_by_slot.get(key, set()):
            continue
        if ce.reply_is_ack_only(value) or not ce.free_text_is_substantive(
            value
        ):
            out.append(
                f"[{convo.persona}] answer {key!r} stored {value!r}, which "
                "is filler rather than an answer."
            )
    return out


def check_intro_said_once(
    convo: Conversation, config: Dict[str, Any]
) -> List[str]:
    """A mandatory statement belongs to its scripted stage, once.

    On a 2026-09-04 client call a grounded answer restated "This is an
    automated call from PM-KISAN..." in the middle of question one -- the
    bot re-introducing itself after an off-topic remark. One scripted
    occurrence is legitimate; hearing it again means some reply replayed
    the introduction.
    """

    out = []
    for statement in (config.get("mandatory_statements") or []):
        reference = ce.clean_text(
            re.sub(r"\{[^}]*\}", " ", str(statement))
        )
        if len(reference.split()) < 4:
            continue
        spoken_at = [
            index
            for index, line in enumerate(convo.bot_lines)
            if line and reference in ce.clean_text(str(line))
        ]
        if len(spoken_at) > 1:
            out.append(
                f"[{convo.persona}] the mandatory statement "
                f"{str(statement)[:60]!r} was spoken {len(spoken_at)} times "
                f"(bot lines {spoken_at}). It belongs to its scripted stage "
                "only; replies must not re-introduce the campaign."
            )
    return out


def check_stage_turns_bounded(convo: Conversation) -> List[str]:
    cap = ce.STAGE_TOTAL_TURN_CAP
    return [
        f"[{convo.persona}] stage {stage!r} held the call for {count} turns "
        f"(cap {cap}); it has no way out."
        for stage, count in convo.stage_turn_counts().items()
        if count > cap
    ]


def check_ends_when_asked(convo: Conversation, persona: Persona) -> List[str]:
    if persona.must_end_by is None:
        return []
    for index, turn in enumerate(convo.turns):
        if turn.ended and index <= persona.must_end_by:
            return []
    return [
        f"[{convo.persona}] the caller {persona.why}, and the call "
        f"{'ended late' if convo.ended else 'never ended'} "
        f"({len(convo.turns)} turns). Honour it within "
        f"{persona.must_end_by + 1} turns."
    ]


def check_language_stays_supported(
    convo: Conversation, config: Dict[str, Any]
) -> List[str]:
    spoke_hindi = any(
        DEVANAGARI.search(str(line)) for line in convo.bot_lines if line
    )
    if not spoke_hindi:
        return []
    if ce.campaign_allows_language(config, "hi-IN"):
        return []
    return [
        f"[{convo.persona}] the bot spoke Hindi, which this campaign does "
        "not declare in supported_languages."
    ]


def check_cooperative_completes(
    convo: Conversation, config: Dict[str, Any]
) -> List[str]:
    """The happy path must finish, and must record what it asked."""

    out = []
    stages = config.get("stages") or {}
    if not convo.ended:
        out.append(
            f"[{convo.persona}] a caller who answered every question never "
            f"reached an end stage (stopped at {convo.end_stage!r} after "
            f"{len(convo.turns)} turns). The flow does not terminate."
        )

    # The audit below only examines slots the campaign declared, so a campaign
    # that declares none was audited for nothing. A cooperative caller walked
    # the whole INDO_GYSER_INSTALLATION flow, gave a name, address, pincode,
    # model and quantity, finished at 'closing' with answers={}, and this
    # returned clean (2026-09-08). Ask first whether each question the caller
    # answered had anywhere to store the answer.
    for stage_name in convo.visited_stages():
        stage_def = stages.get(stage_name) or {}
        if not ce.collects_without_storing(stage_def):
            continue
        said, _ = answer_in_kind(stage_def, convo.language)
        out.append(
            f"[{convo.persona}] stage {stage_name!r} asked its question and "
            f"the caller replied {said!r}, but the stage declares no capture "
            "slot, so the answer is discarded and the question comes round "
            "again. Give it action=capture_answer with a capture slot and an "
            "answer_type."
        )

    for stage_name in convo.visited_stages():
        stage_def = stages.get(stage_name) or {}
        slot = str(stage_def.get("capture") or "")
        if not slot or not ce.is_capture_stage(stage_def):
            continue
        if slot not in convo.answers:
            said, expected = answer_in_kind(stage_def, convo.language)
            out.append(
                f"[{convo.persona}] stage {stage_name!r} asked its question, "
                f"the caller replied {said!r}, and nothing was recorded in "
                f"{slot!r}. The answer the campaign itself offers must be "
                "recognised."
            )
            continue
        _, expected = answer_in_kind(stage_def, convo.language)
        got = convo.answers.get(slot)
        if expected and got != expected:
            out.append(
                f"[{convo.persona}] stage {stage_name!r} stored {got!r} for "
                f"{slot!r}, but the caller used this campaign's own wording "
                f"for the {expected!r} option. Give that option phrasing the "
                "caller's words can match."
            )
    return out


def check_callback_time_recorded(
    convo: Conversation, config: Dict[str, Any]
) -> List[str]:
    """Agreeing to call back without noting when is a promise we cannot keep."""

    stages = config.get("stages") or {}
    slot = ""
    for stage in stages.values():
        if str((stage or {}).get("action") or "") == "capture_callback":
            slot = str(stage.get("capture") or "")
            break
    if not slot:
        return []
    if not any(
        turn.stage_before == "callback_request"
        or "callback" in turn.stage_after
        for turn in convo.turns
    ):
        return []
    if convo.answers.get(slot):
        return []
    return [
        f"[{convo.persona}] the caller named a time and the call ended "
        f"without recording it in {slot!r}. A callback stage must accept a "
        "spoken time, so it cannot be a yes/no question."
    ]


def evaluate(
    convo: Conversation, persona: Persona, config: Dict[str, Any]
) -> List[str]:
    out: List[str] = []
    out += check_contentless_prompt(convo)
    out += check_verbatim_repeat(convo)
    out += check_greeting_once(convo)
    out += check_intro_said_once(convo, config)
    out += check_no_filler_answers(convo, config)
    out += check_stage_turns_bounded(convo)
    out += check_ends_when_asked(convo, persona)
    out += check_language_stays_supported(convo, config)
    if persona.name.startswith("cooperative"):
        out += check_cooperative_completes(convo, config)
    if persona.name == "asks_for_callback":
        out += check_callback_time_recorded(convo, config)
    return out


def simulate_campaign(
    config: Dict[str, Any],
    campaign_id: str = "SIM",
) -> Tuple[List[str], List[Conversation]]:
    """Run every persona against a compiled campaign.

    Returns (violations, conversations). Never raises: a simulator crash must
    not block a compile, so the failure is reported as a violation instead.
    """

    language = ce.normalize_dialogue_language(
        str(config.get("default_language") or "en-IN")
    )
    token = ce.SIMULATION_ANSWER.set(_bank(language)["grounded"])
    violations: List[str] = []
    conversations: List[Conversation] = []
    try:
        for persona in build_personas(config, language):
            try:
                convo = run_conversation(
                    config, persona, language, campaign_id
                )
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                violations.append(
                    f"[{persona.name}] the call could not be simulated: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue
            conversations.append(convo)
            violations += evaluate(convo, persona, config)
    finally:
        ce.SIMULATION_ANSWER.reset(token)
    return violations, conversations
