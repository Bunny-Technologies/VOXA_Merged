from __future__ import annotations

import asyncio
import audioop
import base64
import concurrent.futures
import contextvars
import copy
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import queue
import random
import re
import secrets
import sys
import threading
import time
import wave
import weakref
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field, fields as dataclass_fields
from functools import lru_cache
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import yaml
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from starlette.websockets import (
    WebSocketState,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    PlainTextResponse,
    Response,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    import webrtcvad
except Exception:
    webrtcvad = None

try:
    from google.cloud import speech
except Exception:
    speech = None

try:
    from google.api_core.client_options import ClientOptions
    from google.cloud import speech_v2
    from google.cloud.speech_v2.types import cloud_speech
except Exception as exc:
    logging.getLogger(__name__).warning(
        "Speech V2 client unavailable; using V1 fallback: %s",
        exc,
    )
    ClientOptions = None
    speech_v2 = None
    cloud_speech = None

try:
    from google.cloud import texttospeech
except Exception:
    texttospeech = None

try:
    from google.cloud import tasks_v2
except Exception:
    tasks_v2 = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

try:
    from docx import Document as DocxDocument
except Exception:
    DocxDocument = None

try:
    from openpyxl import load_workbook
except Exception:
    load_workbook = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

from .genai_client import (
    gemini_backend_ready,
    live_generate_content,
    live_generate_content_hedged,
    make_gemini_client,
)
from .stt_consensus import needs_crosscheck, reconcile_rescue
from . import answer_verify
from .campaign_engine import (
    CallSession,
    Campaign,
    CampaignStore,
    DynamicCampaignEngine,
    VOXA_SENSE_LIVE,
    VOXA_SENSE_SHADOW,
    PITCH_SEGMENT_PREFIX,
    PITCH_STAGE_MAX_WORDS,
    VALID_ANSWER_TYPES,
    VALID_STAGE_ACTIONS,
    _BINARY_TAGS,
    _FUNCTION_WORD_TOKENS,
    canonical_intent,
    option_read_back,
    _answer_type_signal as engine_answer_type_signal,
    add_pitch_interactions,
    annotate_transcript_turn,
    campaign_allows_language,
    campaign_voice_gender,
    clean_text as engine_clean_text,
    collects_without_storing,
    dead_route_keys,
    dead_stage_action,
    distinct_question_count,
    has_dispatchable_answer_route,
    detect_common_intent,
    detect_stage_choice,
    stage_says_something,
    advance_on_no_answer,
    NO_ANSWER_MAX_ADVANCES,
    infer_answer_type,
    is_capture_stage,
    looks_like_customer_question,
    opens_with_negation,
    options_reask,
    record_system_turn,
    repair_compiled_campaign,
    reply_is_ack_only,
    stage_question_reask,
    sync_last_bot_turn,
)
from . import flow_sim
from .stt_policy import (
    base_language,
    is_trusted_language,
    language_codes_for,
    language_stt_preferences,
    punctuation_supported,
    stt_candidates,
    transcript_is_clear,
)
from .bilingual_dialogue import (
    validate_bilingual_config,
)
from .compile_depth import (
    compute_compile_depth,
)
from .campaign_depth import (
    analyze_fact_coverage,
    analyze_local_intent_grounding,
    describes_bot_behaviour,
    ungrounded_conversational_numbers,
)
from .compile_depth import spoken_number_words, word_stem as _word_stem
from .call_mining import mine_call_transcripts
from .campaign_storage import (
    CampaignStorage,
    CampaignStorageError,
)
from .prerecorded_audio import (
    audio_text_hash,
    campaign_audio_object,
    iter_static_campaign_audio,
    system_line,
    wav_to_pcm,
)
from .thinking_filler import (
    STILL_HOLDING,
    build_filler_pcm,
    filler_line,
    filler_situation,
)
from . import intent_memory
from . import cost_meter
from . import state_store

from .language_manager import (
    apply_language_hysteresis,
    decide_language_mirror,
    detect_language_from_text,
    normalize_language,
    translate_text,
)

from .models import (
    CampaignCreateRequest,
    ChatTurnRequest,
    LiveCallEndRequest,
    LiveCallEventRequest,
    LiveCallStartRequest,
    StartCallRequest,
)


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_root_logger = logging.getLogger()
_root_logger.setLevel(logging.INFO)
# Under uvicorn the root logger has no handler, so INFO records fall through to
# logging.lastResort (fixed at WARNING) and the TURN_LATENCY / LANG_MIRROR
# telemetry never reaches Cloud Logging. Attach an explicit stdout handler so
# operational metrics are actually observable in production.
if not _root_logger.handlers:
    _stdout_handler = logging.StreamHandler(sys.stdout)
    _stdout_handler.setLevel(logging.INFO)
    _stdout_handler.setFormatter(
        logging.Formatter("%(levelname)s:%(name)s:%(message)s")
    )
    _root_logger.addHandler(_stdout_handler)


# -------------------------------------------------------------------------
# Project directories
# -------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

# Existing manually created/preloaded YAML campaigns.
CAMPAIGN_DIR = BASE_DIR / "campaigns"

# Dynamically created campaigns are persisted here.
DATA_DIR = BASE_DIR / "data"
COMPILED_CAMPAIGN_DIR = DATA_DIR / "compiled_campaigns"
UPLOADED_SCRIPT_DIR = DATA_DIR / "uploaded_campaign_scripts"

for directory in (
    STATIC_DIR,
    CAMPAIGN_DIR,
    COMPILED_CAMPAIGN_DIR,
    UPLOADED_SCRIPT_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


MAX_UPLOAD_SIZE = int(
    os.getenv(
        "MAX_CAMPAIGN_UPLOAD_BYTES",
        str(15 * 1024 * 1024),
    )
)

MAX_EXTRACTED_TEXT = int(
    os.getenv(
        "MAX_CAMPAIGN_TEXT_LENGTH",
        "120000",
    )
)


# During local testing, draft campaigns can be called immediately.
# Set this to false when approval must be mandatory.
ALLOW_DRAFT_LOCAL_CALLS = (
    os.getenv(
        "ALLOW_DRAFT_LOCAL_CALLS",
        "true",
    )
    .strip()
    .lower()
    in {
        "1",
        "true",
        "yes",
        "on",
    }
)


CLIENT_API_KEY = os.getenv(
    "VOXA_CLIENT_API_KEY",
    "",
).strip()

REQUIRE_CLIENT_API_KEY = (
    os.getenv(
        "REQUIRE_CLIENT_API_KEY",
        "false",
    )
    .strip()
    .lower()
    in {
        "1",
        "true",
        "yes",
        "on",
    }
)

CAMPAIGN_STORAGE_BUCKET = os.getenv(
    "CAMPAIGN_STORAGE_BUCKET",
    "",
).strip()

CAMPAIGN_STORAGE_PREFIX = os.getenv(
    "CAMPAIGN_STORAGE_PREFIX",
    "campaigns",
).strip()

REQUIRE_CLOUD_STORAGE = (
    os.getenv(
        "REQUIRE_CLOUD_STORAGE",
        "false",
    )
    .strip()
    .lower()
    in {
        "1",
        "true",
        "yes",
        "on",
    }
)

# A campaign becomes callable immediately only after the generated YAML
# passes the complete structural and customer-dialogue validation gate.
AUTO_APPROVE_VALID_CAMPAIGNS = (
    os.getenv(
        "AUTO_APPROVE_VALID_CAMPAIGNS",
        "true",
    )
    .strip()
    .lower()
    in {
        "1",
        "true",
        "yes",
        "on",
    }
)

MAX_GEMINI_COMPILE_REPAIR_ATTEMPTS = max(
    0,
    min(
        int(
            os.getenv(
                "MAX_GEMINI_COMPILE_REPAIR_ATTEMPTS",
                "2",
            )
        ),
        3,
    ),
)


campaign_storage = CampaignStorage(
    bucket_name=CAMPAIGN_STORAGE_BUCKET,
    prefix=CAMPAIGN_STORAGE_PREFIX,
    local_compiled_dir=COMPILED_CAMPAIGN_DIR,
    local_source_dir=UPLOADED_SCRIPT_DIR,
    require_cloud=REQUIRE_CLOUD_STORAGE,
)

# Default ON: every approved campaign gets its static audio pre-built, so
# live calls play stage lines from GCS instead of paying TTS per call.
# Rollback: VOXA_TTS_PREWARM=false.
VOXA_TTS_PREWARM = (
    os.getenv("VOXA_TTS_PREWARM", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
VOXA_AUDIO_CACHE_GCS = (
    os.getenv("VOXA_AUDIO_CACHE_GCS", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
VOXA_AUDIO_BUILD_PROJECT = os.getenv(
    "VOXA_AUDIO_BUILD_PROJECT",
    os.getenv("GOOGLE_CLOUD_PROJECT", "proj-go2market-dev"),
).strip()
GCP_PROJECT_ID = (
    os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    or VOXA_AUDIO_BUILD_PROJECT
    or "proj-go2market-dev"
)
VOXA_AUDIO_BUILD_LOCATION = os.getenv(
    "VOXA_AUDIO_BUILD_LOCATION",
    "asia-south1",
).strip()
VOXA_AUDIO_BUILD_QUEUE = os.getenv(
    "VOXA_AUDIO_BUILD_QUEUE",
    "",
).strip()
VOXA_AUDIO_BUILD_URL = os.getenv(
    "VOXA_AUDIO_BUILD_URL",
    "",
).strip().rstrip("/")
VOXA_AUDIO_BUILD_TOKEN = os.getenv(
    "VOXA_AUDIO_BUILD_TOKEN",
    "",
).strip()


# -------------------------------------------------------------------------
# FreeSWITCH real-time call configuration
# -------------------------------------------------------------------------

VOXA_PUBLIC_BASE_URL = os.getenv(
    "VOXA_PUBLIC_BASE_URL",
    "",
).strip().rstrip("/")

LIVE_AUDIO_DIR = Path(
    os.getenv(
        "VOXA_LIVE_AUDIO_DIR",
        "/tmp/voxa-live-audio",
    )
)
LIVE_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

LIVE_AGENT_QUEUE = (
    os.getenv("LIVE_AGENT_QUEUE", "").strip()
    or os.getenv("TRANSFER_DESTINATION", "").strip()
)

LIVE_STREAM_TOKEN_TTL_SECONDS = int(
    os.getenv("LIVE_STREAM_TOKEN_TTL_SECONDS", "7200")
)

# The gate no longer has to reject noise on its own now that frames are
# classified, so it can come down and stop clipping the quiet tail of words.
# Measured on the client's recordings: a quiet caller goes from 0.59 to 0.66
# voiced while line silence stays at 0.05 and horns/rumble are unaffected.
# Rollback: LIVE_VAD_RMS_THRESHOLD=550.
LIVE_VAD_RMS_THRESHOLD = int(
    os.getenv("LIVE_VAD_RMS_THRESHOLD", "300")
)

# Callers pause mid-sentence, and cutting the turn at the first dip sent a
# fragment to intent matching, which then could not route it. Rollback to the
# previous behaviour with LIVE_VAD_SILENCE_MS=800 / LIVE_VAD_EARLY_SILENCE_MS=350.
LIVE_VAD_SILENCE_MS = int(
    os.getenv("LIVE_VAD_SILENCE_MS", "1100")
)

LIVE_VAD_EARLY_SILENCE_MS = int(
    os.getenv("LIVE_VAD_EARLY_SILENCE_MS", "600")
)

LIVE_VAD_MIN_SPEECH_MS = int(
    os.getenv("LIVE_VAD_MIN_SPEECH_MS", "80")
)

# A caller who has said something that already answers the question ("हाँ",
# "बिजली", "दोबारा बोलिए") is done, and the short pause closes the turn. A
# caller whose words so far answer nothing yet is describing ("यहां पर
# सड़क..." before "...और बिजली भी") and gets the longer pause, so the
# description arrives as one turn instead of pieces that each earn a
# "please repeat" (half of all unspoken replies on 2026-10-15). Open
# questions always get the longer pause. 0 = same as the base budget.
LIVE_VAD_OPEN_SILENCE_MS = int(
    os.getenv("LIVE_VAD_OPEN_SILENCE_MS", "1600")
)
LIVE_VAD_OPEN_EARLY_SILENCE_MS = int(
    os.getenv("LIVE_VAD_OPEN_EARLY_SILENCE_MS", "1000")
)


def streaming_text_resolves(
    stage_def: Optional[Dict[str, Any]],
    text: str,
) -> bool:
    """Whether the words heard so far already answer the stage question."""

    text = (text or "").strip()
    if not text:
        return False
    if reply_is_ack_only(text):
        return True
    if detect_common_intent(text).get("intent") != "unknown":
        return True
    if detect_stage_choice(stage_def or {}, text):
        return True
    return False


def turn_silence_budget_ms(
    stage_def: Optional[Dict[str, Any]],
    early_silence_ms: float,
    streaming_text: str = "",
) -> Tuple[float, float]:
    """(early, hard) end-of-speech silence for the turn in progress."""

    base = float(early_silence_ms), float(LIVE_VAD_SILENCE_MS)
    if LIVE_VAD_OPEN_SILENCE_MS <= 0:
        return base
    if infer_answer_type(stage_def or {}) != "open":
        if not streaming_text or streaming_text_resolves(stage_def, streaming_text):
            return base
    hard = float(max(LIVE_VAD_SILENCE_MS, LIVE_VAD_OPEN_SILENCE_MS))
    early = float(max(early_silence_ms, LIVE_VAD_OPEN_EARLY_SILENCE_MS))
    return min(early, hard), hard


# A car horn or a door clears 120ms of energy easily, so bot playback was being
# cancelled by ambient noise. Rollback: LIVE_BARGE_IN_CONFIRM_MS=120.
LIVE_BARGE_IN_CONFIRM_MS = int(
    os.getenv("LIVE_BARGE_IN_CONFIRM_MS", "350")
)

LIVE_BARGE_IN_NOISE_RESET_MS = int(
    os.getenv("LIVE_BARGE_IN_NOISE_RESET_MS", "140")
)

# ---------------------------------------------------------------------------
# Barge-in V2 (2026-08-29). The V1 rule above fired on CUMULATIVE voiced time,
# so scattered noise across one long bot sentence added up to the threshold
# and cut the bot off: batch 517-616 logged 106 barge-ins over 29 calls.
# V1 also reused LIVE_BARGE_IN_CONFIRM_MS as an utterance-retention gate,
# which at the deployed 700ms silently discarded short real answers ("हाँ",
# ~400ms) on a 180ms pause -- no log, no STT, the caller was simply ignored.
#
# V2 ports the decision logic proven on the Silaris Asterisk bots (consecutive
# run + grace window) plus a word sensor, adapted to this WebSocket path:
#   - a barge-in needs LIVE_BARGE_CONSEC_MS of UNBROKEN voiced audio;
#   - no barge-in during LIVE_BARGE_GRACE_MS after bot audio starts, or
#     LIVE_GREETING_BARGE_GRACE_MS after connect (the greeting plays on
#     FreeSWITCH with no backend TTS task, so it is covered by wall time);
#   - while bot audio may be playing, the cut additionally waits for the
#     streaming recognizer to hear a real word (interim results are already
#     word-checked by transcript_is_clear), with a timeout so a genuine
#     speaker is never ignored;
#   - utterance retention uses LIVE_VAD_MIN_SPEECH_MS, never the barge gate.
# Rollback: LIVE_BARGE_V2=false restores the V1 block unchanged.
LIVE_BARGE_V2 = (
    os.getenv("LIVE_BARGE_V2", "true").strip().lower() != "false"
)
LIVE_BARGE_CONSEC_MS = int(os.getenv("LIVE_BARGE_CONSEC_MS", "200"))
LIVE_BARGE_GRACE_MS = int(os.getenv("LIVE_BARGE_GRACE_MS", "500"))
LIVE_GREETING_BARGE_GRACE_MS = int(
    os.getenv("LIVE_GREETING_BARGE_GRACE_MS", "2000")
)
LIVE_BARGE_REQUIRE_WORD = (
    os.getenv("LIVE_BARGE_REQUIRE_WORD", "true").strip().lower() != "false"
)
LIVE_BARGE_WORD_TIMEOUT_MS = int(
    os.getenv("LIVE_BARGE_WORD_TIMEOUT_MS", "1200")
)
# Second safety valve on the word gate, on CUMULATIVE voiced time. The
# word-timeout valve above runs on the consecutive run, which resets on
# every pause, and Chirp returns nothing for sub-second bursts -- so on
# LOCAL-2ce0a5d50661 (2026-09-19, client demo) a caller shouting over the
# bot at RMS 14340 was rejected with reason=no_word on every attempt, the
# bot talked on, and the speech spent against dead recognizer streams came
# back as unheard_ms=1500-1820 with only the tail transcribed. webrtcvad
# level 3 plus the noise-margin gate already vets these frames as voice;
# this much accumulated voice during bot playback is a caller, not a horn.
# Rollback: LIVE_BARGE_NO_WORD_VOICED_MS=0 restores the word-or-timeout
# gate exactly.
LIVE_BARGE_NO_WORD_VOICED_MS = int(
    os.getenv("LIVE_BARGE_NO_WORD_VOICED_MS", "800")
)

# A barge-in that later proves FALSE -- the utterance dissolved as a silent
# discard, no words -- used to leave the caller with half a sentence and
# silence: on the UP party menu the option list was cut at "बी-जे" and the
# caller heard "BJ" as the bot's pronunciation of BJP (client, 2026-09-09).
# Such cuts come from sustained non-speech noise that outlives the word-gate
# timeout. When the noise dissolves, re-speak the line that was cut. Capped
# per call so looping room noise cannot replay one question forever, and
# only lines cut in the last LIVE_BARGE_RESUME_FRESH_SECONDS are restored.
# Rollback: LIVE_BARGE_RESUME_MAX=0 disables.
LIVE_BARGE_RESUME_MAX = int(os.getenv("LIVE_BARGE_RESUME_MAX", "3"))

# A stage question whose playback was barged away this early was never heard
# by the caller. On LOCAL-301f00efa1a4 (2026-09-10) the caller was still
# finishing her thought about the PREVIOUS question when the age question
# started; her leftover sentence cut it ~2s in, matched dont_know, and was
# stored as her age. The dashboard showed a question asked that no one heard.
# When a barge lands inside this window, only a verbatim option echo may
# capture from that utterance (handle_turn's delivery gate); anything else
# re-asks the question. Rollback: 0 disables.
LIVE_QUESTION_DELIVERY_MIN_MS = float(
    os.getenv("LIVE_QUESTION_DELIVERY_MIN_MS", "2500")
)
LIVE_BARGE_RESUME_FRESH_SECONDS = float(
    os.getenv("LIVE_BARGE_RESUME_FRESH_SECONDS", "20")
)
# After a lagging utterance is dropped (see LAGGING_SPEECH), a caller who
# believes they answered may simply wait. Rather than the 18s idle nudge,
# re-ask the options this long after the line finishes if nothing else was
# said. 0 disables.
LIVE_LAGGING_REASK_SECONDS = float(
    os.getenv("LIVE_LAGGING_REASK_SECONDS", "5")
)

# An utterance used to open on a SINGLE voiced frame (~20-30ms), so ambient
# noise blips constantly opened utterances that died 1.1s later as empty-STT
# turns (batch 717-816: 104 empty turns, median voiced 460ms, no words).
# Require this many consecutive voiced chunks before opening; the prebuffer
# still carries the lead-in audio, so nothing is lost. 0/1 disables.
LIVE_VAD_START_FRAMES = int(os.getenv("LIVE_VAD_START_FRAMES", "3"))

# At VAD-end, an utterance with no streaming text and less voiced audio than
# this is silently discarded instead of becoming an empty-STT turn (no STT
# wait, no reprompt, keep listening). Measured on batch 717-816: a 300ms cut
# kills 34 noise empties and risks 4 of 117 good turns whose finals arrived
# late; above ~400ms the good-turn loss grows fast, so keep this LOW.
# Rollback: LIVE_WORDLESS_DISCARD_MS=0 disables.
LIVE_WORDLESS_DISCARD_MS = float(
    os.getenv("LIVE_WORDLESS_DISCARD_MS", "300")
)

# Discarding is silent by design, which is right for a stray noise blip and
# catastrophic when the inbound leg itself goes quiet: on the 2026-08-31 ECI
# call the caller's audio collapsed to rms=8 and SIX consecutive utterances
# were discarded, so the bot said nothing for 49 seconds until the caller hung
# up. After this many discards in a row the next utterance is allowed through
# to the normal empty-STT path, which re-prompts and eventually closes
# politely. A bot that mishears is recoverable; a silent bot is not.
# Faint-speech rescue: a wordless utterance whose level collapsed but whose
# energy envelope still pulses at syllable rate is a PERSON TALKING QUIETLY,
# not noise. Offline validation on lalit.wav (2026-09-10): "above 50, above
# 50" at rms 8.2 showed modulation 1.76 where silence and steady hiss sit
# near zero; live WORDLESS_DISCARDs at rms 7-16 on three separate callers
# (LOCAL-18c46ad1375d, LOCAL-e8f70580c1df, LOCAL-249ddb0c972a) match the
# same signature. "advisory" only logs FAINT_SPEECH_DETECTED; "active" also
# keeps faint speech out of the idle/noise budgets and tells the caller
# their voice is faint (once per stage) instead of asking if they are
# there. Rollback: LIVE_FAINT_SPEECH_MODE=0 disables entirely.
LIVE_FAINT_SPEECH_MODE = (
    os.getenv("LIVE_FAINT_SPEECH_MODE", "active").strip().lower()
)
LIVE_FAINT_RMS_MAX = float(os.getenv("LIVE_FAINT_RMS_MAX", "30"))
LIVE_FAINT_MOD_MIN = float(os.getenv("LIVE_FAINT_MOD_MIN", "0.8"))

# Speech-shaped rescue for the wordless gate (2026-09-11 morning calls):
# a short utterance the streaming recognizer produced no word for, but
# whose envelope is AUDIBLE (rms >= this floor) and syllable-modulated
# (CV >= mod min), is a person speaking quickly -- send it down the
# normal turn path so batch STT can transcribe it, instead of silently
# discarding. Thresholds sit above every historical noise blip (rms 7-16)
# and below every measured rescue case (faint_rms 186-1620, mod 1.78+).
# Rollback: LIVE_SPEECHLIKE_RMS_MIN=0.
LIVE_SPEECHLIKE_RMS_MIN = float(os.getenv("LIVE_SPEECHLIKE_RMS_MIN", "150"))
LIVE_SPEECHLIKE_MOD_MIN = float(os.getenv("LIVE_SPEECHLIKE_MOD_MIN", "1.2"))

# Rollback: LIVE_WORDLESS_DISCARD_MAX_STREAK=0 restores unlimited discarding.
LIVE_WORDLESS_DISCARD_MAX_STREAK = int(
    os.getenv("LIVE_WORDLESS_DISCARD_MAX_STREAK", "2")
)

# The wordless gate cannot catch audio the recognizer hallucinates a word
# into. On the 2026-09-04 client call, speakerphone echo passed VAD and came
# back as "life", "book", "It's a good time" while the caller said nothing;
# each drew a spoken clarification, so the bot "kept talking by itself" and
# never left a gap. A transcript of at most this many tokens that matches
# nothing the call can use -- no stage choice, no intent, not even an
# acknowledgement -- is discarded silently. Same anti-silence backstop as
# the wordless gate: after LIVE_NOISE_TEXT_MAX_STREAK discards in a row the
# next one goes through to the normal clarification path.
# Off by default since 2026-10-09: of 30 sampled Oct 8 discards, 28 were
# real speech the recognizer had mangled ("हाँ", "हाँ जी", "जी", "सभी"),
# none were echo, and 7 callers hung up within 8s of being ignored. Echo
# keeps its own discard (live_transcript_echoes_bot). Set to 2 to restore.
LIVE_NOISE_TEXT_MAX_TOKENS = int(
    os.getenv("LIVE_NOISE_TEXT_MAX_TOKENS", "0")
)
LIVE_NOISE_TEXT_MAX_STREAK = int(
    os.getenv("LIVE_NOISE_TEXT_MAX_STREAK", "2")
)
# The gate exists for sub-second hallucination blips. A caller who spoke for
# well over a second and came back as one junk token ("भीम!" from 1400ms on
# the 2026-09-05 call) gave a real answer the recogniser mangled; silence is
# the wrong reply to that -- he answered twice, heard nothing, and hung up.
# Long garbled utterances go through to the clarification path instead.
# Rollback: LIVE_NOISE_TEXT_MAX_VOICED_MS=0 disables the duration bound.
LIVE_NOISE_TEXT_MAX_VOICED_MS = float(
    os.getenv("LIVE_NOISE_TEXT_MAX_VOICED_MS", "900")
)


# Minimum tokens before a transcript may be judged an echo. Real answers are
# often short quotes of the question ("के पास", "पोर्टल पर"), so anything
# this short is always treated as the caller speaking.
LIVE_ECHO_MIN_TOKENS = int(os.getenv("LIVE_ECHO_MIN_TOKENS", "3"))
# How close to one of the bot's own sentences a transcript must be. Compared
# sentence by sentence and near-identical on purpose: the caller answering
# "हां मैं लाइन पर हूँ" to the prompt "क्या आप लाइन पर हैं?" overlaps only
# 0.25 and must always get through.
LIVE_ECHO_MIN_SIMILARITY = float(
    os.getenv("LIVE_ECHO_MIN_SIMILARITY", "0.8")
)
# How many recent bot turns to compare against.
LIVE_ECHO_LOOKBACK_TURNS = int(os.getenv("LIVE_ECHO_LOOKBACK_TURNS", "3"))
# Minimum tokens for the one-word-garbled fragment rule (0 disables it).
LIVE_ECHO_FUZZY_MIN_TOKENS = int(os.getenv("LIVE_ECHO_FUZZY_MIN_TOKENS", "4"))


def live_transcript_echoes_bot(
    transcript: str,
    session: Any,
    stage_def: Optional[Dict[str, Any]] = None,
) -> bool:
    """True when the recognizer transcribed the bot's own voice.

    Lavanya's call (LOCAL-f93d792db08a, 2026-09-07) logged the caller saying
    'क्या आप लाइन पर हैं?' -- verbatim the bot's idle prompt, returned on the
    inbound leg as echo. The barge-in guard only covers playback; once
    playback ends the tail of the echo opens a fresh utterance and reaches
    STT, so the bot answers itself and the turn is wasted.

    Two rules, because echo comes back in two shapes:

    * WHOLE sentences: the symmetric-similarity test below.
    * FRAGMENTS: playback cancels and VAD chopping return only a span of
      the sentence. On LOCAL-2cc8fb35080d (2026-09-19) the greeting came
      back as "क्या मेरी बात?" -- three consecutive words out of ten -- and
      scored 0.3 against the 0.8 symmetric bar, so the bot answered its own
      greeting with a Gemini clarification. A transcript whose tokens are a
      contiguous run of a recent bot sentence, in the bot's own order, is
      that sentence coming back. Real answers are protected by order and
      carve-outs: a caller reuses the question's words in his own sequence
      ("मेरी बात हो रही है" is not contiguous in the greeting), and a reply
      that names a stage choice, carries a known intent, or is a plain
      acknowledgement is never discarded however exactly it quotes the bot.
    """

    token_list = engine_clean_text(transcript).split()
    tokens = set(token_list)
    if len(tokens) < LIVE_ECHO_MIN_TOKENS:
        return False

    # The fragment rule only runs when the stage is known, because the stage
    # is what tells a quoted MENU OPTION apart from quoted echo: "पीएम-किसान
    # पोर्टल पर" is a contiguous run of the bot's own question and the right
    # answer to it. Without that knowledge the aggressive rule stays off.
    #
    # The carve-outs use detect_stage_choice -- the engine's authority on
    # "is this a real answer" -- not transcript_overlaps_stage_choice. That
    # loose one-token overlap defeats the fragment rule on real campaigns:
    # the UP survey greeting banks affirm phrases containing "बात" ("उन्हीं
    # से बात हो रही है"), so the bot's own returning question "क्या मेरी बात"
    # shared one token, scored as a possible answer, and was answered as
    # though the caller had spoken it (LOCAL-e65504a5797e / -2cc8fb35080d,
    # 2026-09-19). A contiguous in-order run of the bot's own sentence that
    # does NOT resolve to a stage choice is echo; an incidental shared word
    # is not evidence of an answer.
    fragment_rule_allowed = bool(stage_def) and not (
        reply_is_ack_only(transcript)
        or detect_common_intent(transcript).get("intent") != "unknown"
        or detect_stage_choice(stage_def, transcript)
        or option_read_back(
            stage_def, transcript, getattr(session, "last_bot_text", "") or "",
        )
    )

    turns = [
        turn
        for turn in (getattr(session, "transcript", None) or [])
        if str(turn.get("speaker") or "").upper() == "BOT"
    ][-LIVE_ECHO_LOOKBACK_TURNS:]

    width = len(token_list)
    for turn in turns:
        for sentence in re.split(
            r"(?<=[.!?।？])\s+", str(turn.get("text") or "")
        ):
            spoken_list = engine_clean_text(sentence).split()
            spoken = set(spoken_list)
            if len(spoken) < LIVE_ECHO_MIN_TOKENS:
                continue
            overlap = len(tokens & spoken)
            # Symmetric: the transcript must be most of that sentence AND
            # that sentence must be most of the transcript. A caller whose
            # answer merely reuses a few of the question's words fails the
            # second test.
            if (
                overlap / len(spoken) >= LIVE_ECHO_MIN_SIMILARITY
                and overlap / len(tokens) >= LIVE_ECHO_MIN_SIMILARITY
            ):
                return True
            if fragment_rule_allowed and any(
                spoken_list[index:index + width] == token_list
                for index in range(len(spoken_list) - width + 1)
            ):
                return True
            # Same run with one word garbled by the recogniser. Echo of
            # "सुधा देवी जी से बात हो रही है" came back as "सुधा देव जी से
            # बात" (2026-10-17) and missed the exact rule on the name. Four
            # words of a bot sentence in the bot's order with one wrong is
            # still that sentence; a real answer that quotes the bot this
            # closely is caught by the carve-outs above.
            if (
                fragment_rule_allowed
                and LIVE_ECHO_FUZZY_MIN_TOKENS > 0
                and width >= LIVE_ECHO_FUZZY_MIN_TOKENS
                and any(
                    sum(
                        a == b
                        for a, b in zip(spoken_list[index:index + width], token_list)
                    ) >= width - 1
                    for index in range(len(spoken_list) - width + 1)
                )
            ):
                return True
    return False


# Once a call's line returns the bot's own voice, that call stops letting
# wordless sound cut the bot. On LOCAL-05d09c7c51bd (2026-10-14) loud echo
# passed the 800ms no-word valve and cut every question ~1.5s in, then came
# back as "वर्तमान राज्य सरकार की". Rollback: LIVE_ECHO_LATCH=false.
LIVE_ECHO_LATCH = (
    os.getenv("LIVE_ECHO_LATCH", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
LIVE_ECHO_LATCH_RUN_TOKENS = 3


def transcript_opens_with_bot_words(
    transcript: str,
    bot_text: str,
    stage_def: Optional[Dict[str, Any]] = None,
) -> bool:
    """Whether the transcript starts the way one of the bot's sentences does.

    Echo replays a line from where it began. A caller who quotes the
    question picks up its middle ("राज्य सरकार के काम से संतुष्ट है" on
    LOCAL-6b146fd51adc, "हो रही है, बोलिए" to the greeting). Only the
    question stem counts, never the options after ":", and a reply that
    resolves to a stage choice is an answer however much it repeats.
    """

    words = engine_clean_text(transcript).split()
    stem_text, _, options_text = str(bot_text or "").rpartition(":")
    if not stem_text:
        stem_text, options_text = options_text, ""
    options = engine_clean_text(options_text).split()
    run = LIVE_ECHO_LATCH_RUN_TOKENS
    if len(words) < run:
        return False
    if stage_def and (
        detect_stage_choice(stage_def, transcript)
        or option_read_back(stage_def, transcript, bot_text)
    ):
        return False
    head = words[:run]
    openings = [
        engine_clean_text(sentence).split()[:run]
        for sentence in re.split(r"[.!?।？]", stem_text)
    ]
    # "तय कर लिया है, भाजपा में जाएगा वोट" opens with words the stem shares
    # with the option "हाँ तय कर लिया है": an answer, not echo.
    return head in openings and not any(
        options[i:i + run] == head for i in range(len(options) - run + 1)
    )


def words_all_from(text: str, bot_text: str) -> bool:
    """Every word of an interim transcript is a word the bot is saying."""

    words = engine_clean_text(text).split()
    spoken = set(engine_clean_text(bot_text).split())
    return bool(words) and all(word in spoken for word in words)


def live_transcript_is_noise(
    transcript: str, stage_def: Dict[str, Any]
) -> bool:
    """True when a short transcript answers nothing at this stage.

    Deliberately conservative: any stage-choice match ("1", "portal"), any
    common intent (yes/no/callback/hang-up), or a plain acknowledgement
    ("okay") is real speech and must reach the engine.
    """

    if LIVE_NOISE_TEXT_MAX_TOKENS <= 0:
        return False
    # An open question has no fixed answer space, so a short unmatched word
    # IS the answer: "बिजली" as the improvement suggestion, "kal shaam" as
    # the callback time. Discarding those loses real data -- the gate only
    # applies where the answer space is fixed (binary/menu) and an
    # out-of-space word is provably junk. infer_answer_type is the same
    # function the capture logic uses, so gate and capture always agree.
    if infer_answer_type(stage_def or {}) == "open":
        return False
    tokens = engine_clean_text(transcript).split()
    if not tokens or len(tokens) > LIVE_NOISE_TEXT_MAX_TOKENS:
        return False
    if reply_is_ack_only(transcript):
        return False
    if detect_common_intent(transcript).get("intent") != "unknown":
        return False
    if detect_stage_choice(stage_def or {}, transcript):
        return False
    if transcript_overlaps_stage_choice(stage_def or {}, transcript):
        return False
    # Anything with real verbal content goes to the engine, whose bounded
    # noise ladder and grounded-answer path judge it with context this
    # lexical gate does not have. On LOCAL-249ddb0c972a (2026-09-10) the
    # caller answered "भाजपा" at the CM-preference stage -- a real answer
    # naming a party where the menu names politicians -- and this gate
    # discarded it twice ("भाजपा को", "Baja Pa") until she asked the bot
    # "क्या मैं इतना ज़ोर से बोला है?". The engine would have answered her;
    # the gate acted deaf. Only short fragments stay gated: 5+ characters
    # of content pass, while the 4-character speakerphone-echo
    # hallucinations ("life", "book") that once made the bot clarify at a
    # silent caller stay out (test_md_call_fixes).
    if len(engine_clean_text(transcript).replace(" ", "")) >= 5:
        return False
    # A bare number at a stage whose options are numeric ranges is an
    # answer, not noise. On LOCAL-d1ddf41a39bf (2026-09-10) the caller
    # answered the age question with his age -- "53" -- and this gate
    # discarded it twice ("53" is 2 chars and matches no bank token, the
    # banks say 18/30/31/50), so the idle guard spoke "क्या आप लाइन पर
    # हैं?" over a man who had answered twice. The engine's semantic path
    # maps 53 into the 50-से-ऊपर bucket; wherever the menu itself speaks
    # in numbers, numbers must reach the engine.
    if any(tok.isdigit() for tok in tokens) and _stage_choices_have_digits(
        stage_def or {}
    ):
        return False
    return True


def _stage_choices_have_digits(stage_def: Dict[str, Any]) -> bool:
    """Whether any option phrase at this stage contains a digit token."""

    choices = (stage_def or {}).get("choices") or {}
    if not isinstance(choices, dict):
        return False
    for value in choices.values():
        if isinstance(value, str):
            phrases: List[str] = [value]
        elif isinstance(value, (list, tuple, set)):
            phrases = [str(item) for item in value]
        elif isinstance(value, dict):
            raw = (
                value.get("phrases")
                or value.get("keywords")
                or value.get("examples")
                or value.get("labels")
                or []
            )
            phrases = [raw] if isinstance(raw, str) else [
                str(item) for item in raw
            ]
        else:
            continue
        for phrase in phrases:
            if any(ch.isdigit() for ch in str(phrase)):
                return True
    return False


# Grammar/function words that appear inside option phrases without carrying
# the option's meaning; sharing only one of these proves nothing.
_CHOICE_OVERLAP_STOP_TOKENS = {
    "और", "या", "से", "की", "का", "के", "को", "है", "हैं", "में", "पर",
    "तो", "ही", "भी", "जी", "साल", "और", "aur", "ya", "se", "ki", "ka",
    "ke", "ko", "hai", "hain", "mein", "par", "to", "hi", "bhi", "ji",
    "saal", "or", "and", "the", "a", "an", "of", "to", "is",
}


def estimated_playback_seconds(text: str) -> float:
    """Rough spoken duration of a bot line, for idle-clock credit.

    Indian-language TTS at the campaign's rate speaks roughly 13
    characters per second (measured on the prerecorded stage questions:
    ~90 chars ≈ 7s). Precision does not matter here -- the estimate only
    stops the idle guard from counting the bot's own playback against the
    caller's silence budget.
    """

    return min(20.0, max(1.0, len(str(text or "").strip()) / 13.0))


def faint_speech_features(pcm: bytes) -> Tuple[float, float]:
    """(overall rms, envelope modulation depth) for one utterance's PCM.

    The modulation depth is the coefficient of variation of the 20 ms
    energy envelope. Speech syllables pulse it at 2-8 Hz (measured 1.0-1.8
    on real callers, offline probe 2026-09-10); silence, steady hiss, and a
    droning TV sit near zero. At collapsed levels (rms < 30, roughly
    -60 dBFS from speakerphone AGC) pitch evidence is buried and webrtcvad
    is unreliable, but this rhythm survives -- it is the one cheap feature
    that separates "person talking quietly" from "nothing usable".
    """

    frame_bytes = (
        int(LIVE_SAMPLE_RATE_HZ * 0.02) * LIVE_SAMPLE_WIDTH_BYTES
    )
    if frame_bytes <= 0 or len(pcm) < frame_bytes * 10:
        return 0.0, 0.0
    envelope = [
        audioop.rms(pcm[off:off + frame_bytes], LIVE_SAMPLE_WIDTH_BYTES)
        for off in range(0, len(pcm) - frame_bytes + 1, frame_bytes)
    ]
    mean = sum(envelope) / len(envelope)
    if mean <= 0:
        return 0.0, 0.0
    variance = sum((v - mean) ** 2 for v in envelope) / len(envelope)
    overall = (sum(v * v for v in envelope) / len(envelope)) ** 0.5
    return overall, (variance ** 0.5) / mean


def transcript_overlaps_stage_choice(
    stage_def: Dict[str, Any], transcript: str
) -> bool:
    """A content token shared with any option phrase is a partial answer.

    On LOCAL-18c46ad1375d (2026-09-10) the caller answered "सड़क!" at a
    menu whose option phrase was "सड़क और बिजली", and "50 से" where the
    option was "50 से ऊपर". Both were transcribed correctly and then
    discarded as noise because the gate demanded a full detect_stage_choice
    match, so the caller was idle-checked into repeating himself four
    times. One shared content token is enough evidence of a real answer:
    the gate's job is only to drop provable junk, and the engine's capture
    logic stays the sole judge of what the token means.
    """

    tokens = {
        tok
        for tok in _choice_overlap_tokens(transcript)
        if tok not in _CHOICE_OVERLAP_STOP_TOKENS
    }
    if not tokens:
        return False
    choices = (stage_def or {}).get("choices") or {}
    if not isinstance(choices, dict):
        return False
    for value in choices.values():
        if isinstance(value, str):
            phrases: List[str] = [value]
        elif isinstance(value, (list, tuple, set)):
            phrases = [str(item) for item in value]
        elif isinstance(value, dict):
            raw = (
                value.get("phrases")
                or value.get("keywords")
                or value.get("examples")
                or value.get("labels")
                or []
            )
            phrases = [raw] if isinstance(raw, str) else [
                str(item) for item in raw
            ]
        else:
            continue
        for phrase in phrases:
            for tok in _choice_overlap_tokens(phrase):
                if tok in _CHOICE_OVERLAP_STOP_TOKENS:
                    continue
                if tok in tokens:
                    return True
                # STT inflects and mis-segments romanized Hindi: on
                # LOCAL-e8f70580c1df (2026-09-10) "बिजली" came back as
                # "bijliyan" and shared no exact token with the option
                # phrase "bijli". A shared 4+ character stem is answer
                # evidence, junk rarely prefixes an option word.
                if len(tok) >= 4:
                    for cand in tokens:
                        if len(cand) >= 4 and (
                            cand.startswith(tok) or tok.startswith(cand)
                        ):
                            return True
    return False


def _choice_overlap_tokens(text: str) -> List[str]:
    """clean_text tokens, additionally split on hyphens.

    clean_text preserves "-" (it is meaningful inside campaign phrases),
    but batch STT writes compound answers AS hyphenated words: on
    LOCAL-249ddb0c972a (2026-09-10) "सड़क-बिजली" arrived as one token,
    matched nothing, and a correct answer was discarded as noise.
    """

    return [
        piece
        for tok in engine_clean_text(text).split()
        for piece in tok.split("-")
        if len(piece) >= 2 or piece.isdigit()
    ]


def live_transcript_looks_truncated(
    transcript: str,
    voiced_ms: float,
    unheard_ms: float = 0.0,
) -> bool:
    """True when the transcript cannot cover the caller's whole utterance.

    Proof first: audio the recognizer never received cannot be in the text,
    whatever the text looks like. The word-rate check is the fallback for a
    stream that consumed everything and still returned a fragment. See
    LIVE_STT_UNHEARD_TOLERANCE_MS for the call both were measured on.
    """

    if not str(transcript or "").strip():
        # Empty text has its own rescue path and its own logging.
        return False

    if (
        LIVE_STT_UNHEARD_TOLERANCE_MS >= 0
        and unheard_ms > LIVE_STT_UNHEARD_TOLERANCE_MS
    ):
        return True

    # Zero on the main floor is the kill switch for the whole word-rate
    # family, single-word floor included. Testing it after the single-word
    # branch left operators unable to turn the net off: the branch answered
    # first and the switch never ran. Only the unheard-audio proof above is
    # unconditional, because that one is arithmetic rather than a heuristic.
    if LIVE_STT_TRUNCATION_MIN_VOICED_MS <= 0:
        return False

    words = len(str(transcript or "").split())
    if (
        words == 1
        and LIVE_STT_SINGLE_WORD_TRUNCATION_MIN_VOICED_MS > 0
        and voiced_ms >= LIVE_STT_SINGLE_WORD_TRUNCATION_MIN_VOICED_MS
    ):
        return True
    if voiced_ms < LIVE_STT_TRUNCATION_MIN_VOICED_MS:
        return False
    return voiced_ms / words > LIVE_STT_MAX_MS_PER_WORD


def live_script_corroborates_language(transcript: str, language: str) -> bool:
    """Whether the transcript's own script backs up a detected language.

    A language tag is worth acting on only when the words agree with it. The
    recognizer can mislabel Hindi audio as en-IN while still writing it in
    Devanagari, and acting on that tag alone is how a Hindi turn ends up being
    re-recognized as English -- the documented failure mode in
    stt_policy.language_codes_for, where English tags on Hindi audio produced
    fluent English hallucinations. Only en/hi are judged; anything else is
    left to the caller of this function.
    """

    text = str(transcript or "")
    devanagari = len(re.findall(r"[\u0900-\u097f]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    base = base_language(language)
    if base == "en":
        return latin > devanagari
    if base == "hi":
        return devanagari > latin
    return True


def evaluate_barge_in_v2(
    *,
    barge_run_ms: float,
    since_connect_ms: float,
    since_bot_audio_ms: Optional[float],
    tts_active: bool,
    filler_active: bool,
    greeting_active: bool,
    streaming_text: str,
    voiced_ms: float = 0.0,
    echo_latched: bool = False,
) -> Tuple[bool, str, bool]:
    """Decide whether a voiced run may interrupt bot audio.

    Returns (fire, reject_reason, interrupts_bot). reject_reason is one of
    "" (fire or still accumulating), "short_run", "grace", "no_word".
    interrupts_bot distinguishes a real cut of bot audio from a plain
    speech-start while the bot is idle, so telemetry can count actual
    interruptions rather than every caller turn. Pure function so the
    barge-in policy is unit-testable outside the websocket loop.
    """

    if barge_run_ms < LIVE_BARGE_CONSEC_MS:
        return False, "short_run", False

    # The greeting plays on FreeSWITCH without a backend TTS task, so wall
    # time alone cannot bound it (measured greetings run ~10s against a 2s
    # grace). Until the first caller turn completes, treat bot audio as
    # possibly playing so the word gate protects the whole greeting.
    in_greeting_grace = since_connect_ms < LIVE_GREETING_BARGE_GRACE_MS
    bot_playing = (
        in_greeting_grace or greeting_active or tts_active or filler_active
    )

    if not bot_playing:
        # Nothing to interrupt: announce caller speech immediately.
        return True, "", False

    in_turn_grace = (
        since_bot_audio_ms is not None
        and since_bot_audio_ms < LIVE_BARGE_GRACE_MS
    )
    if in_greeting_grace or in_turn_grace:
        return False, "grace", False

    # The wordless valve stays off during the greeting: the greeting plays
    # on FreeSWITCH with no echo cancellation, and its own echo comes back
    # voice-shaped (LOCAL-2cc8fb35080d heard "क्या मेरी बात?" -- the
    # greeting's own words -- as a caller turn). Accumulated "voice" during
    # the greeting therefore proves nothing; a recognised word still does.
    # On a line known to echo, sound without a word proves nothing either,
    # however long it runs (see LIVE_ECHO_LATCH).
    allow_wordless = (
        LIVE_BARGE_NO_WORD_VOICED_MS > 0
        and voiced_ms >= LIVE_BARGE_NO_WORD_VOICED_MS
        and not greeting_active
        and not echo_latched
    )
    if (
        LIVE_BARGE_REQUIRE_WORD
        and not streaming_text
        and (echo_latched or barge_run_ms < LIVE_BARGE_WORD_TIMEOUT_MS)
        and not allow_wordless
    ):
        return False, "no_word", False

    return True, "", True


# A "हेलो" said as the caller picks up is answered by the greeting already
# playing. Replying to it cut the greeting off mid-name or put the same
# question twice in a row: 3 of 10 connected calls on 2026-10-09 (rev 00321),
# two of which hung up within 5s. Rollback: LIVE_GREETING_HELLO_ABSORB=false.
LIVE_GREETING_HELLO_ABSORB = (
    os.getenv("LIVE_GREETING_HELLO_ABSORB", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
# The greeting must still have this much left to play, so a hello near its
# end (when the caller may have missed the question) still gets an answer.
LIVE_GREETING_HELLO_ABSORB_MARGIN_MS = 500.0


def greeting_absorbs_hello(
    transcript: str,
    *,
    stage: str,
    first_turn: bool,
    cut_greeting: bool,
    since_connect_ms: float,
    greeting_audio_ms: float,
) -> bool:
    """Whether a bare hello can go unanswered because the greeting covers it.

    cut_greeting: this utterance sent speech_start, which makes the
    controller stop the greeting, so the caller must hear a reply.
    """

    if not LIVE_GREETING_HELLO_ABSORB or not first_turn or cut_greeting:
        return False
    if stage != "greeting" or greeting_audio_ms <= 0:
        return False
    if since_connect_ms > greeting_audio_ms - LIVE_GREETING_HELLO_ABSORB_MARGIN_MS:
        return False
    return detect_common_intent(transcript).get("intent") == "social_greeting"


# After an absorbed hello the caller may be waiting for the bot as much as
# the bot waits for him: on LOCAL-8cd27c8c9df2 (2026-10-12) both sat silent
# for 8s after the greeting until he said hello again, and the call never
# left the greeting (25 such calls in that batch). This long after the
# greeting audio ends without a word, the identity question is asked once
# more. Rollback: LIVE_GREETING_ABSORB_REASK_SECONDS=0.
LIVE_GREETING_ABSORB_REASK_SECONDS = float(
    os.getenv("LIVE_GREETING_ABSORB_REASK_SECONDS", "3")
)


def greeting_reask_text(greeting_line: str, language: str) -> str:
    """The greeting's question alone, for the re-ask after an absorbed hello."""

    question = stage_question_reask(greeting_line)
    if not question:
        return ""
    return f"जी, {question}" if language.startswith("hi") else question


# The media loop resolves one utterance at a time and reads no audio while it
# does. On LOCAL-e0b0efa5c688 (2026-10-09) turns took 3-7.5s; the caller
# answered again in the meantime and then heard holding lines and "मुझे ठीक से
# समझ नहीं आया। कृपया एक बार फिर बताइए।" played over her answers, with
# holding lines spliced into the middle of the next questions. A request to
# repeat is dropped once the caller has moved on.
# Rollback: LIVE_TURN_SUPERSEDE=false.
LIVE_TURN_SUPERSEDE = (
    os.getenv("LIVE_TURN_SUPERSEDE", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
LIVE_TURN_SUPERSEDE_MIN_VOICED_MS = float(
    os.getenv("LIVE_TURN_SUPERSEDE_MIN_VOICED_MS", "300")
)
# A holding line waits for the caller to stop talking, then still plays: on
# LOCAL-5e81c28704cf (2026-10-09) skipping it outright left a caller saying
# "Hello?" through 18s of silence while two turns timed out.
LIVE_CALLER_TALKING_GAP_S = 0.5
REPEAT_REQUEST_INTENTS = frozenset({
    "clarification",
    "audio_checkin",
    "stt_apology",
    "question_reask_backchannel",
})


class CallerResumeTracker:
    """Records when the caller starts talking, as audio arrives off the wire."""

    def __init__(self, detector: Any) -> None:
        self._detector = detector
        self._run_ms = 0.0
        self._gap_ms = 0.0
        self.spoke_at = 0.0
        self.last_voice_at = 0.0

    def talking(self, now: float) -> bool:
        """Mid-utterance: voice within a normal between-words pause."""
        return now - self.last_voice_at < LIVE_CALLER_TALKING_GAP_S

    def feed(self, chunk: bytes, arrived_at: float) -> None:
        chunk = chunk[: len(chunk) - len(chunk) % LIVE_SAMPLE_WIDTH_BYTES]
        if not chunk:
            return
        chunk_ms = (
            len(chunk) / LIVE_SAMPLE_WIDTH_BYTES / LIVE_SAMPLE_RATE_HZ * 1000.0
        )
        voiced, _ = self._detector.process(chunk)
        if not voiced:
            self._gap_ms += chunk_ms
            if self._gap_ms >= LIVE_BARGE_IN_NOISE_RESET_MS:
                self._run_ms = 0.0
            return
        self._gap_ms = 0.0
        self.last_voice_at = arrived_at
        before = self._run_ms
        self._run_ms += chunk_ms
        if before < LIVE_TURN_SUPERSEDE_MIN_VOICED_MS <= self._run_ms:
            self.spoke_at = arrived_at


# A stage answer is held rather than stored while the caller is still
# talking as it resolves. On LOCAL-ef0d1b921b9a (2026-10-12) "भाई यहां तो सब
# सही है" was stored as the local issue while the caller went on "हां, सब
# व्यवस्था ठीक-ठाक ही है", and that continuation became the answer to the
# satisfaction question he had not heard yet; "बीजेपी", said before the party
# question played, was stored as his party. The held words are merged with
# what he says next, or answered alone once he has been quiet for
# LIVE_TURN_HOLD_COMMIT_SECONDS with nothing usable said.
# Rollback: LIVE_TURN_HOLD_ANSWER=false.
LIVE_TURN_HOLD_ANSWER = (
    os.getenv("LIVE_TURN_HOLD_ANSWER", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
LIVE_TURN_HOLD_COMMIT_SECONDS = float(
    os.getenv("LIVE_TURN_HOLD_COMMIT_SECONDS", "2.0")
)
# A short fragment that only earns a request to repeat is held the same way
# instead of being answered: on the 2026-10-15 batch 20 of 39 unspoken
# replies were 160-880ms pieces of a longer local-issue answer ("sadak...
# aur bijli bhi"). Held, the piece is answered together with what follows,
# or alone once the caller has been quiet for LIVE_TURN_HOLD_COMMIT_SECONDS.
# 0 disables.
LIVE_FRAGMENT_HOLD_MAX_VOICED_MS = float(
    os.getenv("LIVE_FRAGMENT_HOLD_MAX_VOICED_MS", "1000")
)
HELD_TURN_REASONS = frozenset({"answer_held", "fragment_held"})


def stage_answer_stored(
    before: Dict[str, Any],
    after: Dict[str, Any],
) -> bool:
    """Whether a turn stored or changed a survey answer (not bookkeeping)."""

    return any(
        not str(key).startswith("_")
        and not str(key).endswith("__raw")
        and value != before.get(key)
        for key, value in after.items()
    )


def turn_supersede_reason(
    result: Dict[str, Any],
    *,
    caller_resumed: bool,
    heard_over_bot_line: bool,
    answer_stored: bool = False,
    voiced_ms: float = 0.0,
    already_held: bool = False,
) -> str:
    """Why a reply should go unspoken, or "" to speak it.

    heard_over_bot_line: the utterance ended while a bot line it did not
    cut was still playing, so the caller has not heard that line out yet.
    answer_stored: the turn stored a stage answer and may still be held.
    voiced_ms / already_held: a short fragment is held once; a turn that
    already folded a held fragment in is answered as it stands.
    """

    if not LIVE_TURN_SUPERSEDE or result.get("end_call"):
        return ""
    if str(result.get("intent") or "") == "lagging_speech_ignored":
        # The engine's delivery gate: words spoken over a question line that
        # played on belong to the previous question. Nothing to say.
        return "lagging_speech"
    if str(result.get("intent") or "") == "side_talk_wait":
        # The caller is talking to someone in the room; wait.
        return "side_talk"
    if answer_stored and caller_resumed and LIVE_TURN_HOLD_ANSWER:
        return "answer_held"
    if str(result.get("intent") or "") not in REPEAT_REQUEST_INTENTS:
        return ""
    if heard_over_bot_line and not caller_resumed:
        # A sound over the bot's own question is a backchannel to it, not
        # the start of an answer: dropped, never held to be asked about.
        return "over_bot_line"
    if (
        LIVE_FRAGMENT_HOLD_MAX_VOICED_MS > 0
        and LIVE_TURN_HOLD_ANSWER
        and not already_held
        and 0 < voiced_ms < LIVE_FRAGMENT_HOLD_MAX_VOICED_MS
    ):
        return "fragment_held"
    if caller_resumed:
        return "caller_resumed"
    if heard_over_bot_line:
        return "over_bot_line"
    return ""


def question_options_start_ms(
    line: Optional[Dict[str, Any]],
    line_total_ms: float,
) -> float:
    """Estimated offset at which a menu line starts listing its options.

    Menu questions put the options after a colon; speech is close enough
    to uniform that the colon's character position scales to time. 0 when
    the line, its length or a colon is unknown.
    """

    text = str((line or {}).get("bot_text") or "")
    if line_total_ms <= 0 or ":" not in text or len(text) < 2:
        return 0.0
    return line_total_ms * text.index(":") / len(text)


def lagging_speech_window_ms(options_start_ms: float) -> float:
    """How far into a question line speech still predates its options."""

    return max(LIVE_QUESTION_DELIVERY_MIN_MS, float(options_start_ms or 0.0))


def snapshot_turn_state(session: CallSession) -> Dict[str, Any]:
    return {
        "answers": copy.deepcopy(session.answers),
        "last_bot_text": session.last_bot_text,
        "transcript_len": len(session.transcript),
        "stage": session.stage,
    }


def rollback_unspoken_reply(
    session: CallSession,
    snapshot: Dict[str, Any],
) -> None:
    """Undo a reply that will not be spoken; the caller's words stay on record."""

    session.answers.clear()
    session.answers.update(snapshot["answers"])
    session.last_bot_text = snapshot["last_bot_text"]
    session.stage = snapshot.get("stage", session.stage)
    keep = int(snapshot["transcript_len"])
    session.transcript[keep:] = [
        turn
        for turn in session.transcript[keep:]
        if turn.get("speaker") != "BOT"
    ]


def drop_held_customer_line(
    session: CallSession,
    held: Dict[str, Any],
) -> None:
    """Remove a held turn's own line; the merged turn records the words again."""

    text = str(held.get("text") or "").strip()
    start = int(held.get("transcript_len") or 0)
    for index in range(len(session.transcript) - 1, start - 1, -1):
        entry = session.transcript[index]
        if (
            str(entry.get("speaker") or "").upper() == "CUSTOMER"
            and str(entry.get("text") or "").strip() == text
        ):
            del session.transcript[index]
            return

# webrtcvad ships in the image already. It classifies 20ms frames as voice or
# not-voice, which a plain RMS reading cannot do: traffic rumble and horns are
# loud but are not speech. Rollback: LIVE_VAD_USE_WEBRTC=false.
LIVE_VAD_USE_WEBRTC = (
    os.getenv("LIVE_VAD_USE_WEBRTC", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)

# 0 is permissive, 3 rejects the most non-speech. Measured against the client's
# UAT recordings: level 3 is the only setting that rejects traffic rumble (0.08
# voiced vs 1.00 at level 2) and it costs almost nothing on real callers (0.96
# loud, 0.76 quiet). Horns are rejected at every level.
LIVE_VAD_AGGRESSIVENESS = max(
    0,
    min(3, int(os.getenv("LIVE_VAD_AGGRESSIVENESS", "3"))),
)

# Fraction of the 20ms frames in a chunk that must be voice for the chunk to
# count as speech. Filters single-frame clicks and pops.
LIVE_VAD_FRAME_VOTE = float(
    os.getenv("LIVE_VAD_FRAME_VOTE", "0.5")
)

# On a noisy line the fixed RMS gate is always open, so the floor is measured
# per call and speech must clear it by this ratio (2.5x is about 8dB).
LIVE_VAD_NOISE_MARGIN = float(
    os.getenv("LIVE_VAD_NOISE_MARGIN", "2.5")
)

# Listen-harder: on LOCAL-165f438ba126 (2026-09-09) a caller said "बोलिए"
# audibly on the recording, but too faint for the 300-RMS gate, so the call
# ended as silence with zero customer turns. When the bot has asked a
# question and heard NOTHING for this many seconds, the RMS gate drops by
# the factor below so faint speech reaches webrtcvad -- which still votes
# per frame -- and then STT. The semantic filters (wordless discard,
# noise-text gate, NOISE_NOT_ADDRESSED) judge what the looser gate admits.
# Only the energy bar moves, only while idle-waiting, and never when
# webrtcvad is unavailable (the energy gate is the sole judge then).
# Rollback: LIVE_LISTEN_HARDER_AFTER_SECONDS=0 disables.
LIVE_LISTEN_HARDER_AFTER_SECONDS = float(
    os.getenv("LIVE_LISTEN_HARDER_AFTER_SECONDS", "6")
)
LIVE_LISTEN_HARDER_FACTOR = float(
    os.getenv("LIVE_LISTEN_HARDER_FACTOR", "0.5")
)
# Until the caller's FIRST recognized word, listen harder sooner. On
# LOCAL-8fba13818cac (2026-09-11) the caller's opening "हाँ जी" was too
# quiet to cross the normal bar: the media loop saw zero speech for 12s,
# the idle guard then asked "क्या आप लाइन पर हैं?" as the call's second
# line, and his louder retry was still burned as a wordless barge. He
# reports the recording shows his voice low only at the opening -- pickup
# distance, speakerphone fumbling. Same protected mechanism (webrtcvad
# still votes per frame), just a shorter wait while nothing has ever been
# heard. Rollback: LIVE_LISTEN_HARDER_FIRST_TURN_SECONDS=0 restores the
# single 6s rule.
LIVE_LISTEN_HARDER_FIRST_TURN_SECONDS = float(
    os.getenv("LIVE_LISTEN_HARDER_FIRST_TURN_SECONDS", "2")
)
# And give that first exchange more idle grace before "are you there?":
# people fumble at pickup, and the reprompt as the second-ever bot line
# reads as rude. Mid-call idles keep LIVE_IDLE_REPROMPT_SECONDS. Applies
# only when it is LONGER than the normal idle wait.
# Rollback: LIVE_IDLE_FIRST_GRACE_SECONDS=0.
LIVE_IDLE_FIRST_GRACE_SECONDS = float(
    os.getenv("LIVE_IDLE_FIRST_GRACE_SECONDS", "18")
)

LIVE_VAD_NOISE_FLOOR_ALPHA = float(
    os.getenv("LIVE_VAD_NOISE_FLOOR_ALPHA", "0.05")
)


class CallerSpeechDetector:
    """Decide whether a chunk of caller audio actually contains speech.

    A plain RMS reading is a loudness meter, so a horn, a door or a passing
    truck cleared the fixed gate exactly like a voice and cancelled bot
    playback mid-sentence. webrtcvad classifies 20ms frames as voice or
    not-voice, and the energy gate is measured per call so a noisy line raises
    the bar instead of latching open.

    The detector fails open: if webrtcvad is unavailable or errors, the chunk
    is treated as speech, because a deaf bot is worse than a jumpy one.
    """

    _FRAME_MS = 20

    def __init__(self) -> None:
        self._frame_bytes = int(
            LIVE_SAMPLE_RATE_HZ
            * LIVE_SAMPLE_WIDTH_BYTES
            * self._FRAME_MS
            / 1000
        )
        self._residual = bytearray()
        # Starts at zero so the gate opens at LIVE_VAD_RMS_THRESHOLD exactly as
        # before, then rises only if this particular line proves to be noisy.
        self._noise_floor = 0.0
        # Set by the media loop while the bot is idle waiting for an answer
        # that is not coming: lowers the RMS bar so a faint caller reaches
        # webrtcvad instead of being dismissed as silence (LOCAL-165f438ba126).
        self.listen_harder = False
        self._vad = None
        if LIVE_VAD_USE_WEBRTC and webrtcvad is not None:
            try:
                self._vad = webrtcvad.Vad(LIVE_VAD_AGGRESSIVENESS)
            except Exception as exc:  # pragma: no cover
                logger.warning(
                    "webrtcvad unavailable, falling back to energy VAD: %s",
                    exc,
                )
                self._vad = None

    @property
    def noise_floor(self) -> int:
        return int(self._noise_floor)

    @property
    def using_webrtc(self) -> bool:
        return self._vad is not None

    def reset(self) -> None:
        """Drop partial frames so the next utterance starts frame-aligned."""
        self._residual.clear()

    def process(self, chunk: bytes) -> Tuple[bool, int]:
        rms = audioop.rms(chunk, LIVE_SAMPLE_WIDTH_BYTES)

        threshold = float(LIVE_VAD_RMS_THRESHOLD)
        if self.listen_harder and self._vad is not None:
            # Only with webrtcvad present: below the normal bar the frame
            # vote is the sole thing separating a faint voice from a fan,
            # so without it the bar must not move.
            threshold *= LIVE_LISTEN_HARDER_FACTOR
        gate = max(
            threshold,
            self._noise_floor * LIVE_VAD_NOISE_MARGIN,
        )

        voiced = rms >= gate
        if voiced and self._vad is not None:
            voiced = self._frame_vote(chunk)

        if not voiced:
            self._noise_floor = (
                (1.0 - LIVE_VAD_NOISE_FLOOR_ALPHA) * self._noise_floor
                + LIVE_VAD_NOISE_FLOOR_ALPHA * float(rms)
            )

        return voiced, rms

    def _frame_vote(self, chunk: bytes) -> bool:
        self._residual.extend(chunk)
        frames = 0
        speech_frames = 0

        while len(self._residual) >= self._frame_bytes:
            frame = bytes(self._residual[: self._frame_bytes])
            del self._residual[: self._frame_bytes]
            frames += 1
            try:
                if self._vad.is_speech(frame, LIVE_SAMPLE_RATE_HZ):
                    speech_frames += 1
            except Exception:
                return True

        if not frames:
            return True

        return (speech_frames / frames) >= LIVE_VAD_FRAME_VOTE

# Caller pre-roll kept behind the speech-start edge so the first phoneme is not
# clipped. Default stays 300ms (UAT6-proven); raise to 800 only after barge-in
# false-fire checks pass. Rollback: LIVE_AUDIO_PREBUFFER_MS=300.
LIVE_AUDIO_PREBUFFER_MS = int(
    os.getenv("LIVE_AUDIO_PREBUFFER_MS", "300")
)

# When streaming STT ends with an empty transcript, ask once more instead of
# silently dropping the turn (KT failure mode). Never promotes batch STT to the
# hot path. Rollback: LIVE_EMPTY_STT_REPROMPT=false.
LIVE_EMPTY_STT_REPROMPT = (
    os.getenv("LIVE_EMPTY_STT_REPROMPT", "true").lower() == "true"
)

# After the single reprompt the bot used to fall silent and hold the line
# open indefinitely. On the 2026-08-28 PM-KISAN batch one call produced 22
# consecutive empty-STT turns across seven minutes: loud audio (RMS up to
# 8967) that Google returned no transcript for, which is what an answering
# machine or an unusable line looks like from here. Give up after this many
# consecutive empty turns and close the call politely.
# Rollback: LIVE_MAX_EMPTY_STT_TURNS=0 restores the old hold-forever behaviour.
try:
    LIVE_MAX_EMPTY_STT_TURNS = int(
        os.getenv("LIVE_MAX_EMPTY_STT_TURNS", "5")
    )
except (TypeError, ValueError):
    LIVE_MAX_EMPTY_STT_TURNS = 5

# A caller who never speaks at all produces no utterances, so neither the
# empty-STT reprompt nor the wordless-discard guard ever fires and the line
# stays open silently (2026-09-01 batch: a 108-second call with zero caller
# turns). After this much silence with no bot audio playing, ask if the
# caller is there; after the reprompt budget, close the call politely.
# Rollback: LIVE_IDLE_REPROMPT_SECONDS=0 disables the idle guard.
LIVE_IDLE_REPROMPT_SECONDS = float(
    os.getenv("LIVE_IDLE_REPROMPT_SECONDS", "18")
)
LIVE_IDLE_MAX_REPROMPTS = int(
    os.getenv("LIVE_IDLE_MAX_REPROMPTS", "2")
)
# A line that has NEVER produced one recognized word gets a shorter ladder.
# A real person speaks within seconds of answering; ~70% of answered calls
# are voicemail/pocket answers, and giving each the full two-reprompt budget
# held them open 90-120s (2026-09-03 batch). One check, then goodbye: ~65s.
# A caller who has spoken even once keeps the full reprompt budget.
LIVE_NEVER_SPOKE_MAX_REPROMPTS = int(
    os.getenv("LIVE_NEVER_SPOKE_MAX_REPROMPTS", "1")
)
# After IDLE_GIVE_UP the goodbye line gets this long to play out before the
# server closes the socket and marks the call ended itself.
IDLE_GIVE_UP_GRACE_SECONDS = float(
    os.getenv("VOXA_IDLE_GIVE_UP_GRACE_SECONDS", "12")
)

# When streaming STT yields nothing at speech-end, recover the buffered audio
# with a bounded batch recognize before reprompting. Captured misses proved the
# audio is recognizable (e.g. "what would be the policy price?") — streaming just
# had not emitted a final within the grace window. The deadline caps the dead-air
# risk that originally removed batch from the hot path. Rollback:
# LIVE_EMPTY_STT_BATCH_FALLBACK=false.
LIVE_EMPTY_STT_BATCH_FALLBACK = (
    os.getenv("LIVE_EMPTY_STT_BATCH_FALLBACK", "true").lower() == "true"
)
LIVE_EMPTY_STT_BATCH_DEADLINE_SECONDS = float(
    # V2 auto detection is ~1s from India and a same-turn replay on the global
    # fallback is ~0.8s. 2.5s timed out once on LOCAL-1abc7e664dd2
    # (2026-09-16) and the caller's answer was lost outright; 4s still sits
    # inside the thinking-filler window and a slow rescue beats none.
    os.getenv("LIVE_EMPTY_STT_BATCH_DEADLINE_SECONDS", "4.0")
)

# The rescue above only fired on a COMPLETELY empty stream, so a recognizer
# that finalized mid-utterance won instead: its fragment is non-empty, which
# skipped both the grace wait and the batch pass, and the rest of the
# caller's sentence was never transcribed at all.
#
# Lavanya, 2026-09-07 (call LOCAL-57bf5bddee9d): 2500ms of "yes, I am
# speaking" was accepted as 'speaking' and 3040ms as 'Yah.', each in
# stt_ms=0.01 -- no wait, no rescue. On the same call every turn where
# streaming returned nothing went to the batch pass and came back complete
# ("Yes, yes, I got it.", "Yeah, it must be very much available for the
# people."). The audio was always fine; we were throwing most of it away.
#
# Two independent triggers, because a word-rate rule alone leaves marginal
# truncations through ('I got ITE' from 2520ms reads as plausible speech).
#
# 1. PROOF. LiveStreamingRecognizer.unheard_ms() reports utterance audio the
#    recognizer never received -- Google closed the stream and feed() then
#    discarded the rest of the sentence. That is a measurement, so it catches
#    a truncation of any length, marginal ones included. The tolerance only
#    absorbs the chunks that can be in flight between the queue and the
#    request generator at the instant we read it.
LIVE_STT_UNHEARD_TOLERANCE_MS = float(
    os.getenv("LIVE_STT_UNHEARD_TOLERANCE_MS", "250")
)
# A second unreadable-but-voiced reply at the identity question counts as
# yes (see GREETING_ASSUMED_YES). Empty stage list disables it.
LIVE_GREETING_ASSUME_YES_STAGES = frozenset(
    s.strip() for s in os.getenv(
        "LIVE_GREETING_ASSUME_YES_STAGES", "greeting"
    ).split(",") if s.strip()
)
LIVE_GREETING_ASSUME_YES_MIN_VOICED_MS = float(
    os.getenv("LIVE_GREETING_ASSUME_YES_MIN_VOICED_MS", "250")
)
# 2. IMPLAUSIBLE RATE, for the case where the stream consumed everything and
#    still returned a fragment. Measured against VOICED milliseconds, not
#    utterance length: LIVE_VAD_SILENCE_MS adds ~1.1s of trailing silence to
#    every utterance, so a genuine "Yes." spans 1400ms of utterance but only
#    ~300ms of speech and never trips the floor.
LIVE_STT_TRUNCATION_MIN_VOICED_MS = float(
    os.getenv("LIVE_STT_TRUNCATION_MIN_VOICED_MS", "1200")
)
# A separate one-word floor catches LOCAL-52c67eabbc8e: 960ms of voiced
# "थोड़ा बहुत संतुष्ट हूं" had only the interim "थोड़ा". Keeping this
# separate preserves genuine two-word short answers such as "No. No.".
LIVE_STT_SINGLE_WORD_TRUNCATION_MIN_VOICED_MS = float(
    os.getenv(
        "LIVE_STT_SINGLE_WORD_TRUNCATION_MIN_VOICED_MS",
        "800",
    )
)
# Conversational Hindi and English run 350-400ms per word. 450 is above that
# and below the 473ms/word that let 'I got ITE' pass, so the marginal cases
# now trigger. Being wrong here is cheap and safe by construction: the longer
# transcript always wins, so a false positive costs one batch call (~$0.0008)
# and can never shorten a good result.
LIVE_STT_MAX_MS_PER_WORD = float(
    os.getenv("LIVE_STT_MAX_MS_PER_WORD", "450")
)

# A grounded answer needs a live model call, so some turns cannot be made fast.
# Those turns play a short holding line instead of leaving the caller in silence.
# Rollback: LIVE_THINKING_FILLER=false.
LIVE_THINKING_FILLER = (
    os.getenv("LIVE_THINKING_FILLER", "true").lower() == "true"
)
# Below the Gemini median (~1.25s engine on 2026-09-02) on purpose. At the
# old 1800ms the filler played 3 times in 83 calls while callers sat in ~3s
# of silence (0.9s STT final + 1.3s Gemini + TTS start) and said "हेलो?" into
# the gap, derailing the turn (31/83 calls had repeated hellos). Local turns
# resolve in <50ms of engine time and still never hear it; only turns that
# actually go to the LLM get covered.
# Raised to 1400ms on 2026-10-09: with Gemini on asia-south1 (~0.7s per
# request), two-request turns land at 1.1-1.3s, so at 1000ms 3 of 9 holding
# lines were followed by the answer 0.1-0.3s later ("जी, एक क्षण। माफ़
# कीजिए..."). A ~2s pause is already accepted by the repeat delay below.
LIVE_THINKING_FILLER_DELAY_SECONDS = float(
    os.getenv("LIVE_THINKING_FILLER_DELAY_MS", "1400")
) / 1000.0
# A holding line that played moments ago must not play again for a merely
# ordinary turn: "जी, एक क्षण" before every question reads as a machine
# (client, 2026-09-10 UP survey). Within the rest window the filler waits for
# the repeat delay instead of the base delay -- a pause under ~2s is how a
# human sounds between questions, and the anti-silence guarantee still holds
# because a turn slower than the repeat delay gets covered after all.
# Rollback: LIVE_THINKING_FILLER_REST_SECONDS=0 restores cover-every-turn.
LIVE_THINKING_FILLER_REST_SECONDS = float(
    os.getenv("LIVE_THINKING_FILLER_REST_SECONDS", "30")
)
LIVE_THINKING_FILLER_REPEAT_DELAY_SECONDS = float(
    os.getenv("LIVE_THINKING_FILLER_REPEAT_DELAY_MS", "2200")
) / 1000.0


def thinking_filler_delay_seconds(
    last_filler_monotonic: Optional[float],
    now_monotonic: float,
) -> float:
    """How long this turn may run unresolved before a holding line covers it.

    Pure so the rest-window arithmetic is unit-testable away from the media
    loop.
    """

    if (
        LIVE_THINKING_FILLER_REST_SECONDS > 0
        and last_filler_monotonic is not None
        and (now_monotonic - last_filler_monotonic)
        < LIVE_THINKING_FILLER_REST_SECONDS
    ):
        return LIVE_THINKING_FILLER_REPEAT_DELAY_SECONDS
    return LIVE_THINKING_FILLER_DELAY_SECONDS


# The faint keystroke bed can be dropped without a redeploy if a campaign wants
# the holding line dry. Rollback: LIVE_THINKING_FILLER_KEYBOARD=false.
LIVE_THINKING_FILLER_KEYBOARD = (
    os.getenv("LIVE_THINKING_FILLER_KEYBOARD", "true").lower() == "true"
)
# Ceiling on how long the answer waits for an in-flight filler to finish, so a
# stalled send cannot hold the reply back.
LIVE_THINKING_FILLER_MAX_WAIT_SECONDS = float(
    os.getenv("LIVE_THINKING_FILLER_MAX_WAIT_MS", "2500")
) / 1000.0
# A turn still unresolved this long after its holding line started gets one
# more ("कृपया लाइन पर रहिए"), so a slow model call is never a single
# "एक क्षण" followed by silence. Timed to land just before the live Gemini
# deadline (LIVE_GEMINI_TIMEOUT_MS) gives up: 1.4s + 3.1s = 4.5s. 0 disables.
LIVE_THINKING_HOLD_AGAIN_SECONDS = float(
    os.getenv("LIVE_THINKING_HOLD_AGAIN_MS", "3100")
) / 1000.0
# Holding lines one call may hear, "कृपया लाइन पर रहिए" included. Seven calls
# on the 2026-10-13 evening gate (rev 00338) heard 3-6, mostly while audio
# arbitration re-checked a clarification; the client: "it should say ek
# kshan once or twice and wait for a bit". Past the cap a slow turn is
# simply waited out. 0 removes the cap.
LIVE_THINKING_FILLER_MAX_PER_CALL = int(
    os.getenv("LIVE_THINKING_FILLER_MAX_PER_CALL", "2")
)


def thinking_filler_allowed(played_this_call: int) -> bool:
    return (
        LIVE_THINKING_FILLER_MAX_PER_CALL <= 0
        or played_this_call < LIVE_THINKING_FILLER_MAX_PER_CALL
    )

# Consecutive turns a new caller language must win before the call actually
# mirrors it. Default 1 keeps the switch-on-first-signal behaviour; raise to 2
# on the VM to trade a one-turn lag for immunity to a single mis-detected turn.
# Rollback: LIVE_LANGUAGE_SWITCH_MIN_TURNS=1.
LIVE_LANGUAGE_SWITCH_MIN_TURNS = max(
    1,
    int(os.getenv("LIVE_LANGUAGE_SWITCH_MIN_TURNS", "2")),
)
VOXA_AUTO_LANG_MIRROR = (
    os.getenv("VOXA_AUTO_LANG_MIRROR", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)

LIVE_MAX_UTTERANCE_SECONDS = int(
    os.getenv("LIVE_MAX_UTTERANCE_SECONDS", "20")
)

# A line carrying television, music or an IVR never goes quiet, so every
# utterance runs to the cap almost fully voiced and STT finds a word or two
# in it at most ("हेलो" from 16s of sound). On LOCAL-1262571c7034
# (2026-10-15) that greeted the television three times. Two such utterances
# in a row are an unusable line: close it the way empty STT does.
# Rollback: LIVE_CONTINUOUS_AUDIO_STRIKES=0.
LIVE_CONTINUOUS_AUDIO_STRIKES = int(
    os.getenv("LIVE_CONTINUOUS_AUDIO_STRIKES", "2")
)
LIVE_CONTINUOUS_AUDIO_MIN_VOICED_RATIO = float(
    os.getenv("LIVE_CONTINUOUS_AUDIO_MIN_VOICED_RATIO", "0.7")
)
LIVE_CONTINUOUS_AUDIO_MAX_TOKENS = int(
    os.getenv("LIVE_CONTINUOUS_AUDIO_MAX_TOKENS", "2")
)


def utterance_is_continuous_audio(
    utterance_ms: float,
    voiced_ms: float,
    transcript: str,
) -> bool:
    """An utterance that ran to the cap, mostly voiced, with almost no words."""

    if LIVE_CONTINUOUS_AUDIO_STRIKES <= 0:
        return False
    if utterance_ms < LIVE_MAX_UTTERANCE_SECONDS * 1000:
        return False
    if voiced_ms < LIVE_CONTINUOUS_AUDIO_MIN_VOICED_RATIO * utterance_ms:
        return False
    tokens = engine_clean_text(transcript or "").split()
    return len(tokens) <= LIVE_CONTINUOUS_AUDIO_MAX_TOKENS

# Opt-in depth floor: refuse a compiled campaign that carries fewer usable
# local intents than this. Default 0 keeps depth advisory (score is reported
# but never blocks). Set on the server once campaigns are expected to be deep.
# Rollback: MIN_USABLE_LOCAL_INTENTS=0.
MIN_USABLE_LOCAL_INTENTS = max(
    0,
    int(os.getenv("MIN_USABLE_LOCAL_INTENTS", "0")),
)


# Every route the bot answers without an LLM round-trip. The release gate is
# measured off this, so a new local path must be added here or it is scored as
# an LLM turn.
LOCAL_ROUTE_SOURCE_PREFIXES = (
    "campaign_local",
    "campaign_faq",
    "campaign_sense",
    "stage_choice",
    "universal_intent",
    "global_local",
    # Learned from an earlier confident Gemini resolution and answered
    # from the per-instance memory cache: no LLM round-trip on this turn.
    "intent_memory",
)


def is_local_route(source: str) -> bool:
    return str(source or "").startswith(LOCAL_ROUTE_SOURCE_PREFIXES)


LIVE_SAMPLE_RATE_HZ = 16000
LIVE_SAMPLE_WIDTH_BYTES = 2

# How long speech-end waits for the streaming recognizer before paying the
# batch rescue. 0.25s was tuned for models that emit interims mid-utterance;
# latest_long@global delivers its FIRST result 0.4-0.9s after audio starts,
# so on the 2026-09-01 1000-call batch 83% of short (<=2s) utterances hit
# the rescue: double STT billing and a 1.3s median wait for a result the
# stream produced moments later anyway. 0.9s covers the measured first-result
# latency and is still cheaper and faster than the rescue it replaces; turns
# with an interim already in hand never wait at all.
LIVE_STREAMING_STT_FINAL_GRACE_SECONDS = float(
    os.getenv(
        "LIVE_STREAMING_STT_FINAL_GRACE_SECONDS",
        "0.9",
    )
)

# How long an interim already in hand waits for the recognizer's final.
# "Turns with an interim never wait at all" (above) was tuned for latency,
# and LOCAL-c2ba88371fb3 (2026-09-09, reported by the client as "STT did
# not capture caller completely") is the counterexample: VAD closed on
# 600ms of silence holding the 3-word tail of the sentence, the engine ran
# with it 2ms later, and the recognizer's final -- all 6 words, including
# the "yes" at the front -- arrived 151ms after that and was thrown away.
# The re-ask that followed turned the caller's yes into a hangup recorded
# as a refusal. Finalizing after end-of-audio typically takes 100-300ms,
# so this short wait buys whole sentences for a fraction of the full grace.
LIVE_STREAMING_STT_INTERIM_FINAL_GRACE_SECONDS = float(
    os.getenv(
        "LIVE_STREAMING_STT_INTERIM_FINAL_GRACE_SECONDS",
        "0.4",
    )
)

# Recognizers that stream no interims and finalize ~1.0s (p90 1.3s) after
# audio ends: chirp_3@eu had text before the caller stopped on 1 of 23 of
# Lalit's turns (latest_long: 17). An empty stream at speech end is normal
# for them, so the rescue is not started early and the grace covers the
# final.
STT_FINAL_ONLY_MODELS = frozenset({"chirp_2", "chirp_3"})
LIVE_STREAMING_STT_FINAL_ONLY_GRACE_SECONDS = float(
    os.getenv("LIVE_STREAMING_STT_FINAL_ONLY_GRACE_SECONDS", "1.8")
)

# The rescue for a Hindi turn the stream could not hear: Gemini and the
# batch chain run together, and Gemini's reading wins if it lands within
# STT_RESCUE_GEMINI_WAIT_SECONDS. asia-south1 answered 429 and 18-30s on
# 2026-10-10, so the chain's result is the floor, never a wait. "chain"
# restores the batch chain alone.
STT_RESCUE_ENGINE = os.getenv("VOXA_STT_RESCUE_ENGINE", "gemini").strip().lower()
STT_RESCUE_GEMINI_WAIT_SECONDS = float(
    os.getenv("VOXA_STT_RESCUE_GEMINI_WAIT_SECONDS", "3.0")
)
# Both readings are reconciled (app/stt_consensus.py) instead of taking
# Gemini's whenever it lands. Under live load the chain finished more than
# 0.5s after Gemini on 164 of ~216 rescues (rev 00338, 2026-10-13), so when
# the chain could change Gemini's reading (a yes/no, a filler) it is awaited
# until the rescue's own Gemini wait is spent, and at least this long; other
# readings never wait for it. Rollback: VOXA_STT_RESCUE_CROSSCHECK=false.
STT_RESCUE_CROSSCHECK = (
    os.getenv("VOXA_STT_RESCUE_CROSSCHECK", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
STT_RESCUE_CROSSCHECK_SECONDS = float(
    os.getenv("VOXA_STT_RESCUE_CROSSCHECK_SECONDS", "0.5")
)
# The whole rescue returns inside this, so it always lands before the turn
# stops waiting for it. On the 2026-10-14 gate (rev 00340) 36 of 55 empty
# turns were the turn giving up at 4s on a rescue that was still waiting on
# the chain with no timeout.
STT_RESCUE_BUDGET_SECONDS = float(
    os.getenv(
        "VOXA_STT_RESCUE_BUDGET_SECONDS",
        str(max(0.5, LIVE_EMPTY_STT_BATCH_DEADLINE_SECONDS - 0.3)),
    )
)

# V2 open-set detection is the primary STT path because the client requires
# automatic Hindi/English handling. Replaying Lalit's rejected buffers gave
# 3/4 usable "yes" transcripts on chirp_2@asia-southeast1 versus 0/4 on V1
# default. One noisy buffer was detected as Kyrgyz, so every result is checked
# against STT_TRUSTED_LANGS and replayed on the bilingual fallback when needed.
# Rollback: STT_USE_V2=false restores the proven V1 latest_short path.
STT_USE_V2 = (
    os.getenv("STT_USE_V2", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
STT_V2_MODEL = os.getenv("STT_V2_MODEL", "chirp_2").strip() or "chirp_2"
STT_V2_LOCATION = (
    os.getenv("STT_V2_LOCATION", "asia-southeast1").strip()
    or "asia-southeast1"
)
STT_V2_FALLBACK_MODEL = (
    os.getenv("STT_V2_FALLBACK_MODEL", "telephony_short").strip()
    or "telephony_short"
)
STT_V2_FALLBACK_LOCATION = (
    os.getenv("STT_V2_FALLBACK_LOCATION", "global").strip() or "global"
)
STT_V2_AUTO_LANGUAGE_MODELS = {
    value.strip()
    for value in os.getenv(
        "STT_V2_AUTO_LANGUAGE_MODELS", "chirp_2,chirp_3"
    ).split(",")
    if value.strip()
}
STT_TRUSTED_LANGS = {
    value.strip().lower().split("-", 1)[0]
    for value in os.getenv("STT_TRUSTED_LANGS", "hi,en").split(",")
    if value.strip()
}


def trusted_langs_for(session_language: str) -> Tuple[str, ...]:
    """The env default plus the call's own language.

    A Telugu campaign must trust "te" transcripts, but adding te to the
    global env would loosen the garble gate on every Hindi campaign, so the
    session language is admitted per call instead.
    """

    session_base = base_language(session_language)
    if session_base:
        return tuple(STT_TRUSTED_LANGS | {session_base})
    return tuple(STT_TRUSTED_LANGS)
STT_MIN_CLEAR_TOKENS = max(
    1, int(os.getenv("STT_MIN_CLEAR_TOKENS", "2"))
)
STT_PRIMARY_RETRY_SECONDS = max(
    1, int(os.getenv("STT_PRIMARY_RETRY_SECONDS", "300"))
)

# V1 remains an immediate rollback and the final fallback if V2 clients are not
# available in the deployed package.
LIVE_STT_MODEL = (
    os.getenv("LIVE_STT_MODEL", "latest_short").strip() or "latest_short"
)

_stt_failover_state = {
    "active_is_fallback": False,
    "primary_failed_at": 0.0,
    "lock": threading.Lock(),
}

# (model, location, base language) pairs the provider has told us it cannot
# serve. Unlike a failover, this verdict never changes on its own, so it is
# remembered and skipped rather than re-attempted: the ECI Telugu call spent
# ~10s of every turn re-learning that telephony_short@global has no Telugu.
_stt_unsupported_targets: Set[Tuple[str, str, str]] = set()
_stt_unsupported_lock = threading.Lock()


class ClientCampaignCompileRequest(BaseModel):
    client_id: str = "default-client"
    campaign_id: str
    campaign_name: str
    campaign_script: str
    default_language: str = "en-IN"
    supported_languages: List[str] = Field(default_factory=list)
    customer_variables: Dict[str, Any] = Field(default_factory=dict)
    force_recompile: bool = False
    # Creation-time voice options. Defaults preserve existing behavior
    # (female voice, barge-in on, compiler-chosen persona name).
    barge_in: bool = True
    voice_gender: str = "female"
    bot_name: str = ""


class ApprovedFactsRequest(BaseModel):
    source_id: str = Field(..., min_length=1, max_length=120)
    approved_by: str = Field(..., min_length=1, max_length=200)
    facts: List[str] = Field(..., min_length=1, max_length=100)


class CampaignValidationError(ValueError):
    def __init__(self, validation: Dict[str, Any]):
        self.validation = validation
        super().__init__(
            "Compiled campaign validation failed: "
            + "; ".join(validation.get("errors") or [])
        )


def verify_client_api_key(
    x_api_key: Optional[str] = Header(
        default=None,
        alias="X-API-Key",
    ),
) -> None:
    """
    Protect client-facing campaign APIs when an API key is configured.

    Local development can run without a key unless
    REQUIRE_CLIENT_API_KEY=true.
    """

    if not CLIENT_API_KEY:
        if REQUIRE_CLIENT_API_KEY:
            raise HTTPException(
                status_code=503,
                detail=(
                    "VOXA_CLIENT_API_KEY is not configured "
                    "on the campaign service."
                ),
            )
        return

    if (
        not x_api_key
        or not secrets.compare_digest(
            x_api_key,
            CLIENT_API_KEY,
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key.",
        )


# -------------------------------------------------------------------------
# FastAPI
# -------------------------------------------------------------------------

app = FastAPI(
    title="VOXA Dynamic Campaign Voice Bot"
)

from .dashboard import router as dashboard_router  # noqa: E402

app.include_router(dashboard_router)

# VOXA local Studio persistence and self-service audience/provider workflows.
# All new endpoints are localhost-only until tenant authentication is deployed.
from .studio_persistence import router as _studio_persistence_router
from .contact_management import router as _contact_management_router
from .provider_catalog import router as _provider_catalog_router
from .campaign_execution import router as _campaign_execution_router
app.include_router(_studio_persistence_router)
app.include_router(_contact_management_router)
app.include_router(_provider_catalog_router)
app.include_router(_campaign_execution_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/static",
    StaticFiles(
        directory=str(STATIC_DIR)
    ),
    name="static",
)


store = CampaignStore()
engine = DynamicCampaignEngine(store)

# The dashboard shows campaign IDs from call docs; the human-readable names
# live only in this store. Injected as a callable because dashboard.py
# cannot import app.main (circular: main imports its router above).
from . import dashboard as _dashboard_module  # noqa: E402


def _campaign_display_names() -> Dict[str, Dict[str, str]]:
    return {
        cid: {
            "name": str(getattr(c, "campaign_name", "") or ""),
            "status": str(getattr(c, "status", "") or ""),
            "audio": str(
                (getattr(c, "config", {}) or {}).get("audio_status") or ""
            ),
        }
        for cid, c in store.campaigns.items()
    }


_dashboard_module.campaign_name_provider = _campaign_display_names


_live_google_client_lock = threading.Lock()
_live_speech_client = None
# A POOL of V2 clients per location, used round-robin. One client means one
# gRPC HTTP/2 connection, and HTTP/2 caps concurrent streams per connection.
# On 2026-09-11 13:30-14:30 IST streaming sessions started outliving their
# utterances (Google slow to close after our half-close); at ~1 new session
# per second the lingerers stacked into the connection's stream ceiling, new
# sessions queued unable to consume audio, and their audio sat unheard until
# the 14:29 deploy replaced the process. Several connections turn that
# ceiling into headroom. Rollback: VOXA_STT_V2_CHANNEL_POOL=1.
STT_V2_CHANNEL_POOL = max(1, int(os.getenv("VOXA_STT_V2_CHANNEL_POOL", "4")))
_live_speech_v2_clients: Dict[str, List[Any]] = {}
_live_speech_v2_rr = 0
_live_tts_client = None


def get_live_speech_client():
    """Return one reusable Google Speech client per Cloud Run instance."""

    global _live_speech_client

    if speech is None:
        raise RuntimeError("google-cloud-speech is not installed")

    if _live_speech_client is None:
        with _live_google_client_lock:
            if _live_speech_client is None:
                _live_speech_client = speech.SpeechClient()
                logger.info("Created reusable Google STT client")

    return _live_speech_client


def get_live_speech_v2_client(location: str):
    """Return a reusable Speech V2 client, round-robin over a small pool.

    See the STT_V2_CHANNEL_POOL comment above for why this is a pool and
    not a singleton.
    """

    global _live_speech_v2_rr

    if speech_v2 is None or ClientOptions is None:
        raise RuntimeError("google-cloud-speech V2 is not installed")

    normalized_location = str(location or "global").strip() or "global"
    pool = _live_speech_v2_clients.get(normalized_location)
    if pool is None:
        with _live_google_client_lock:
            pool = _live_speech_v2_clients.get(normalized_location)
            if pool is None:
                options = (
                    ClientOptions(
                        api_endpoint=(
                            f"{normalized_location}-speech.googleapis.com"
                        )
                    )
                    if normalized_location != "global"
                    else None
                )
                pool = [
                    speech_v2.SpeechClient(client_options=options)
                    for _ in range(STT_V2_CHANNEL_POOL)
                ]
                _live_speech_v2_clients[normalized_location] = pool
                logger.info(
                    "Created Google STT V2 client pool location=%s size=%d",
                    normalized_location,
                    len(pool),
                )
    # A torn read under concurrency only skews rotation, never correctness.
    _live_speech_v2_rr += 1
    return pool[_live_speech_v2_rr % len(pool)]


def get_live_tts_client():
    """Return one reusable Google Text-to-Speech client per instance."""

    global _live_tts_client

    if texttospeech is None:
        raise RuntimeError("google-cloud-texttospeech is not installed")

    if _live_tts_client is None:
        with _live_google_client_lock:
            if _live_tts_client is None:
                _live_tts_client = texttospeech.TextToSpeechClient()
                logger.info("Created reusable Google TTS client")

    return _live_tts_client


@dataclass
class LiveCallState:
    """Runtime state for one FreeSWITCH WebSocket call."""

    call_id: str
    freeswitch_uuid: str
    campaign_id: str
    stream_token: str
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0
    websocket_connected: bool = False
    ended: bool = False
    ended_at: float = 0.0
    # When the media WebSocket closed without the controller calling /end.
    # FreeSWITCH kills the stream at hangup, so a closed stream whose /end
    # never arrives means the call is over and only our record is stale.
    stream_closed_at: float = 0.0
    last_event: str = "created"
    event_history: List[Dict[str, Any]] = field(default_factory=list)
    # Turn/barge counters mirrored to the shared state store for the
    # realtime dashboard (empty_stt, barge_confirmed, barge_rejected_*).
    stats: Dict[str, Any] = field(default_factory=dict)


live_calls: Dict[str, LiveCallState] = {}
live_calls_lock = threading.RLock()

# One lock per call prevents two STT/campaign/TTS turns from
# updating the same campaign session at the same time.
live_turn_locks: Dict[str, threading.Lock] = {}
live_turn_locks_guard = threading.RLock()

# An ended call is kept briefly so a late media or audio fetch still gets a
# clean "call has ended" instead of "call not found", then reaped.
LIVE_CALL_RETENTION_SECONDS = float(
    os.getenv("LIVE_CALL_RETENTION_SECONDS", "120")
)

# A call the controller never ended for us — the channel died, the stream
# dropped, the process was killed mid-call — otherwise stays in memory for the
# life of the container. Two sessions from one UAT batch were still resident at
# 51 and 18 minutes. Past this age a call is treated as abandoned and reaped.
# Rollback: LIVE_CALL_MAX_AGE_SECONDS=0 disables abandonment reaping.
LIVE_CALL_MAX_AGE_SECONDS = float(
    os.getenv("LIVE_CALL_MAX_AGE_SECONDS", "1800")
)


# Sweeper bounds, enforced even when no websocket audio ever arrives (the
# idle guard lives inside the media loop, so a call whose stream never flows
# is invisible to it). Values chosen from the 2026-09-02 batches: a genuine
# survey run is 60-180s; silent/voicemail sessions with zero caller turns
# have no business running past 3 minutes, and nothing past 8.
# 120, not 180: on the 2026-09-03 final validation batch 46 of 60 silent
# calls never even connected a media stream (voicemail/answering machines),
# so no in-loop guard can ever end them -- this sweeper is their only exit.
# A connected real caller is closed by the idle ladder at ~65s, far below
# this floor, so lowering it cannot cut off anyone genuine.
SILENT_CALL_MAX_SECONDS = float(
    os.getenv("VOXA_SILENT_CALL_MAX_SECONDS", "120")
)
ANY_CALL_MAX_SECONDS = float(
    os.getenv("VOXA_ANY_CALL_MAX_SECONDS", "480")
)
LIVE_SWEEP_INTERVAL_SECONDS = float(
    os.getenv("VOXA_LIVE_SWEEP_INTERVAL_SECONDS", "30")
)
# The 2026-09-03 validation batch showed the deployed VM controller often
# never calls /end: 26 of 157 calls sat "live" to the 480s cap although the
# citizen had hung up minutes earlier (goodbye spoken, stream closed). Two
# server-side backstops replace the missing report:
#  - a call whose media stream closed without /end is ended after this grace;
STREAM_CLOSED_END_SECONDS = float(
    os.getenv("VOXA_STREAM_CLOSED_END_SECONDS", "90")
)
#  - a call whose campaign session reached a terminal stage (goodbye sent)
#    has its socket closed by the server after this grace.
TERMINAL_CLOSE_GRACE_SECONDS = float(
    os.getenv("VOXA_TERMINAL_CLOSE_GRACE_SECONDS", "45")
)


def sweep_overrun_live_calls(now: Optional[float] = None) -> int:
    """Force-end calls that outlived their possible useful life.

    Marks them ended and mirrors the reason; the controller's later /end (or
    the reaper) finishes cleanup. This is the wall-clock backstop behind the
    idle guard, for calls where no media loop is running at all.
    """

    moment = time.time() if now is None else now
    overruns: List[tuple] = []
    with live_calls_lock:
        for call_id, state in live_calls.items():
            if state.ended:
                continue
            age = moment - state.created_at
            session = store.sessions.get(call_id)
            caller_turns = 0
            for turn in getattr(session, "transcript", None) or []:
                speaker = str(turn.get("speaker") or "").lower()
                if speaker in {"customer", "caller", "user"} and str(
                    turn.get("text") or ""
                ).strip():
                    caller_turns += 1
            reason = ""
            if ANY_CALL_MAX_SECONDS > 0 and age > ANY_CALL_MAX_SECONDS:
                reason = "swept_max_age"
            elif (
                STREAM_CLOSED_END_SECONDS > 0
                and state.stream_closed_at
                and moment - state.stream_closed_at
                > STREAM_CLOSED_END_SECONDS
            ):
                # FreeSWITCH closes the media stream at hangup; a closed
                # stream with no /end means only OUR record is still alive.
                reason = "swept_stream_closed"
            elif (
                SILENT_CALL_MAX_SECONDS > 0
                and caller_turns == 0
                and age > SILENT_CALL_MAX_SECONDS
            ):
                reason = "swept_silent"
            if reason:
                state.ended = True
                state.ended_at = moment
                state.last_event = reason
                overruns.append((call_id, reason, age))

    for call_id, reason, age in overruns:
        logger.warning(
            "LIVE_CALL_SWEPT call_id=%s reason=%s age_s=%.1f",
            call_id,
            reason,
            age,
        )
        mirror_live_call(call_id, reason)
    return len(overruns)


async def live_call_sweeper() -> None:
    while True:
        await asyncio.sleep(LIVE_SWEEP_INTERVAL_SECONDS)
        try:
            await asyncio.to_thread(sweep_overrun_live_calls)
            await asyncio.to_thread(reap_finished_live_calls)
        except Exception:
            logger.exception("live call sweep failed")


def reap_finished_live_calls(now: Optional[float] = None) -> int:
    """Drop calls that ended or were abandoned, and their per-call state.

    `end_live_call` marked calls ended but never removed them, so `live_calls`,
    `store.sessions` and `live_turn_locks` grew for the life of the container.
    That inflated `live_call_count` — the dashboard read 175 during a 7-call
    test — and it also held whole campaign sessions in memory on a service
    pinned to one instance.
    """

    moment = time.time() if now is None else now
    expired: List[str] = []

    with live_calls_lock:
        for call_id, state in live_calls.items():
            if state.ended:
                if moment - (state.ended_at or state.created_at) >= (
                    LIVE_CALL_RETENTION_SECONDS
                ):
                    expired.append(call_id)
            elif (
                LIVE_CALL_MAX_AGE_SECONDS > 0
                and moment - state.created_at >= LIVE_CALL_MAX_AGE_SECONDS
            ):
                expired.append(call_id)

        for call_id in expired:
            live_calls.pop(call_id, None)

    for call_id in expired:
        store.sessions.pop(call_id, None)
        cost_meter.pop(call_id)
        with live_turn_locks_guard:
            live_turn_locks.pop(call_id, None)

    if expired:
        logger.info(
            "LIVE_CALL_REAPED count=%s remaining=%s",
            len(expired),
            len(live_calls),
        )

    return len(expired)


# Mirror labels that are this instance's GUESS that the call is over, not a
# controller-reported fact. Under multi-instance the controller's POST /end
# usually lands on a different instance than the media loop: that instance
# records the authoritative "ended:<cause>" with the telephony duration,
# while the media instance later fires its own backstop and, before this
# guard existed, overwrote the truth with swept_* and a duration inflated by
# the sweep delay (2026-09-03: every silent call read ~90s long).
_LOCAL_END_GUESS_EVENTS = {
    "stream_disconnected",
    "swept_stream_closed",
    "swept_silent",
    "swept_max_age",
    "idle_force_close",
    "terminal_force_close",
}


def mirror_live_call(call_id: str, event: str = "") -> None:
    """Mirror one call's state to the shared store for the dashboard.

    Fire-and-forget: state_store.enqueue_put hands the write to a
    background thread, so this never blocks the audio/turn path, and any
    failure is swallowed -- mirroring is telemetry, not call logic.
    """

    try:
        state = live_calls.get(call_id)
        if state is None:
            return
        label = event or state.last_event
        if label in _LOCAL_END_GUESS_EVENTS:
            # Never downgrade a controller-reported end. One synchronous
            # read only on these rare end-guess mirrors, never on the
            # per-turn hot path.
            try:
                shared = state_store.get_state_store()
                existing = (
                    shared.get("live_calls", call_id) if shared else None
                )
                if existing and str(
                    existing.get("last_event") or ""
                ).startswith("ended"):
                    return
            except Exception:
                pass
        session = store.sessions.get(call_id)
        variables = dict(getattr(session, "variables", {}) or {})
        now = time.time()
        doc = {
            "call_id": call_id,
            "campaign_id": state.campaign_id,
            "customer_id": str(getattr(session, "customer_id", "") or ""),
            "customer_name": str(variables.get("customer_name", "") or ""),
            "language": str(
                getattr(session, "preferred_language", "") or ""
            ),
            "stage": str(getattr(session, "stage", "") or ""),
            "turn_no": int(getattr(session, "turn_no", 0) or 0),
            "answers": dict(getattr(session, "answers", {}) or {}),
            # 40 truncated the greeting off long calls, and system lines
            # (idle/empty-STT reprompts, fillers) now take turns too, so the
            # client-facing transcript needs the deeper window.
            "transcript": list(
                getattr(session, "transcript", []) or []
            )[-150:],
            "last_event": event or state.last_event,
            "started_at": state.created_at,
            "ended": bool(state.ended),
            "ended_at": state.ended_at or None,
            "duration_s": round(
                (state.ended_at or now) - state.created_at, 1
            ),
            "stats": dict(state.stats),
            "cost": cost_meter.snapshot(
                call_id,
                duration_s=(state.ended_at or now) - state.created_at,
            ),
            "updated_at": now,
            "revision": os.getenv("K_REVISION", ""),
        }
        state_store.enqueue_put("live_calls", call_id, doc)
        if session is not None:
            # Keep the adoptable session copy fresh to within one event so
            # another instance can take over mid-call (see multi-instance
            # support below).
            state_store.enqueue_put("sessions", call_id, asdict(session))
    except Exception:
        logger.debug(
            "mirror_live_call failed for %s", call_id, exc_info=True
        )


def get_live_turn_lock(
    call_id: str,
) -> threading.Lock:
    with live_turn_locks_guard:
        lock = live_turn_locks.get(call_id)

        if lock is None:
            lock = threading.Lock()
            live_turn_locks[call_id] = lock

        return lock


# -------------------------------------------------------------------------
# Multi-instance live-call support
#
# Call state was purely in-memory, which pinned the service to one Cloud Run
# instance (max ~250 concurrent calls). Three pieces remove that pin:
#   1. Stream tokens are HMAC-signed and self-authenticating, so any
#      instance can validate a WebSocket connect without shared memory.
#   2. Call sessions are persisted to the shared state store at start and
#      after every mirrored event, so the instance that receives the
#      WebSocket (or the end-call) can adopt the call.
#   3. validate_live_token / end_live_call rebuild LiveCallState on demand.
# The greeting audio is delivered inline in the /start response, so no
# cross-instance audio fetch exists.
# -------------------------------------------------------------------------

_SESSION_FIELD_NAMES = {f.name for f in dataclass_fields(CallSession)}


def _stream_token_secret() -> str:
    return (
        os.getenv("VOXA_STREAM_TOKEN_SECRET", "").strip()
        or os.getenv("VOXA_CLIENT_API_KEY", "").strip()
    )


def make_stream_token(call_id: str, expires_at: float) -> str:
    secret = _stream_token_secret()
    if not secret:
        # Legacy single-instance mode: random token matched from memory.
        return secrets.token_urlsafe(32)
    expiry = int(expires_at)
    payload = f"{call_id}.{expiry}".encode("utf-8")
    signature = hmac.new(
        secret.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()[:40]
    return f"v2.{expiry}.{signature}"


def _parse_stream_token(call_id: str, token: str) -> float:
    """Return the token's expiry when the signature verifies, else 0."""

    secret = _stream_token_secret()
    parts = str(token or "").split(".")
    if not secret or len(parts) != 3 or parts[0] != "v2":
        return 0.0
    try:
        expiry = int(parts[1])
    except ValueError:
        return 0.0
    payload = f"{call_id}.{expiry}".encode("utf-8")
    expected = hmac.new(
        secret.encode("utf-8"), payload, hashlib.sha256
    ).hexdigest()[:40]
    if not secrets.compare_digest(parts[2], expected):
        return 0.0
    return float(expiry)


def persist_live_session(call_id: str) -> None:
    """Fire-and-forget session mirror so other instances can adopt."""

    try:
        session = store.sessions.get(call_id)
        if session is None:
            return
        state_store.enqueue_put("sessions", call_id, asdict(session))
    except Exception:
        logger.debug(
            "persist_live_session failed for %s", call_id, exc_info=True
        )


def restore_live_session(call_id: str) -> bool:
    """Load a session persisted by another instance into local memory."""

    try:
        backend = state_store.get_state_store()
        if backend is None:
            return False
        doc = backend.get("sessions", call_id)
        if not isinstance(doc, dict) or not doc.get("call_id"):
            return False
        data = {
            key: value
            for key, value in doc.items()
            if key in _SESSION_FIELD_NAMES
        }
        store.sessions[call_id] = CallSession(**data)
        return True
    except Exception:
        logger.warning(
            "restore_live_session failed for %s", call_id, exc_info=True
        )
        return False


def adopt_live_call(call_id: str, token: str, expiry: float) -> LiveCallState:
    """Build local LiveCallState for a call started on another instance."""

    session = store.sessions[call_id]
    state = LiveCallState(
        call_id=call_id,
        freeswitch_uuid="",
        campaign_id=session.campaign_id,
        stream_token=token,
        expires_at=expiry,
    )
    state.last_event = "adopted_from_store"
    with live_calls_lock:
        state = live_calls.setdefault(call_id, state)
    get_live_turn_lock(call_id)
    logger.info(
        "LIVE_CALL_ADOPTED call_id=%s campaign=%s instance=%s",
        call_id,
        session.campaign_id,
        os.getenv("K_REVISION", "local"),
    )
    return state


# -------------------------------------------------------------------------
# General helpers
# -------------------------------------------------------------------------

def normalize_script_text(
    text: str,
) -> str:
    """
    Normalize campaign content only for duplicate comparison.

    The original campaign text is still preserved.
    """

    return re.sub(
        r"\s+",
        " ",
        str(text or "").strip(),
    )


def normalize_campaign_name(
    name: str,
) -> str:
    return re.sub(
        r"\s+",
        " ",
        str(name or "").strip().lower(),
    )


def safe_filename(
    value: str,
    fallback: str = "campaign",
) -> str:
    value = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        str(value or "").strip(),
    )

    return (
        value.strip("_-")[:100]
        or fallback
    )


def find_campaign_by_name(
    campaign_name: str,
) -> Optional[Campaign]:
    wanted_name = normalize_campaign_name(
        campaign_name
    )

    for campaign in store.campaigns.values():
        if (
            normalize_campaign_name(
                campaign.campaign_name
            )
            == wanted_name
        ):
            return campaign

    return None


def find_reusable_campaign(
    campaign_id: str,
    campaign_name: str,
    campaign_script: str,
) -> Optional[Campaign]:
    """
    Reuse a campaign only when the campaign content is unchanged.

    Matching rules:
    1. Same campaign ID and same script
    2. Same campaign name and same script
    """

    normalized_script = normalize_script_text(
        campaign_script
    )

    existing_by_id = store.campaigns.get(
        campaign_id
    )

    if (
        existing_by_id
        and normalize_script_text(
            existing_by_id.raw_script
        )
        == normalized_script
    ):
        return existing_by_id

    existing_by_name = find_campaign_by_name(
        campaign_name
    )

    if (
        existing_by_name
        and normalize_script_text(
            existing_by_name.raw_script
        )
        == normalized_script
    ):
        return existing_by_name

    return None


def upsert_or_reuse_campaign(
    campaign_id: str,
    campaign_name: str,
    campaign_script: str,
    *,
    status: Optional[str] = None,
    default_language: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> Tuple[Campaign, bool]:
    """
    Reuse the compiled flow when the campaign has not changed.

    A new or changed campaign is passed to the campaign compiler.
    """

    reusable = find_reusable_campaign(
        campaign_id=campaign_id,
        campaign_name=campaign_name,
        campaign_script=campaign_script,
    )

    if (reusable and reusable.config.get("compiled_by") == "deterministic_fallback"
            and (reusable.config.get("fallback_revision") != 2 or gemini_backend_ready())):
        reusable = None
    if reusable and default_language and reusable.config.get("default_language") != default_language:
        reusable = None
    if reusable is not None:
        if status:
            reusable.status = status.upper()
            reusable.config[
                "status"
            ] = reusable.status

        if source_filename:
            reusable.source_filename = (
                source_filename
            )

        reusable.config[
            "reused_existing_flow"
        ] = True

        return reusable, True

    campaign = store.upsert_campaign(
        campaign_id=campaign_id,
        campaign_name=campaign_name,
        campaign_script=campaign_script,
        default_language=default_language,
        status=status,
        source_filename=source_filename,
    )

    campaign.config[
        "reused_existing_flow"
    ] = False

    return campaign, False


def campaign_response(
    campaign: Campaign,
    *,
    reused: bool = False,
    include_raw_script: bool = False,
) -> Dict[str, Any]:
    response: Dict[str, Any] = {
        "campaign_id": campaign.campaign_id,
        "campaign_name": campaign.campaign_name,
        "status": campaign.status,
        "audio_status": campaign.config.get(
            "audio_status",
            "disabled",
        ),
        "audio_object_count": campaign.config.get(
            "audio_object_count",
            0,
        ),
        "source_filename": campaign.source_filename,
        "campaign_type": campaign.config.get(
            "campaign_type",
            "generic",
        ),
        "objective": campaign.config.get(
            "objective",
            "",
        ),
        "default_language": campaign.config.get(
            "default_language",
            "en-IN",
        ),
        "supported_languages": campaign.config.get(
            "supported_languages",
            [],
        ),
        "compiled_by": campaign.config.get(
            "compiled_by",
            "unknown",
        ),
        "reused_existing_flow": bool(
            campaign.config.get(
                "reused_existing_flow",
                reused,
            )
        ),
        "review_warnings": campaign.config.get(
            "review_warnings",
            [],
        ),
        "stages": list(
            (
                campaign.config.get(
                    "stages"
                )
                or {}
            ).keys()
        ),
        "stage_count": len(
            campaign.config.get(
                "stages"
            )
            or {}
        ),
        "faq_count": len(
            campaign.config.get(
                "faq"
            )
            or {}
        ),
        "local_intent_count": len(
            campaign.config.get(
                "local_intents"
            )
            or {}
        ),
        "customer_variables": campaign.config.get(
            "customer_variables",
            {},
        ),
        "version": int(
            campaign.config.get(
                "version",
                1,
            )
            or 1
        ),
        "source_checksum": campaign.config.get(
            "source_checksum",
            "",
        ),
        "client_id": campaign.config.get(
            "client_id",
        ),
        "validation": validate_compiled_campaign(
            campaign.config
        ),
        "config": campaign.config,
        "created_at": campaign.created_at,
        "updated_at": campaign.updated_at,
    }

    if include_raw_script:
        response[
            "raw_script"
        ] = campaign.raw_script

    return response


# -------------------------------------------------------------------------
# Campaign persistence and validation
# -------------------------------------------------------------------------

def campaign_checksum(
    campaign_script: str,
) -> str:
    normalized = normalize_script_text(
        campaign_script
    ).encode("utf-8")

    return hashlib.sha256(
        normalized
    ).hexdigest()


def campaign_record_path(
    campaign_id: str,
) -> Path:
    return (
        COMPILED_CAMPAIGN_DIR
        / (
            safe_filename(
                campaign_id
            ).upper()
            + ".yaml"
        )
    )


def campaign_source_path(
    campaign_id: str,
) -> Path:
    campaign_folder = (
        UPLOADED_SCRIPT_DIR
        / safe_filename(
            campaign_id
        ).upper()
    )

    campaign_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    return campaign_folder / "source.txt"


# The only variables a live call can actually fill. This must stay in step
# with the SIP header allowlist in
# vm-freeswitch/opt/voxa-bot/voxa_realtime_controller.py: the PM-KISAN dialer
# sent a real district_name, the controller dropped it because it was not on
# the allowlist, and the campaign silently fell back to a placeholder.
SIP_SUPPLIED_VARIABLES = {
    "customer_name",
    "customer_id",
    "campaign_name",
    "caller_number",
    "destination_number",
    "freeswitch_uuid",
    "language",
    # Now mapped in the controller. Without it the district question could
    # only be phrased "are you from your registered district?", which no
    # caller can answer, and the open free-text capture behind it recorded
    # whatever they said instead (24% junk on the 2026-09-02 burst).
    "district_name",
}

# Pronouns and articles that look like a value but read as filler when spoken.
PLACEHOLDER_FILLER_VALUES = {
    "आपके", "आपका", "आपकी", "अपने", "उनके", "इस", "उस", "यह", "वह",
    "your", "yours", "the", "this", "that", "a", "an", "their", "his", "her",
    "-", "na", "n/a", "none", "null", "tbd", "xxx",
}

# Addressing the caller with a gendered honorific. The PM-KISAN callee list
# includes Gangadeyi, GUDDIDEVI and DASHARATH KUMARI, all of whom were
# greeted with "धन्यवाद सर।".
GENDERED_ADDRESS_TOKENS = {
    "सर", "साहब", "साहेब", "मैडम", "sir", "madam", "maam", "ma'am",
}

# A greeting longer than this leaves the caller waiting before their first
# turn. PM-KISAN shipped 46 Hindi words (~19 seconds); callers spent the batch
# asking "क्या है जी?" and "क्या पूछा?" before the bot finished.
#
# Characters matter as much as words, and the word budget alone is what let the
# next regression through: a 29-word Hindi greeting passed the 35-word gate
# while running 168 characters / ~12 seconds of speech, because Devanagari
# words are far longer spoken than English ones. 37% of connected calls on the
# 2026-09-02 burst died inside it.
#
# Two tiers: MAX blocks approval, TARGET only warns. A short address plus an
# identity question is ~12 words / ~75 chars in Hindi, so the target is the
# real goal and the max leaves room for a legitimately wordier language
# without failing a good campaign.
GREETING_MAX_WORDS = int(os.getenv("VOXA_GREETING_MAX_WORDS", "20"))
# 150, not 130: the shipped-and-corrected PM-KISAN greeting is 131 English
# characters and is acceptable, while the greeting that lost 37% of calls was
# 168 (hi-IN) / 152 (en-IN). The block tier only has to catch the latter; the
# 90-char target is what pulls the wording down to where it should be.
GREETING_MAX_CHARS = int(os.getenv("VOXA_GREETING_MAX_CHARS", "150"))
GREETING_TARGET_WORDS = int(os.getenv("VOXA_GREETING_TARGET_WORDS", "14"))
GREETING_TARGET_CHARS = int(os.getenv("VOXA_GREETING_TARGET_CHARS", "90"))

# Hard ceiling on simultaneously live calls per instance; /calls/start sheds
# with a 503 above it. 150 is what the 4-vCPU FreeSWITCH VM can carry with
# clean audio (the 2026-09-02 dialer blast proved ~200+ concurrent means
# silence for everyone). Raise together with the VM, not alone. 0 disables.
MAX_LIVE_CALLS = int(os.getenv("VOXA_MAX_LIVE_CALLS", "150"))

# The stage straight after the greeting is the other half of the opening: it
# carries the automated-call disclosure, so it needs more room than the
# greeting, but it is still spoken before the caller has answered anything.
# Shortening the greeting alone just moved the wall here -- 39 Hindi words /
# ~16s, and 27% of connected calls died in it, worse than the greeting it
# replaced. Budget = disclosure sentence + the stage's own question.
OPENING_STAGE_MAX_WORDS = int(os.getenv("VOXA_OPENING_MAX_WORDS", "28"))
OPENING_STAGE_MAX_CHARS = int(os.getenv("VOXA_OPENING_MAX_CHARS", "170"))

# Capture-slot names that hold the caller's own words rather than a flag. A
# stage storing one of these cannot be a yes/no question, because binary
# stages only ever record "affirm" or "negate".
#
# Matched as whole underscore-separated tokens, never as substrings: as a
# substring, "date" matches "received_sms_update" and wrongly demanded that
# a yes/no question about an SMS be reworded as an open one.
_PROSE_CAPTURE_TOKENS = frozenset({
    "suggestion", "suggestions", "feedback", "comment", "comments",
    "remark", "remarks", "reason", "detail", "details", "description",
    "issue", "problem", "opinion", "name", "district", "place",
    "location", "address", "time", "date", "amount", "other", "specify",
})

# Slot names shaped like a flag. "district_confirmed" holds a yes/no about a
# district, not a district, so the prose rule must not fire on it -- when it
# did, the generator dutifully turned "are you from Kurda district?" into an
# open question that recorded whatever the caller happened to say.
_BOOLEAN_CAPTURE_TOKENS = frozenset({
    "confirmed", "confirm", "confirmation", "received", "requested",
    "agreed", "consent", "eligible", "accepted", "aware", "satisfied",
    "is", "has", "was", "opt", "optin", "in", "flag", "status",
})


def capture_slot_holds_prose(capture_slot: str) -> bool:
    """Whether a capture slot stores the caller's words rather than a flag."""

    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+", str(capture_slot or "").lower())
        if token
    }
    if tokens & _BOOLEAN_CAPTURE_TOKENS:
        return False
    return bool(tokens & _PROSE_CAPTURE_TOKENS)

# "या" cannot use \b: its final character is the matra ा, which is not a word
# character, so \b never fires after it and the Hindi disjunction silently
# never matched. Bound on the Devanagari block instead, which also keeps "या"
# inside "क्या" and "गया" from counting.
DISJUNCTION_RE = re.compile(
    r"(?<![\u0900-\u097F])(?:या|अथवा)(?![\u0900-\u097F])"
    r"|\bor\b"
)

# Where a survey sends a caller whose premise does not hold. Injected by
# _normalize_campaign_config for survey campaigns; keep the name in step.
PRECONDITION_STAGE = "precondition_not_met"

# "This is an automated call" is a disclosure, not flavour text. Moving it out
# of the greeting is required (rule 17A); dropping it is a compliance failure.
# The first regenerated PM-KISAN campaign compressed "an automated call from
# PM-KISAN, Ministry of Agriculture and Farmers Welfare" to "a call from
# PM-KISAN, Ministry of Agriculture" and lost the disclosure entirely.
AUTOMATED_DISCLOSURE_TERMS = (
    "automated",
    "auto-dialled",
    "auto-dialed",
    "pre-recorded",
    "prerecorded",
    "स्वचालित",
    "ऑटोमेटेड",
    "स्वचालित कॉल",
    "పూర్వ రికార్డ్",
    "ఆటోమేటెడ్",
    "தானியங்கி",
    "ಸ್ವಯಂಚಾಲಿತ",
)


def _mentions_automated_disclosure(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(term.lower() in lowered for term in AUTOMATED_DISCLOSURE_TERMS)


def _enumerated_option_count(text: str) -> int:
    """How many distinct options a question offers the caller.

    "आपने शिकायत कहाँ दर्ज कराई थी — पोर्टल पर, जन सेवा केंद्र में, या ज़िला
    अधिकारी के पास?" offers three. Used to catch multi-option questions that
    were compiled with a single answer bucket, which makes every option record
    the same captured value.
    """

    body = str(text or "")
    if "?" in body:
        body = body.split("?")[0]

    # A comma alone does not enumerate: "कृपया अपने ज़िले का नाम बताइए, ताकि
    # मैं रिकॉर्ड कर सकूँ" is one open question. Require an explicit
    # disjunction before treating the clauses as a menu.
    if not DISJUNCTION_RE.search(body):
        return 1

    # Where a lead-in is present, only the part after it lists the options.
    for lead in ("—", " - ", ":", "–"):
        if lead in body:
            body = body.split(lead, 1)[1]
            break

    parts = re.split(r",|;|" + DISJUNCTION_RE.pattern, body)
    return len([p for p in parts if p and len(p.strip()) >= 2])


def validate_compiled_campaign(
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate both flow structure and customer-facing dialogue.

    `errors` blocks approval. `depth_errors` also blocks approval but is kept
    apart so tightening a depth gate never disconnects live calls on campaigns
    that were approved under the older contract.
    """

    errors: List[str] = []
    depth_errors: List[str] = []
    warnings: List[str] = []

    compiled_by = str(
        config.get("compiled_by")
        or ""
    ).strip().lower()

    if compiled_by not in {
        "gemini",
        "structured_yaml",
    }:
        errors.append(
            "Campaign must be compiled by Gemini or supplied as "
            "reviewed structured YAML. "
            f"Received compiled_by='{compiled_by or 'missing'}'."
        )

    review_warnings = config.get(
        "review_warnings"
    ) or []

    if isinstance(review_warnings, str):
        review_warnings = [
            review_warnings
        ]

    if review_warnings:
        errors.append(
            "Campaign contains unresolved review warnings: "
            + "; ".join(
                str(item)
                for item in review_warnings
                if str(item).strip()
            )
        )

    stages = config.get("stages")

    if not isinstance(stages, dict) or not stages:
        errors.append(
            "Compiled campaign does not contain any stages."
        )
        stages = {}

    
    # Core stages required for outbound campaigns.
    required_stages = {
        "greeting",
        "not_interested",
        "stop_dnc",
        "wrong_person",
        "closing",
    }

    # Callback is optional, but if either callback
    # stage exists, both must be present.
    callback_enabled = (
        "callback_request" in stages
        or "callback_saved" in stages
    )

    if callback_enabled:
        required_stages.update({
            "callback_request",
            "callback_saved",
        })

    # Human transfer is optional, but must
    # have a complete flow when configured.
    transfer_enabled = (
        "transfer_confirmation" in stages
        or "transfer" in stages
    )

    if transfer_enabled:
        required_stages.update({
            "transfer_confirmation",
            "transfer",
        })


    missing_stages = sorted(
        required_stages
        - set(stages.keys())
    )

    if missing_stages:
        errors.append(
            "Required call-flow stages are missing: "
            + ", ".join(missing_stages)
        )

    campaign_type = str(
        config.get("campaign_type")
        or "generic"
    ).strip().lower()

    pitch_required = campaign_type in {
        "offer",
        "collection",
        "service",
        "generic",
    }

    if (
        pitch_required
        and "main_pitch" not in stages
    ):
        errors.append(
            "Campaign requires a main_pitch stage."
        )

    valid_stage_names = set(stages.keys())

    instruction_patterns = {
        "greet the customer": (
            r"\bgreet\s+(?:the\s+)?customer\b"
        ),
        "use customer_name": (
            r"\b(?:use|using)\s+customer_name\b"
        ),
        "introduce the purpose": (
            r"\bintroduce\s+(?:the\s+)?purpose\b"
        ),
        "explain approved information": (
            r"\bexplain\s+(?:the\s+)?approved\s+"
            r"(?:product|service|offer|campaign)"
        ),
        "conditional client instruction": (
            r"\bif\s+the\s+customer\b"
        ),
        "capture callback instruction": (
            r"\bcapture\s+(?:the\s+)?(?:preferred\s+)?"
            r"callback\b"
        ),
        "offer transfer instruction": (
            r"\boffer\s+to\s+connect\s+"
            r"(?:the\s+)?customer\b"
        ),
    }

    instruction_stages: List[str] = []
    bot_lines: List[str] = []
    placeholders = set()

    for stage_name, stage in stages.items():
        if not isinstance(stage, dict):
            errors.append(
                f"Stage '{stage_name}' must be an object."
            )
            continue

        bot_text = str(
            stage.get("bot") or ""
        ).strip()

        language_dialogue = stage.get("bot_by_language") or {}

        has_language_dialogue = (
            isinstance(language_dialogue, dict)
            and any(
                str(text or "").strip()
                for text in language_dialogue.values()
            )
        )

        if (
            not bot_text
            and not has_language_dialogue
            and not stage.get("end")
            and not stage.get("transfer")
            and stage.get("action") not in {"end_call", "transfer"}
        ):
            errors.append(
                f"Stage '{stage_name}' has no customer-facing "
                "bot text."
            )
        if isinstance(language_dialogue, dict):
            for language_text in language_dialogue.values():
                spoken_text = str(language_text or "").strip()

                if spoken_text and spoken_text not in bot_lines:
                    bot_lines.append(spoken_text)


        if bot_text:
            bot_lines.append(bot_text)

            lowered_bot_text = (
                bot_text.lower()
            )

            matched_instructions = [
                description
                for description, pattern
                in instruction_patterns.items()
                if re.search(
                    pattern,
                    lowered_bot_text,
                )
            ]

            if matched_instructions:
                instruction_stages.append(
                    stage_name
                )

                errors.append(
                    f"Stage '{stage_name}' contains internal "
                    "campaign instructions instead of dialogue: "
                    + ", ".join(
                        matched_instructions
                    )
                )

            placeholders.update(
                re.findall(
                    r"\{([A-Za-z_][A-Za-z0-9_]*)\}",
                    bot_text,
                )
            )

        next_stage = stage.get("next")

        if (
            next_stage
            and next_stage not in valid_stage_names
        ):
            errors.append(
                f"Stage '{stage_name}' points to missing "
                f"next stage '{next_stage}'."
            )

        routes = stage.get("routes") or {}

        if not isinstance(routes, dict):
            errors.append(
                f"Stage '{stage_name}' routes must be an object."
            )
            continue

        for intent_name, target in routes.items():
            if target not in valid_stage_names:
                errors.append(
                    f"Stage '{stage_name}' route "
                    f"'{intent_name}' points to missing "
                    f"stage '{target}'."
                )

        is_terminal = bool(
            stage.get("end")
            or stage.get("transfer")
            or stage.get("action") in {"end_call", "transfer"}
        )
        has_valid_exit = bool(
            next_stage in valid_stage_names
            or any(target in valid_stage_names for target in routes.values())
        )
        if not is_terminal and not has_valid_exit:
            errors.append(
                f"Stage '{stage_name}' is a non-terminal dead end. "
                "Add a valid next stage or route, or mark it as an "
                "end-call/transfer stage."
            )

    reachable_stages = set()
    pending_stages = ["greeting"] if "greeting" in valid_stage_names else []
    while pending_stages:
        stage_name = pending_stages.pop()
        if stage_name in reachable_stages:
            continue
        reachable_stages.add(stage_name)
        stage = stages.get(stage_name)
        if not isinstance(stage, dict):
            continue
        targets = [
            stage.get("next"),
            *(stage.get("routes") or {}).values(),
        ]
        pending_stages.extend(
            target
            for target in targets
            if target in valid_stage_names
            and target not in reachable_stages
        )

    if pitch_required and "main_pitch" not in reachable_stages:
        errors.append(
            "main_pitch must be reachable from the greeting stage."
        )

    if reachable_stages and not any(
        isinstance(stages.get(stage_name), dict)
        and (
            stages[stage_name].get("end")
            or stages[stage_name].get("transfer")
            or stages[stage_name].get("action") in {"end_call", "transfer"}
        )
        for stage_name in reachable_stages
    ):
        errors.append(
            "The greeting flow cannot reach an end-call or transfer stage."
        )

    
    main_pitch = stages.get("main_pitch") or {}

    if not isinstance(main_pitch, dict):
        main_pitch = {}

    # Read the default spoken pitch.
    main_pitch_text = str(
        main_pitch.get("bot") or ""
    ).strip()

    # Multilingual campaigns may store their spoken pitch
    # inside bot_by_language instead of bot.
    if not main_pitch_text:
        pitch_languages = main_pitch.get(
            "bot_by_language"
        ) or {}

        if isinstance(pitch_languages, dict):
            main_pitch_text = next(
                (
                    str(text).strip()
                    for text in pitch_languages.values()
                    if str(text or "").strip()
                ),
                ""
            )


    if pitch_required:
        pitch_stage_names = [
            name
            for name in stages
            if name == "main_pitch"
            or name.startswith(PITCH_SEGMENT_PREFIX)
        ]
        def pitch_stage_order(name: str) -> int:
            if name == "main_pitch":
                return 1
            try:
                return int(name.removeprefix(PITCH_SEGMENT_PREFIX))
            except ValueError:
                return 999

        pitch_stage_names.sort(key=pitch_stage_order)
        for pitch_stage_name in pitch_stage_names:
            pitch_stage = stages.get(pitch_stage_name) or {}
            dialogue = dict(
                pitch_stage.get("bot_by_language") or {}
            )
            dialogue.setdefault(
                "default",
                str(pitch_stage.get("bot") or ""),
            )
            for language, spoken_text in dialogue.items():
                word_count = len(str(spoken_text or "").split())
                if word_count > PITCH_STAGE_MAX_WORDS:
                    errors.append(
                        f"Stage '{pitch_stage_name}' {language} is "
                        f"{word_count} words. Pitch turns must stay at or "
                        f"below {PITCH_STAGE_MAX_WORDS} words and use an "
                        "interactive continuation stage."
                    )

        for index, pitch_stage_name in enumerate(
            pitch_stage_names[:-1]
        ):
            pitch_stage = stages.get(pitch_stage_name) or {}
            next_pitch = pitch_stage_names[index + 1]
            if (
                (pitch_stage.get("routes") or {}).get("affirm")
                != next_pitch
            ):
                errors.append(
                    f"Stage '{pitch_stage_name}' must route affirm to "
                    f"'{next_pitch}' so the caller controls pitch pacing."
                )

        if len(main_pitch_text) < 60:
            errors.append(
                "main_pitch.bot must contain a clear "
                "customer-facing explanation of the campaign."
            )

        lowered_pitch = (
            main_pitch_text.lower()
        )

        generic_pitch_fragments = {
            (
                "a representative can provide the approved "
                "product or service information"
            ),
            "i would like to explain this campaign",
            "the representative will explain the approved",
            "please contact a representative for details",
        }

        if any(
            fragment in lowered_pitch
            for fragment
            in generic_pitch_fragments
        ):
            errors.append(
                "main_pitch.bot is generic and does not "
                "explain actual campaign information."
            )

        business_rules = config.get(
            "business_rules"
        ) or []

        if not isinstance(
            business_rules,
            list,
        ):
            business_rules = []

        if not any(
            str(item).strip()
            for item in business_rules
        ):
            errors.append(
                "Campaign must contain approved business_rules "
                "with the facts the bot may speak."
            )

        factual_text = " ".join(
            str(item)
            for item in [
                *business_rules,
                *(
                    config.get(
                        "mandatory_statements"
                    )
                    or []
                ),
            ]
            # Same reason as the token check below: a number inside a stage
            # direction ("the bot waits 5 seconds") is not a fact the caller
            # is owed.
            if str(item).strip() and not describes_bot_behaviour(item)
        )

        factual_numbers = set(
            re.findall(
                r"(?<!\w)\d+(?:[.,]\d+)?",
                factual_text,
            )
        )

        # A number the bot speaks as a word states the fact just as well:
        # "the six-digit postal code" tells the caller exactly what "6-digit"
        # does, and reads better aloud. Counting only digits rejected a
        # campaign for the better wording.
        spoken_text = " ".join(bot_lines)
        spoken_numbers = set(
            re.findall(
                r"(?<!\w)\d+(?:[.,]\d+)?",
                spoken_text,
            )
        ) | spoken_number_words(spoken_text)

        missing_numbers = sorted(
            factual_numbers
            - spoken_numbers
        )

        if missing_numbers:
            errors.append(
                "Approved numeric campaign facts are not present "
                "in customer-facing dialogue: "
                + ", ".join(missing_numbers)
            )

        # Require material business-rule wording to be represented in the
        # spoken dialogue. Gemini is instructed to preserve these terms, so
        # this deterministic check prevents a polished but fact-free pitch
        # from being approved automatically.
        ignored_fact_words = {
            "a", "an", "and", "are", "as", "at", "be", "by",
            "for", "from", "has", "have", "in", "is", "it", "of",
            "on", "or", "that", "the", "this", "to", "with", "will",
        }

        # "cancel", "cancelled" and "cancelling" are one word, but exact
        # matching scores the bot's "I am cancelling your request" as zero
        # against a rule about the request being "cancelled" -- losing the
        # two words that carry the policy. Compare on stems so an inflection
        # cannot fail a fact the bot plainly states.
        def _fact_tokens(text: Any) -> set:
            words = set(
                re.findall(
                    r"[a-z0-9]+",
                    str(text or "").lower(),
                )
            ) - ignored_fact_words
            return {_word_stem(word) for word in words}

        spoken_fact_tokens = _fact_tokens(" ".join(bot_lines))

        def _fact_is_covered(tokens: set) -> bool:
            return len(tokens & spoken_fact_tokens) >= max(
                2,
                (len(tokens) + 1) // 2,
            )

        def _same_fact_restated(left: set, right: set) -> bool:
            """Whether two approved facts are one fact written twice.

            A campaign states the same thing in English and in Romanised
            Hindi, and the shared words are the content words -- product and
            document nouns survive transliteration because they are English
            loanwords to begin with.
            """

            smaller = min(len(left), len(right))
            # Below this, an overlap is coincidence rather than a restatement.
            if smaller < 3:
                return False
            return len(left & right) * 2 >= smaller

        # A Hinglish fact cannot be verified against Devanagari dialogue: the
        # token regex above matches [a-z0-9]+ and cannot see a single
        # Devanagari character. So its Romanised Hindi words raise the bar
        # while being unmatchable, and the fact fails however faithfully the
        # bot speaks it. INDO_GYSER_INSTALLATION's "Technician visit ke samay
        # kripya Bill aur Warranty Card zaroor dikhayein" needed 6 of its 11
        # tokens and matched 5 -- every content word it had -- because
        # aur/ke/kripya/samay/zaroor/dikhayein appear only as और/के/कृपया/
        # समय/ज़रूर/दिखाएं (2026-09-08, blocked the client's recompile).
        #
        # The English twin of that sentence is also an approved fact and is
        # covered, so requiring both independently asks the bot to say the
        # same thing twice. Group restatements and require the group once.
        # Mandatory statements join the pool because the compiler may put the
        # same sentence in either list.
        restatement_pool = [
            text
            for text in [
                *business_rules,
                *(config.get("mandatory_statements") or []),
            ]
            if str(text or "").strip()
            and not describes_bot_behaviour(text)
        ]

        uncovered_facts: List[str] = []

        for fact in business_rules:
            fact_text = str(
                fact or ""
            ).strip()

            # A rule that directs the bot is not a fact it can speak, so
            # demanding dialogue coverage for it can never be satisfied.
            if describes_bot_behaviour(fact_text):
                continue

            fact_tokens = _fact_tokens(fact_text)

            if len(fact_tokens) < 2:
                continue

            if _fact_is_covered(fact_tokens):
                continue

            # Not covered on its own wording. Covered anyway if the campaign
            # states the same fact elsewhere in words the bot does speak.
            restated_and_covered = False
            for other in restatement_pool:
                other_tokens = _fact_tokens(other)
                if other_tokens == fact_tokens:
                    continue
                if not _same_fact_restated(fact_tokens, other_tokens):
                    continue
                if _fact_is_covered(other_tokens):
                    restated_and_covered = True
                    break

            if not restated_and_covered:
                uncovered_facts.append(
                    fact_text[:180]
                )

        if uncovered_facts:
            errors.append(
                "Approved business facts are not sufficiently covered "
                "by customer-facing dialogue: "
                + " | ".join(
                    uncovered_facts
                )
            )

    customer_variables = config.get(
        "customer_variables"
    ) or {}

    if not isinstance(
        customer_variables,
        dict,
    ):
        errors.append(
            "customer_variables must be an object."
        )
        customer_variables = {}

    sip_variables = SIP_SUPPLIED_VARIABLES

    for placeholder in sorted(placeholders):
        # The filler-value check runs before the SIP-supplied skip on purpose.
        # A declared customer_variables value is the fallback spoken when the
        # header is absent on a call, so district_name="आपके" still reaches
        # callers as "are you from your district?" even now that district_name
        # is SIP-supplied. Skipping straight past it once district_name joined
        # the allowlist silently dropped this gate.
        declared_value = customer_variables.get(placeholder)
        if (
            placeholder in customer_variables
            and str(declared_value or "").strip()
            and str(declared_value).strip().lower()
            in PLACEHOLDER_FILLER_VALUES
        ):
            errors.append(
                f"Spoken placeholder '{{{placeholder}}}' is filled with "
                f"the filler value '{str(declared_value).strip()}'. This "
                "reads as a pronoun in the spoken line rather than a real "
                "value. Either supply a genuine fixed value, or rewrite the "
                "line as an open question that does not need the placeholder."
            )
            continue

        if placeholder in sip_variables:
            continue

        if placeholder not in customer_variables:
            errors.append(
                f"Spoken placeholder '{{{placeholder}}}' is not "
                "defined in customer_variables or supplied by "
                "the SIP headers."
            )
            continue

        value = customer_variables.get(
            placeholder
        )

        if value is None or not str(
            value
        ).strip():
            errors.append(
                f"Spoken placeholder '{{{placeholder}}}' has no "
                "fixed value and is not supplied by the current "
                "SIP-header mapping."
            )
            continue

        # A non-empty value was not enough. PM-KISAN shipped
        # district_name="आपके", so every caller was asked "are you from *your*
        # district?". A pronoun or article is a filler standing in for a
        # per-customer value the call cannot actually supply.
        if str(value).strip().lower() in PLACEHOLDER_FILLER_VALUES:
            errors.append(
                f"Spoken placeholder '{{{placeholder}}}' is filled with "
                f"the filler value '{str(value).strip()}'. This reads as a "
                "pronoun in the spoken line rather than a real value. Either "
                "supply a genuine fixed value, or rewrite the line as an open "
                "question that does not need the placeholder."
            )

    greeting = stages.get(
        "greeting"
    ) or {}

    greeting_text = str(
        greeting.get("bot")
        if isinstance(greeting, dict)
        else ""
    )

    if "{customer_name}" not in greeting_text:
        errors.append(
            "The greeting must contain the "
            "{customer_name} SIP placeholder."
        )

   
    # Callback validation - only when callback stages exist
    callback_enabled = (
        "callback_request" in stages
        or "callback_saved" in stages
    )

    if callback_enabled:
        callback_stage = stages.get("callback_request") or {}

        if callback_stage.get("action") != "capture_callback":
            errors.append(
                "callback_request must use "
                "action='capture_callback'."
            )

        if not callback_stage.get("capture"):
            errors.append(
                "callback_request must define a capture field."
            )

    # Transfer validation - only when transfer stages exist
    transfer_enabled = (
        "transfer_confirmation" in stages
        or "transfer" in stages
    )

    if transfer_enabled:
        transfer_confirmation = (
            stages.get("transfer_confirmation") or {}
        )

        transfer_routes = (
            transfer_confirmation.get("routes") or {}
        )

        if transfer_routes.get("affirm") != "transfer":
            errors.append(
                "transfer_confirmation affirm route must point "
                "to the transfer stage."
            )

        transfer_stage = stages.get("transfer") or {}

        if not (
            transfer_stage.get("transfer") is True
            or transfer_stage.get("action") == "transfer"
        ):
            errors.append(
                "transfer stage must use action='transfer' "
                "or transfer=true."
            )


    if not any(
        isinstance(stage, dict)
        and (
            stage.get("end") is True
            or stage.get("action") == "end_call"
        )
        for stage in stages.values()
    ):
        errors.append(
            "Campaign does not contain an end-call stage."
        )

    local_intents = config.get(
        "local_intents"
    ) or {}

    if not isinstance(
        local_intents,
        dict,
    ):
        errors.append(
            "local_intents must be an object."
        )
        local_intents = {}

    bilingual_validation = (
        validate_bilingual_config(
            config
        )
    )
    errors.extend(
        bilingual_validation.get(
            "errors",
            [],
        )
    )
    warnings.extend(
        bilingual_validation.get(
            "warnings",
            [],
        )
    )

    depth = compute_compile_depth(config)
    usable_local_intents = depth["usable_local_intents"]
    fact_coverage = analyze_fact_coverage(config)

    if (
        config.get("depth_contract_version")
        and campaign_type in {"survey", "grievance_feedback"}
    ):
        extracted_questions = [
            str(question).strip()
            for question in config.get("extracted_questions") or []
            if str(question).strip()
        ]
        # "Spoken" means the stage says something before it captures, as
        # opposed to a silent slot. A bilingual campaign says it from
        # bot_by_language and leaves `bot` empty, so requiring `bot` made
        # real capture stages invisible and the count came in low: the
        # client's Electricity_Department was rejected at 11:05 on
        # 2026-09-08 for "19 questions, 18 capture stages" when the stage
        # was there and did ask its question, in en-IN and te-IN.
        capture_stage_count = sum(
            1
            for stage in stages.values()
            if isinstance(stage, dict)
            and stage.get("capture")
            and stage_says_something(stage)
        )
        # Not len(extracted_questions): a bilingual brief lists every question
        # once per language and the copies never de-duplicate, so the raw line
        # count is a multiple of the real one. See distinct_question_count.
        question_count = distinct_question_count(extracted_questions)
        if capture_stage_count < question_count:
            depth_errors.append(
                "Survey/grievance campaign requires one spoken capture "
                "stage per extracted question: "
                f"{question_count} questions, "
                f"{capture_stage_count} capture stages."
            )

    # Universal affirm/negate/callback routing no longer needs per-campaign
    # phrase banks in the YAML: it is matched at runtime from a single
    # application-layer vocabulary (see universal_route_phrases), so a stage
    # only needs the route target to exist.

    # A multi-option question compiled with one answer bucket records the same
    # captured value for every option. PM-KISAN shipped three such stages; the
    # worst put "आसान थी" (easy) and "कठिन थी" (difficult) in one bucket named
    # "affirm", so the survey's central question stored the same answer for
    # opposite replies. The captured data is indistinguishable from real
    # responses, which is why this blocks rather than warns.
    for stage_name, stage in stages.items():
        if not isinstance(stage, dict) or not stage.get("capture"):
            continue

        # A callback time is free text by design, not a menu.
        if stage.get("action") == "capture_callback":
            continue

        # Neither is an open question, for the same reason: the caller's own
        # words are what gets stored, so there are no buckets for opposite
        # answers to collapse into. The harm this gate exists to stop is a
        # *menu* compiled with one bucket.
        #
        # Needed because the option count reads any "or" as a menu, and an
        # open question can easily contain one: the client's 2026-09-08
        # brief asked "How frequent or severe are the power cuts in your
        # area normally?" and "Do you have any additional suggestions or
        # feedback ...?", where "or" joins two adjectives and two nouns
        # rather than offering a choice. Both were rejected as menus with
        # no buckets, and neither could be given buckets, because neither
        # has options to name.
        if str(stage.get("answer_type") or "").strip().lower() == "open":
            continue

        option_counts = [
            _enumerated_option_count(text)
            for text in (stage.get("bot_by_language") or {}).values()
        ] or [_enumerated_option_count(stage.get("bot"))]
        options = max(option_counts) if option_counts else 0

        choice_keys = [
            key for key in (stage.get("choices") or {})
            if str(key) not in {"callback", "transfer_request"}
        ]

        if options >= 2 and len(choice_keys) < 2:
            depth_errors.append(
                f"Stage '{stage_name}' asks the caller to pick between "
                f"{options} options but defines "
                f"{len(choice_keys)} answer bucket(s) "
                f"({choice_keys or 'none'}). Every option would capture the "
                "same value. Give each option its own named bucket, for "
                "example 'portal'/'csc'/'district_officer' or "
                "'easy'/'difficult'."
            )

        # A bucket named for a yes/no route on a question that is not yes/no.
        if options >= 2 and set(choice_keys) & {"affirm", "negate"}:
            depth_errors.append(
                f"Stage '{stage_name}' offers {options} options but buckets "
                "them under the yes/no intent "
                f"{sorted(set(choice_keys) & {'affirm', 'negate'})}. Name the "
                "buckets after the answers themselves."
            )

    # A stage that waits for the caller must say where the answer goes.
    # Every gate below keys off is_capture_stage, which reads `action:
    # capture_answer` or a `capture` slot, so a stage declaring neither is
    # invisible to all of them -- the checks do not fail, they never run.
    # INDO_GYSER_INSTALLATION compiled nine stages as `action: listen` with
    # no capture slot and was APPROVED at depth 95 with a clean simulation
    # (2026-09-08). On the client's first call the bot asked for his name,
    # thanked him by it, and asked again: with nothing captured there is no
    # value to route on, so the stage repeats. Name, address, pincode, model
    # and quantity would all have been collected and discarded.
    # A route the engine cannot dispatch, or an action it has no branch for,
    # is dead config that reads as working. The non-terminal dead-end check
    # above only verifies that route targets name real stages, so
    # `routes: {default: collect_pincode}` satisfied it while being ignored
    # entirely at runtime.
    raw_local_intents = config.get("local_intents") or {}
    local_intent_names = (
        list(raw_local_intents)
        if isinstance(raw_local_intents, dict)
        else [
            (item or {}).get("intent")
            for item in raw_local_intents
            if isinstance(item, dict)
        ]
    )
    for stage_name, stage in stages.items():
        dead_action = dead_stage_action(stage)
        if dead_action:
            depth_errors.append(
                f"Stage '{stage_name}' declares action={dead_action!r}, which "
                "the engine has no branch for, so the stage never behaves as "
                "intended. Use one of "
                f"{sorted(VALID_STAGE_ACTIONS)}."
            )
        dead_keys = dead_route_keys(stage, local_intent_names)
        if not dead_keys:
            continue
        # Blocking only when stripping the dead keys leaves the stage with no
        # way out for an ordinary answer. GreenShield has run for weeks with
        # "confirm" alongside a working "affirm" to the same target: dead, but
        # harmless, and failing it would strand a campaign that works.
        if has_dispatchable_answer_route(stage, local_intent_names):
            warnings.append(
                f"Stage '{stage_name}' routes {dead_keys}, which the engine "
                "can never select: a route key must be a detected intent or "
                "one of the stage's own choice buckets. A working route "
                "covers the same answer, so these are dead entries that can "
                "be removed."
            )
        else:
            depth_errors.append(
                f"Stage '{stage_name}' routes {dead_keys}, which the engine "
                "can never select, and has no other route an ordinary answer "
                "can take. Whatever the caller says, the stage cannot be "
                "left, so it asks again. A route key must be a detected "
                "intent or one of the stage's own choice buckets."
            )

    for stage_name, stage in stages.items():
        if not collects_without_storing(stage):
            continue
        depth_errors.append(
            f"Stage '{stage_name}' waits for the caller to answer but "
            "declares no capture slot, so whatever they say is discarded and "
            "the stage asks again. Set action=capture_answer, capture to the "
            "field the answer belongs in, and answer_type to one of "
            f"{sorted(VALID_ANSWER_TYPES)}."
        )

    # A correction stage that cannot correct anything.
    #
    # INDO_GYSER_INSTALLATION: final_summary asks "have I captured your
    # details correctly?" and sends negate to correction_field, which asks
    # which detail to fix, files the reply in its own slot, and returns to
    # final_summary. No slot the caller named is ever re-collected, so the
    # summary is wrong in exactly the way it was, the caller says no again,
    # and the pair cycles until they hang up. 71 of 440 simulated callers
    # ended there on 2026-09-09, each after answering every question.
    #
    # The engine's cycle guard now releases them, but a released caller is a
    # lost correction: the fix belongs here, where the loop is authored. A
    # correction stage has to lead somewhere that collects again -- a menu of
    # the fields, or the capture stages themselves.
    for stage_name, stage in stages.items():
        if not is_capture_stage(stage):
            continue
        onward = str(stage.get("next") or "").strip()
        if not onward or onward not in stages:
            continue
        # Does the stage it returns to send callers straight back here?
        back_routes = (stages.get(onward) or {}).get("routes") or {}
        if not isinstance(back_routes, dict):
            continue
        if stage_name not in {str(v) for v in back_routes.values()}:
            continue
        # A two-stage cycle. It is only a trap when this stage offers no way
        # out of its own: no routes at all means the caller's reply can only
        # ever send them back round.
        own_routes = stage.get("routes") or {}
        if isinstance(own_routes, dict) and own_routes:
            continue
        depth_errors.append(
            f"Stage '{stage_name}' and '{onward}' form a loop with no way "
            f"out. '{onward}' sends the caller to '{stage_name}', which "
            f"records the reply in '{stage.get('capture')}' and returns to "
            f"'{onward}' without re-collecting anything, so the answer "
            f"'{onward}' asks about never changes and the caller is asked "
            "the same question until they hang up. Route this stage to the "
            "stages that collect the fields it is meant to correct, or drop "
            "it and send the caller to a callback instead."
        )

    # The runtime decides whether a bare "haan ji" may advance a stage by
    # reading answer_type, so every capture stage must carry a valid label.
    # Re-deriving the type from Hindi WH-words at runtime is what let the
    # ack guard silently skip on the 2026-08-29 batch.
    for stage_name, stage in stages.items():
        if not is_capture_stage(stage):
            continue
        if stage.get("action") == "capture_callback":
            continue

        answer_type = str(stage.get("answer_type") or "").strip().lower()
        if answer_type not in VALID_ANSWER_TYPES:
            depth_errors.append(
                f"Stage '{stage_name}' captures an answer but declares "
                f"answer_type={answer_type or 'nothing'!r}. Every capture "
                "stage must declare answer_type as one of "
                f"{sorted(VALID_ANSWER_TYPES)}."
            )
            continue

        stage_choice_keys = [
            key for key in (stage.get("choices") or {})
            if str(key) not in {"callback", "transfer_request"}
        ]

        if answer_type == "menu" and len(stage_choice_keys) < 2:
            depth_errors.append(
                f"Stage '{stage_name}' declares answer_type=menu but "
                f"defines {len(stage_choice_keys)} named choice bucket(s) "
                f"({stage_choice_keys or 'none'}). A menu needs one named "
                "bucket per option."
            )

        if answer_type == "binary":
            spoken_lines = [str(stage.get("bot") or "")] + [
                str(v or "")
                for v in (stage.get("bot_by_language") or {}).values()
            ]
            spoken_blob = " ".join(spoken_lines).lower()
            # Hindi forms a yes/no question by intonation, with no question
            # word at all -- "आपकी शिकायत का समाधान हुआ?" is polar, and the
            # only Devanagari signal below is a literal क्या, which such a
            # line does not carry. So absence of a recognized marker was
            # being read as proof the question is not yes/no, and a correct
            # bilingual stage got blocked.
            #
            # Reused rather than rewritten: _answer_type_signal already
            # classifies a line as binary or open evidence and returns ""
            # for exactly this neutral polar case. Blocking now needs
            # positive evidence the question is open (a wh-word or an open
            # imperative) and no line arguing the other way, instead of
            # merely failing to recognize it.
            line_signals = {
                engine_answer_type_signal(line)
                for line in spoken_lines
                if line.strip()
            }
            reads_as_open = (
                "open" in line_signals and "binary" not in line_signals
            )
            offers_yes_no = (not reads_as_open) or (
                any(tag in spoken_blob for tag in _BINARY_TAGS)
                or "क्या" in spoken_blob
                # Telugu forms a yes/no question with the interrogative -aa
                # clitic on the verb before the question mark (unDaa,
                # telusaa, vinnaaraa), not with a separate question word.
                or re.search(r"[\u0c00-\u0c7f]ా\s*[?？]", spoken_blob)
                or re.search(
                    r"(?:^|[.?!।]\s*)(do|did|does|have|has|is|are|was|were|"
                    r"would|can|could|will|shall)\b",
                    spoken_blob,
                )
            )
            if not offers_yes_no:
                depth_errors.append(
                    f"Stage '{stage_name}' declares answer_type=binary but "
                    "its wording never offers a yes/no question. Either "
                    "reword it as an explicit yes/no or label it "
                    "open/menu."
                )

            # A binary stage can only ever store "affirm" or "negate", so
            # attaching one to a slot meant to hold the caller's own words
            # silently throws the words away. PM-KISAN q6_suggestion shipped
            # as binary with capture=farmer_suggestion, so "क्या आपका कोई
            # सुझाव है?" could record that a suggestion exists but never what
            # it was -- the survey's one open question collected nothing.
            capture_slot = str(stage.get("capture") or "").lower()
            if capture_slot_holds_prose(capture_slot):
                depth_errors.append(
                    f"Stage '{stage_name}' declares answer_type=binary but "
                    f"captures '{capture_slot}', which holds the caller's "
                    "own words. A yes/no question cannot collect it. Ask it "
                    "as an open question (what / which / how) and label the "
                    "stage answer_type=open."
                )

    # Nobody should be addressed by a gendered honorific: the callee list is
    # mixed and the bot cannot know.
    for stage_name, stage in stages.items():
        if not isinstance(stage, dict):
            continue
        spoken = [stage.get("bot")] + list(
            (stage.get("bot_by_language") or {}).values()
        )
        for text in spoken:
            tokens = re.findall(r"[^\s,।!?.]+", str(text or ""))
            hit = sorted(
                {t for t in tokens if t.lower() in GENDERED_ADDRESS_TOKENS}
            )
            if hit:
                depth_errors.append(
                    f"Stage '{stage_name}' addresses the caller as "
                    f"{hit}. The callee list is mixed and the bot cannot know "
                    "the caller's gender; use a neutral form."
                )
                break

    # The caller should reach their first turn quickly.
    greeting_stage = stages.get("greeting") or {}
    if isinstance(greeting_stage, dict):
        greeting_lines = dict(greeting_stage.get("bot_by_language") or {})
        base_greeting = str(greeting_stage.get("bot") or "").strip()
        if base_greeting and "en-IN" not in greeting_lines:
            greeting_lines["en-IN"] = base_greeting
        for language, text in greeting_lines.items():
            line = str(text or "").strip()
            if not line:
                continue
            words = len(line.split())
            chars = len(line)
            move_it = (
                "Keep the greeting to a short address plus the identity "
                "question, and move who is calling, the organization, the "
                "automated-call disclosure, and the purpose into the stage "
                "after identity is confirmed."
            )
            if words > GREETING_MAX_WORDS or chars > GREETING_MAX_CHARS:
                depth_errors.append(
                    f"The {language} greeting is {words} words / {chars} "
                    f"characters (limit {GREETING_MAX_WORDS} words / "
                    f"{GREETING_MAX_CHARS} chars). {move_it}"
                )
            elif (
                words > GREETING_TARGET_WORDS
                or chars > GREETING_TARGET_CHARS
            ):
                warnings.append(
                    f"The {language} greeting is {words} words / {chars} "
                    f"characters, above the target of "
                    f"{GREETING_TARGET_WORDS} words / "
                    f"{GREETING_TARGET_CHARS} chars. {move_it}"
                )

    # A survey must be able to stop when its premise does not hold. A PM-KISAN
    # caller said five times that he had never filed a grievance and was still
    # walked through every question, with each refusal stored as an answer.
    if campaign_type in {"survey", "grievance_feedback"}:
        if PRECONDITION_STAGE not in stages:
            depth_errors.append(
                f"Survey campaign has no '{PRECONDITION_STAGE}' stage. A "
                "caller whose premise does not hold (for example, never "
                "filed the grievance being surveyed) has no way out and "
                "their refusals get captured as answers."
            )
        # The stage existing is not the guarantee -- _normalize_campaign_config
        # injects it when the model omits it, so the old check could pass on a
        # stage nothing reaches.
        else:
            reaching = [
                name
                for name, stage_def in stages.items()
                if isinstance(stage_def, dict)
                and PRECONDITION_STAGE in (
                    (stage_def.get("routes") or {}).values()
                )
            ]
            if not reaching:
                # A warning, not a blocker, for the same reason the branch
                # below is: handle_turn routes precondition_denied to this
                # stage from anywhere when the campaign has no route of its
                # own, falling back to closing/not_interested
                # (campaign_engine ~8674). So the caller is not "walked
                # through every question" -- the way out exists, it is just
                # the engine's rather than the campaign's, and what is
                # missing is the campaign's own phrase bank.
                #
                # Blocking was also self-inflicted: this stage is *injected*
                # by _normalize_campaign_config when the model omits it, so
                # the compiler added a stage and then failed the campaign
                # for not wiring the stage it had just added. It rejected
                # the client's Electricity_Department repeatedly on
                # 2026-09-08. That brief has no premise to deny either --
                # anyone with a connection can answer how many hours of
                # supply they get -- and the precondition_denied patterns
                # are anchored on शिकायत/complaint, so no phrase bank would
                # have fired regardless.
                warnings.append(
                    f"Nothing in the campaign routes to "
                    f"'{PRECONDITION_STAGE}'. The engine still reaches it "
                    "on precondition_denied, so a caller who rejects the "
                    "survey's premise does get out, but give the first "
                    "question that presumes the premise its own "
                    "did-not-apply bucket if the survey has one."
                )
            elif not any(
                str(
                    (stages.get(name) or {}).get("answer_type") or ""
                ).strip().lower() == "menu"
                for name in reaching
            ):
                # Blocking here would fail every existing survey on a
                # technicality: the runtime precondition_denied intent already
                # routes "I never filed one" to this stage from anywhere. What
                # is missing is the campaign's own named bucket, which is what
                # gives the denial a real phrase bank instead of only the
                # engine's generic one. PM-KISAN reached the exit solely from
                # the district confirmation -- q1_channel offered portal, csc,
                # district_officer and callback and no did-not-apply option
                # (audit 2026-09-07). A depth gap, so a warning.
                warnings.append(
                    f"'{PRECONDITION_STAGE}' is only reachable from "
                    f"{', '.join(sorted(reaching))}, none of which is a "
                    "multiple-choice question. Give the first question that "
                    "presumes the survey's premise its own did-not-apply "
                    "choice bucket (for example 'did_not_file') so that "
                    "denial has a campaign phrase bank rather than relying "
                    "on the engine's generic one."
                )

    # Advice, not a blocker: normalize_depth_content already drops these, so
    # by validation time nothing ungrounded remains to protect the caller
    # from. Blocking here would fail ordinary compiles over content that has
    # already been removed. Surfaced so the reviewer sees what the document
    # could not support, and so the advisory repair pass can try to author a
    # grounded replacement.
    for finding in analyze_local_intent_grounding(config):
        warnings.append(
            f"Local intent '{finding['intent']}' {finding['reason']}."
        )
    for dropped in config.get("dropped_ungrounded_intents") or []:
        warnings.append(
            f"Local intent '{dropped}' was dropped at compile: it cited no "
            "source in the client document and is not part of this campaign "
            "type's sanctioned intent bank. Add the supporting detail to the "
            "document if the bot should answer it."
        )

    if fact_coverage["required"]:
        for gap in fact_coverage["fact_gaps"]:
            depth_errors.append(
                "Fact-seeded local intent coverage failed for "
                f"'{gap['intent']}': {gap['reason']}."
            )

    # Objection/empathy rebuttals persuade but must not fabricate numbers,
    # prices, discounts, or percentages. Surface (not block) so a reviewer
    # verifies grounding without a false positive disconnecting a good campaign.
    for finding in ungrounded_conversational_numbers(config):
        warnings.append(
            "Conversational intent "
            f"'{finding['intent']}' states a value not found in the approved "
            f"source facts: {finding['invented_values']}. Confirm it is "
            "grounded or remove it."
        )
    if (
        config.get("depth_contract_version")
        and campaign_type not in {"survey", "grievance_feedback"}
        and depth["score"] < 80
    ):
        warnings.append(
            "Campaign compile depth quality target is 80/100; "
            f"received {depth['score']}/100. Review relevant intent coverage."
        )

    if (
        MIN_USABLE_LOCAL_INTENTS
        and usable_local_intents < MIN_USABLE_LOCAL_INTENTS
    ):
        depth_errors.append(
            "Campaign is too shallow: it has "
            f"{usable_local_intents} usable local intents "
            f"(each needs >=2 phrases and an answer), below the "
            f"required minimum of {MIN_USABLE_LOCAL_INTENTS}. "
            "Add grounded local intents or supply more source facts."
        )
    elif usable_local_intents < depth["local_intent_target"]:
        warnings.append(
            "Campaign depth is shallow: "
            f"{usable_local_intents} usable local intents vs a "
            f"recommended {depth['local_intent_target']} "
            f"(compile_depth_score={depth['score']}/100). The bot will "
            "fall back to the LLM more often, raising latency and cost."
        )

    # The stage right after the greeting is spoken before the caller has
    # answered anything, so it is budgeted too. Warn only: it legitimately
    # carries the disclosure and the right wording is a judgement call.
    opening_next = ""
    if isinstance(greeting_stage, dict):
        opening_next = str(greeting_stage.get("next") or "")
        if not opening_next:
            opening_next = str(
                (greeting_stage.get("routes") or {}).get("affirm") or ""
            )
    opening_stage = stages.get(opening_next) if opening_next else None
    if isinstance(opening_stage, dict):
        opening_lines = dict(opening_stage.get("bot_by_language") or {})
        base_opening = str(opening_stage.get("bot") or "").strip()
        if base_opening and "en-IN" not in opening_lines:
            opening_lines["en-IN"] = base_opening
        for language, text in opening_lines.items():
            line = str(text or "").strip()
            if not line:
                continue
            words = len(line.split())
            chars = len(line)
            if (
                words > OPENING_STAGE_MAX_WORDS
                or chars > OPENING_STAGE_MAX_CHARS
            ):
                warnings.append(
                    f"Stage '{opening_next}' follows the greeting and is "
                    f"{words} words / {chars} characters in {language} "
                    f"(budget {OPENING_STAGE_MAX_WORDS} words / "
                    f"{OPENING_STAGE_MAX_CHARS} chars). Keep it to the "
                    "disclosure sentence plus this stage's own question, and "
                    "cut any sentence explaining why you are calling or what "
                    "the survey covers. This is still the opening: the caller "
                    "has not answered anything yet and will hang up or talk "
                    "over it."
                )

    # A disclosure the source script makes must survive compilation. Rule 17A
    # moves it out of the greeting; the model is not free to drop it on the way.
    source_declares_automated = any(
        _mentions_automated_disclosure(str(config.get(field) or ""))
        for field in ("source_summary", "campaign_script", "source_text")
    ) or any(
        _mentions_automated_disclosure(str(rule))
        for rule in (config.get("business_rules") or [])
    )
    if source_declares_automated:
        spoken_anywhere = False
        for stage_def in stages.values():
            if not isinstance(stage_def, dict):
                continue
            lines = [str(stage_def.get("bot") or "")]
            lines += [
                str(v or "")
                for v in (stage_def.get("bot_by_language") or {}).values()
            ]
            if any(_mentions_automated_disclosure(line) for line in lines):
                spoken_anywhere = True
                break
        if not spoken_anywhere:
            warnings.append(
                "The source script discloses that this is an automated or "
                "pre-recorded call, but no stage the bot speaks says so. The "
                "disclosure may be moved out of the greeting, but it must "
                "still be spoken on every call - put it in the stage right "
                "after identity is confirmed."
            )

    # Shallow stage phrase banks push live turns onto the LLM. Warn (never
    # block) so a skipped/failed intent-deepening pass is visible at creation.
    shallow_choice_min = int(
        os.getenv("VOXA_CHOICE_PHRASES_WARN_MIN", "6")
    )
    for stage_name, stage_def in stages.items():
        if not isinstance(stage_def, dict):
            continue
        stage_choices = stage_def.get("choices")
        if not isinstance(stage_choices, dict):
            continue
        for route_name, route_def in stage_choices.items():
            if isinstance(route_def, dict):
                route_phrases = route_def.get("phrases") or []
            elif isinstance(route_def, (list, tuple)):
                route_phrases = list(route_def)
            else:
                route_phrases = [route_def] if route_def else []
            phrase_count = len(
                [p for p in route_phrases if str(p).strip()]
            )
            if 0 < phrase_count < shallow_choice_min:
                warnings.append(
                    f"Stage '{stage_name}' route '{route_name}' has only "
                    f"{phrase_count} phrases (recommend >="
                    f"{shallow_choice_min}); callers answering this "
                    "question will hit the LLM more often."
                )

    return {
        "validation_passed": not errors and not depth_errors,
        "errors": errors + depth_errors,
        "live_blocking_errors": errors,
        "depth_errors": depth_errors,
        "flow_sim_violations": [],
        "warnings": warnings,
        "compiled_by": compiled_by,
        "stage_count": len(stages),
        "local_intent_count": len(
            local_intents
        ),
        "compile_depth_score": depth["score"],
        "compile_depth": depth,
        "fact_coverage": fact_coverage,
        "fact_gaps": fact_coverage["fact_gaps"],
        "fact_questionnaire": fact_coverage["questionnaire"],
        "instruction_stages": sorted(
            set(instruction_stages)
        ),
        "required_placeholders": sorted(
            placeholders
        ),
        "main_pitch_preview": (
            main_pitch_text[:500]
        ),
    }


# Creation-time options the repair model never echoes back. Dropping them
# made a male-voice campaign speak female on 2026-09-03, because repair
# replaces the config wholesale.
_REPAIR_PRESERVED_KEYS = (
    "campaign_id",
    "campaign_name",
    "campaign_source",
    "source_type",
    "client_id",
    "default_language",
    "supported_languages",
    "customer_variables",
    "voice_options",
    "bot_identity",
    "source_checksum",
    "version",
    "reused_existing_flow",
)


def _advisory_repair_pass(
    campaign_id: str,
    campaign_name: str,
    source_text: str,
    config: Dict[str, Any],
    validation: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Ask the generator to act on advice, and keep the result only if better.

    Returns (improved_config, its_validation) or (None, validation) when the
    attempt did not strictly improve things. "Better" is decided here rather
    than trusted to the model: the result must still pass validation and must
    carry strictly fewer warnings. Anything else and the caller keeps what it
    had, so this can raise campaign quality but never lower it.
    """

    before = len(validation.get("warnings") or [])

    repaired = repair_compiled_campaign(
        campaign_id=campaign_id,
        campaign_name=campaign_name,
        source_text=source_text,
        current_config=config,
        validation_errors=[],
        repair_attempt=1,
        validation_warnings=validation.get("warnings"),
    )
    if not repaired:
        return None, validation

    repaired.update({
        key: config.get(key)
        for key in _REPAIR_PRESERVED_KEYS
        if config.get(key) is not None
    })
    repaired["status"] = "DRAFT"
    repaired["compiled_by"] = "gemini"
    repaired["compile_advisory_pass"] = True

    after_validation = validate_and_simulate_campaign(repaired, campaign_id)
    after = len(after_validation.get("warnings") or [])

    accepted = after_validation["validation_passed"] and after < before
    logger.info(
        "Campaign advisory pass: campaign_id=%s warnings_before=%s "
        "warnings_after=%s passed=%s accepted=%s",
        campaign_id,
        before,
        after,
        after_validation["validation_passed"],
        accepted,
    )
    if not accepted:
        return None, validation
    return repaired, after_validation


def repair_uncapturable_answer_types(config: Dict[str, Any]) -> int:
    """Relabel capture stages whose answer_type cannot hold their answer.

    Returns how many stages were relabelled.

    Two shapes, both of which throw the caller's answer away and both of
    which have exactly one correct repair, so neither is worth spending a
    client attempt on.

    A binary stage can only ever store "affirm" or "negate", so pointing one
    at a slot meant to hold what the caller said throws the words away --
    PM-KISAN could record THAT a farmer had a suggestion but never what it
    was. Validation blocks on it, and the instruction it gives is precisely
    "label the stage answer_type=open", which is a mechanical change with
    one correct outcome.

    So it is applied here instead of asking the model again. Generation is
    not deterministic: the client's Electricity_Department asks "Do you have
    any additional suggestions or feedback ...?", a yes/no-shaped question
    over a prose slot, which compiled as open on one attempt and binary on
    another. Rejecting the campaign for a fault that has a single known
    repair costs the client an attempt and changes nothing else.

    The stage keeps its routes: they are how it leaves. What changes is that
    the answer is now stored as spoken rather than flattened to a flag.
    """

    relabelled = 0
    for stage_name, stage in (config.get("stages") or {}).items():
        if not isinstance(stage, dict):
            continue
        if str(stage.get("answer_type") or "").strip().lower() != "binary":
            continue
        capture_slot = str(stage.get("capture") or "").lower()
        if not capture_slot or not capture_slot_holds_prose(capture_slot):
            continue
        stage["answer_type"] = "open"
        relabelled += 1
        logger.info(
            "UNCAPTURABLE_ANSWER_TYPE_REPAIRED stage=%s slot=%s reason=%s",
            stage_name,
            capture_slot,
            "prose_slot",
        )
    return relabelled


def validate_and_simulate_campaign(
    config: Dict[str, Any],
    campaign_id: str,
) -> Dict[str, Any]:
    """Static validation plus a set of simulated calls.

    Reading a campaign's YAML cannot show what it does across turns. Every
    defect the client MD hit on 2026-09-04 -- a re-ask that asked nothing,
    two ignored requests to hang up, "अंडे" recorded as a survey answer --
    passed static validation and was found by a person on a phone instead.

    Kept out of `validate_compiled_campaign` on purpose: that runs on every
    live call start, and playing eight conversations there would add latency
    to each one. This is compile-time only.
    """

    repair_uncapturable_answer_types(config)

    validation = validate_compiled_campaign(config)

    violations, conversations = flow_sim.simulate_campaign(
        config, campaign_id
    )

    logger.info(
        "FLOW_SIM campaign_id=%s calls=%d violations=%d",
        campaign_id,
        len(conversations),
        len(violations),
    )

    if violations:
        for violation in violations:
            logger.warning(
                "FLOW_SIM_VIOLATION campaign_id=%s %s",
                campaign_id,
                violation,
            )
        validation["depth_errors"] = (
            list(validation["depth_errors"]) + violations
        )
        validation["errors"] = list(validation["errors"]) + violations
        validation["validation_passed"] = False

    validation["flow_sim_violations"] = violations
    validation["flow_sim_calls"] = len(conversations)
    return validation


def persist_campaign(
    campaign: Campaign,
) -> str:
    """
    Save the source and compiled YAML to the local cache and, when configured,
    to Google Cloud Storage.

    Cloud Storage keeps immutable versioned objects plus a latest.yaml pointer.
    The local files are only an instance cache used by the running process.
    """

    version = int(
        campaign.config.get(
            "version",
            1,
        )
        or 1
    )

    source_path = campaign_source_path(
        campaign.campaign_id
    )
    source_path.write_text(
        campaign.raw_script,
        encoding="utf-8",
    )

    storage_refs = campaign_storage.references(
        campaign.campaign_id,
        version,
    )
    campaign.config["storage"] = storage_refs

    path = campaign_record_path(
        campaign.campaign_id
    )
    temp_path = path.with_suffix(
        ".tmp"
    )

    record = {
        "campaign_id": campaign.campaign_id,
        "campaign_name": campaign.campaign_name,
        "status": campaign.status,
        "source_filename": campaign.source_filename,
        "source_path": str(source_path),
        "source_object": storage_refs.get(
            "source_object"
        ),
        "source_checksum": campaign.config.get(
            "source_checksum"
        )
        or campaign_checksum(
            campaign.raw_script
        ),
        "version": version,
        "client_id": campaign.config.get(
            "client_id"
        ),
        "created_at": campaign.created_at,
        "updated_at": campaign.updated_at,
        "storage": storage_refs,
        "config": campaign.config,
    }

    yaml_text = yaml.safe_dump(
        record,
        allow_unicode=True,
        sort_keys=False,
    )

    temp_path.write_text(
        yaml_text,
        encoding="utf-8",
    )
    temp_path.replace(path)

    try:
        campaign_storage.save_campaign(
            campaign_id=campaign.campaign_id,
            version=version,
            yaml_text=yaml_text,
            source_text=campaign.raw_script,
        )
    except Exception as exc:
        if REQUIRE_CLOUD_STORAGE:
            raise RuntimeError(
                "Could not persist campaign to Cloud Storage."
            ) from exc

        logger.warning(
            "Cloud campaign persistence failed; local cache retained: %r",
            exc,
        )

    return (
        storage_refs.get(
            "compiled_latest_uri"
        )
        or str(path)
    )

def restore_compiled_campaign(
    path: Path,
) -> Campaign:
    record = (
        yaml.safe_load(
            path.read_text(
                encoding="utf-8"
            )
        )
        or {}
    )

    if not isinstance(
        record,
        dict,
    ):
        raise ValueError(
            f"Invalid campaign record: {path.name}"
        )

    config = record.get(
        "config"
    )

    if not isinstance(
        config,
        dict,
    ):
        raise ValueError(
            f"Invalid campaign config: {path.name}"
        )

    source_path_value = str(
        record.get(
            "source_path"
        )
        or ""
    ).strip()

    source_text = ""

    if source_path_value:
        source_path = Path(
            source_path_value
        )

        if source_path.exists():
            source_text = source_path.read_text(
                encoding="utf-8"
            )

    if not source_text:
        source_object = str(
            record.get("source_object")
            or (
                record.get("storage")
                or {}
            ).get("source_object")
            or ""
        ).strip()

        try:
            source_text = (
                campaign_storage.download_text(
                    source_object
                )
                or ""
            )
        except Exception as exc:
            logger.warning(
                "Could not restore source text from Cloud Storage: %r",
                exc,
            )

    if not source_text:
        source_text = yaml.safe_dump(
            config,
            allow_unicode=True,
            sort_keys=False,
        )

    campaign = store.upsert_campaign(
        campaign_id=str(
            record["campaign_id"]
        ),
        campaign_name=str(
            record["campaign_name"]
        ),
        # Structured YAML prevents the compiler from running again.
        campaign_script=yaml.safe_dump(
            config,
            allow_unicode=True,
            sort_keys=False,
        ),
        status=str(
            record.get("status")
            or "DRAFT"
        ),
        source_filename=record.get(
            "source_filename"
        ),
    )

    campaign.raw_script = source_text
    campaign.config.update(
        config
    )
    add_pitch_interactions(campaign.config)

    if record.get("created_at"):
        campaign.created_at = float(
            record["created_at"]
        )

    if record.get("updated_at"):
        campaign.updated_at = float(
            record["updated_at"]
        )

    return campaign


# -------------------------------------------------------------------------
# Uploaded document extraction
# -------------------------------------------------------------------------

def decode_text_file(
    content: bytes,
) -> str:
    for encoding in (
        "utf-8-sig",
        "utf-16",
        "cp1252",
    ):
        try:
            return content.decode(
                encoding
            )
        except UnicodeDecodeError:
            continue

    return content.decode(
        "utf-8",
        errors="replace",
    )


def extract_docx_text(
    content: bytes,
) -> str:
    if DocxDocument is None:
        raise RuntimeError(
            "python-docx is not installed"
        )

    document = DocxDocument(
        io.BytesIO(content)
    )

    lines: List[str] = []

    for paragraph in document.paragraphs:
        text = re.sub(
            r"\s+",
            " ",
            paragraph.text or "",
        ).strip()

        if text:
            lines.append(text)

    for table_index, table in enumerate(
        document.tables,
        start=1,
    ):
        lines.append(
            f"Table {table_index}"
        )

        for row in table.rows:
            values = [
                re.sub(
                    r"\s+",
                    " ",
                    cell.text or "",
                ).strip()
                for cell in row.cells
            ]

            if any(values):
                lines.append(
                    " | ".join(values)
                )

    return "\n".join(lines)


def extract_xlsx_text(
    content: bytes,
) -> str:
    if load_workbook is None:
        raise RuntimeError(
            "openpyxl is not installed"
        )

    workbook = load_workbook(
        io.BytesIO(content),
        read_only=True,
        data_only=True,
    )

    lines: List[str] = []

    try:
        for worksheet in workbook.worksheets:
            lines.append(
                f"Worksheet: {worksheet.title}"
            )

            for row in worksheet.iter_rows(
                values_only=True
            ):
                values = [
                    str(value).strip()
                    if value is not None
                    else ""
                    for value in row
                ]

                if any(values):
                    lines.append(
                        " | ".join(values)
                    )

                if (
                    len("\n".join(lines))
                    >= MAX_EXTRACTED_TEXT
                ):
                    break

            if (
                len("\n".join(lines))
                >= MAX_EXTRACTED_TEXT
            ):
                break

    finally:
        workbook.close()

    return "\n".join(lines)


def extract_csv_text(
    content: bytes,
) -> str:
    reader = csv.reader(
        io.StringIO(
            decode_text_file(content)
        )
    )

    lines: List[str] = []

    for row in reader:
        values = [
            str(value).strip()
            for value in row
        ]

        if any(values):
            lines.append(
                " | ".join(values)
            )

        if (
            len("\n".join(lines))
            >= MAX_EXTRACTED_TEXT
        ):
            break

    return "\n".join(lines)


def extract_pdf_text(
    content: bytes,
) -> str:
    if PdfReader is None:
        raise RuntimeError(
            "pypdf is not installed"
        )

    reader = PdfReader(
        io.BytesIO(content)
    )

    lines: List[str] = []

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        page_text = (
            page.extract_text()
            or ""
        ).strip()

        if page_text:
            lines.append(
                f"Page {page_number}"
            )
            lines.append(page_text)

        if (
            len("\n".join(lines))
            >= MAX_EXTRACTED_TEXT
        ):
            break

    return "\n".join(lines)


# One lock so a burst of calls for the same brand-new campaign does one GCS
# download, not hundreds.
_campaign_read_through_lock = threading.Lock()


def load_campaign_read_through(campaign_id: str) -> bool:
    """Load one compiled campaign from durable storage into this instance.

    Instances only load campaigns at startup, so a campaign compiled after
    an instance booted is invisible to it: on 2026-09-03, 1,264 answered
    calls were 404ed by two warm instances that predated the previous
    night's compile of the UAT_003/004 variants. Called on a campaign
    lookup miss; returns True when the campaign is registered afterwards.
    """
    cleaned = str(campaign_id or "").strip()
    if not cleaned:
        return False
    with _campaign_read_through_lock:
        if cleaned in store.campaigns:
            return True
        try:
            yaml_text = campaign_storage.get_latest_yaml(cleaned)
        except Exception:
            logger.exception(
                "CAMPAIGN_READ_THROUGH fetch failed campaign=%s", cleaned
            )
            return False
        if not yaml_text:
            return False
        try:
            path = (
                COMPILED_CAMPAIGN_DIR
                / f"{campaign_storage.campaign_key(cleaned)}.yaml"
            )
            temp_path = path.with_suffix(".tmp")
            temp_path.write_text(yaml_text, encoding="utf-8")
            temp_path.replace(path)
            restore_compiled_campaign(path)
        except Exception:
            logger.exception(
                "CAMPAIGN_READ_THROUGH restore failed campaign=%s", cleaned
            )
            return False
        found = cleaned in store.campaigns
        logger.info(
            "CAMPAIGN_READ_THROUGH campaign=%s loaded=%s", cleaned, found
        )
        return found


def resolve_live_campaign_id(campaign_id: str) -> Optional[str]:
    """The registered ID for a dialer-supplied campaign ID, or None.

    Memory first, then the durable-storage read-through (campaigns load
    into instance memory at STARTUP: on 2026-09-03, 1,264 answered calls
    were 404ed by warm instances that predated the previous night's
    compile). Last, a trimmed retry: the dialer substitutes underscores
    for characters a SIP header cannot carry, so a trailing space in a
    2026-09-04 dialer payload arrived as PM_KISAN_GRIEVANCE_SURVEY_UAT_005_
    and 404ed an answered call. Exact match is tried first, so trimming
    can only fire for IDs that match no campaign as sent.
    """

    raw = str(campaign_id or "")
    if raw in store.campaigns or load_campaign_read_through(raw):
        return raw
    trimmed = raw.strip("_ ")
    if trimmed and trimmed != raw and (
        trimmed in store.campaigns or load_campaign_read_through(trimmed)
    ):
        logger.warning(
            "CAMPAIGN_ID_TRIMMED raw=%r resolved=%r", raw, trimmed
        )
        return trimmed
    return None


def extract_campaign_text(
    filename: str,
    content: bytes,
) -> str:
    extension = Path(
        filename
    ).suffix.lower()

    if extension == ".docx":
        text = extract_docx_text(
            content
        )

    elif extension in {
        ".xlsx",
        ".xlsm",
    }:
        text = extract_xlsx_text(
            content
        )

    elif extension == ".csv":
        text = extract_csv_text(
            content
        )

    elif extension == ".pdf":
        text = extract_pdf_text(
            content
        )

    elif extension in {
        ".txt",
        ".md",
        ".yaml",
        ".yml",
        ".json",
    }:
        text = decode_text_file(
            content
        )

    elif extension == ".xls":
        raise ValueError(
            "Legacy .xls files are not supported. "
            "Save the file as .xlsx and upload it again."
        )

    else:
        raise ValueError(
            "Supported files are DOCX, XLSX, XLSM, CSV, PDF, "
            "TXT, MD, YAML, YML and JSON."
        )

    text = str(
        text or ""
    ).strip()

    if not text:
        raise ValueError(
            "No readable text was found in the uploaded file."
        )

    return text[
        :MAX_EXTRACTED_TEXT
    ]


def save_uploaded_source(
    campaign_id: str,
    filename: str,
    content: bytes,
) -> Path:
    campaign_folder = (
        UPLOADED_SCRIPT_DIR
        / safe_filename(
            campaign_id
        ).upper()
    )

    campaign_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    original = Path(
        filename or "campaign.txt"
    )

    safe_name = (
        safe_filename(
            original.stem
        )
        + original.suffix.lower()
    )

    path = (
        campaign_folder
        / safe_name
    )

    path.write_bytes(content)

    try:
        cloud_uri = campaign_storage.save_original_upload(
            campaign_id=campaign_id,
            filename=filename,
            content=content,
        )
        if cloud_uri:
            logger.info(
                "Uploaded original campaign document to %s",
                cloud_uri,
            )
    except Exception as exc:
        if REQUIRE_CLOUD_STORAGE:
            raise RuntimeError(
                "Could not save the uploaded source document "
                "to Cloud Storage."
            ) from exc

        logger.warning(
            "Could not upload original campaign document: %r",
            exc,
        )

    return path


# -------------------------------------------------------------------------
# Google TTS
# -------------------------------------------------------------------------

def audio_data_url(
    audio_bytes: bytes,
    mime_type: str = "audio/mpeg",
) -> str:
    encoded = base64.b64encode(
        audio_bytes
    ).decode("ascii")

    return (
        f"data:{mime_type};"
        f"base64,{encoded}"
    )


# Per-call voice gender, bound from the campaign's voice_options wherever a
# call context begins (media socket, HTTP TTS path, audio prewarm). A
# contextvar keeps every downstream voice lookup — including the stream-TTS
# cache key — gender-aware without threading a parameter through the stack.
_voice_gender_var: contextvars.ContextVar = contextvars.ContextVar(
    "voxa_voice_gender", default="female"
)


def _campaign_config_by_id(campaign_id: str) -> Optional[Dict[str, Any]]:
    """This instance's copy of a campaign config, loading it on a miss.

    Voice gender and barge-in are read from here per call. Unlike a
    campaign-lookup 404, a miss in these helpers does not fail the call --
    it silently applies the defaults, which is how a male-voice campaign
    (DIGITAL_BANKING_SAFETY_AWARENESS_UAT_001, 2026-09-04) switched to the
    female fallback mid-call whenever a turn landed on an instance that
    booted before the campaign was compiled. Same read-through as
    /calls/start, so every instance answers with the campaign's own options.
    """

    cleaned = str(campaign_id or "")
    campaign = store.campaigns.get(cleaned)
    if campaign is None and load_campaign_read_through(cleaned):
        campaign = store.campaigns.get(cleaned)
    return campaign.config if campaign is not None else None


def campaign_voice_gender_by_id(campaign_id: str) -> str:
    try:
        config = _campaign_config_by_id(campaign_id)
        if config is None:
            return "female"
        return campaign_voice_gender(config)
    except Exception:
        return "female"


def bind_call_voice(campaign_id: str) -> None:
    _voice_gender_var.set(campaign_voice_gender_by_id(campaign_id))


def campaign_barge_in_enabled(campaign_id: str) -> bool:
    """Per-campaign barge-in switch from voice_options; default on."""

    try:
        config = _campaign_config_by_id(campaign_id)
        if config is None:
            return True
        options = config.get("voice_options") or {}
        return bool(options.get("barge_in", True))
    except Exception:
        return True


def get_google_voice_name(
    language: str,
    gender: str = "",
) -> str:
    resolved = str(gender or _voice_gender_var.get() or "female").lower()
    if resolved == "male":
        # Chirp3-HD voice personas are shared across locales; Charon is the
        # male counterpart of Aoede in every Indic locale we support.
        voices = {
            "en-IN": os.getenv(
                "GOOGLE_TTS_EN_VOICE_MALE",
                "en-IN-Chirp3-HD-Charon",
            ),
            "hi-IN": os.getenv(
                "GOOGLE_TTS_HI_VOICE_MALE",
                "hi-IN-Chirp3-HD-Charon",
            ),
            "te-IN": os.getenv(
                "GOOGLE_TTS_TE_VOICE_MALE",
                "te-IN-Chirp3-HD-Charon",
            ),
            "ta-IN": os.getenv(
                "GOOGLE_TTS_TA_VOICE_MALE",
                "ta-IN-Chirp3-HD-Charon",
            ),
            "kn-IN": os.getenv(
                "GOOGLE_TTS_KN_VOICE_MALE",
                "kn-IN-Chirp3-HD-Charon",
            ),
            "ml-IN": os.getenv(
                "GOOGLE_TTS_ML_VOICE_MALE",
                "ml-IN-Chirp3-HD-Charon",
            ),
        }
    else:
        voices = {
            "en-IN": os.getenv(
                "GOOGLE_TTS_EN_VOICE",
                "en-IN-Chirp3-HD-Aoede",
            ),
            "hi-IN": os.getenv(
                "GOOGLE_TTS_HI_VOICE",
                "hi-IN-Chirp3-HD-Aoede",
            ),
            "te-IN": os.getenv(
                "GOOGLE_TTS_TE_VOICE",
                "te-IN-Chirp3-HD-Aoede",
            ),
            "ta-IN": os.getenv(
                "GOOGLE_TTS_TA_VOICE",
                "ta-IN-Chirp3-HD-Aoede",
            ),
            "kn-IN": os.getenv(
                "GOOGLE_TTS_KN_VOICE",
                "kn-IN-Chirp3-HD-Aoede",
            ),
            "ml-IN": os.getenv(
                "GOOGLE_TTS_ML_VOICE",
                "ml-IN-Chirp3-HD-Aoede",
            ),
        }

    return voices.get(
        language,
        voices["en-IN"],
    )


@lru_cache(maxsize=512)
def _is_tts_quota_error(exc: Exception) -> bool:
    text = str(exc)
    return (
        "429" in text
        or "RESOURCE_EXHAUSTED" in text
        or "Quota" in text
        or "quota" in text
        or exc.__class__.__name__ in {
            "ResourceExhausted",
            "TooManyRequests",
            "ServiceUnavailable",
        }
    )


def _tts_synthesize_with_retry(op, attempts: int = 3):
    """Run one TTS synthesize with a short quota backoff.

    At 500-call waves every greeting is a unique synthesis (the text embeds
    the customer name), and per-minute quota 429s dropped 52 call starts on
    the 2026-09-01 wave. The quota window refills within seconds, so a
    bounded retry converts a dropped call into a slightly delayed greeting.
    """

    delay = 0.6
    for attempt in range(attempts):
        try:
            return op()
        except Exception as exc:
            if not _is_tts_quota_error(exc) or attempt == attempts - 1:
                raise
            time.sleep(delay + random.uniform(0.0, 0.4))
            delay *= 2
    raise RuntimeError("unreachable")


# Chirp3-HD requests are capped at 200/min for the whole project (verified
# via Service Usage on 2026-09-01), which a 100-call wave exceeds on
# greetings alone. When the premium voice is throttled past the retry
# budget, a lower-tier voice with a 1000/min quota speaks the turn instead
# of the call being dropped.
def get_google_fallback_voice_name(language: str, gender: str = "") -> str:
    resolved = str(gender or _voice_gender_var.get() or "female").lower()
    if resolved == "male":
        # Neural2-B/Standard-B are the male variants in Google's Indic
        # voice catalog (A = female, B = male).
        fallbacks = {
            "en-IN": os.getenv(
                "GOOGLE_TTS_EN_FALLBACK_VOICE_MALE", "en-IN-Neural2-B"
            ),
            "hi-IN": os.getenv(
                "GOOGLE_TTS_HI_FALLBACK_VOICE_MALE", "hi-IN-Neural2-B"
            ),
            "te-IN": os.getenv(
                "GOOGLE_TTS_TE_FALLBACK_VOICE_MALE", "te-IN-Standard-B"
            ),
            "ta-IN": os.getenv(
                "GOOGLE_TTS_TA_FALLBACK_VOICE_MALE", "ta-IN-Standard-B"
            ),
            "kn-IN": os.getenv(
                "GOOGLE_TTS_KN_FALLBACK_VOICE_MALE", "kn-IN-Standard-B"
            ),
            "ml-IN": os.getenv(
                "GOOGLE_TTS_ML_FALLBACK_VOICE_MALE", "ml-IN-Standard-B"
            ),
        }
    else:
        fallbacks = {
            "en-IN": os.getenv(
                "GOOGLE_TTS_EN_FALLBACK_VOICE", "en-IN-Neural2-A"
            ),
            "hi-IN": os.getenv(
                "GOOGLE_TTS_HI_FALLBACK_VOICE", "hi-IN-Neural2-A"
            ),
            "te-IN": os.getenv(
                "GOOGLE_TTS_TE_FALLBACK_VOICE", "te-IN-Standard-A"
            ),
            "ta-IN": os.getenv(
                "GOOGLE_TTS_TA_FALLBACK_VOICE", "ta-IN-Standard-A"
            ),
            "kn-IN": os.getenv(
                "GOOGLE_TTS_KN_FALLBACK_VOICE", "kn-IN-Standard-A"
            ),
            "ml-IN": os.getenv(
                "GOOGLE_TTS_ML_FALLBACK_VOICE", "ml-IN-Standard-A"
            ),
        }
    return fallbacks.get(normalize_language(language), "")


def _synthesize_with_voice_ladder(synth_for_voice, language: str,
                                  voice_name: str):
    """Premium voice with retry, then the fallback tier on quota exhaustion.

    ``synth_for_voice`` is a callable taking the voice name. The downgraded
    audio may be cached under the premium voice's cache key; a slightly
    different voice on repeat plays is preferable to a dropped call.
    """

    try:
        return _tts_synthesize_with_retry(
            lambda: synth_for_voice(voice_name), attempts=2
        )
    except Exception as exc:
        fallback_voice = get_google_fallback_voice_name(language)
        if not fallback_voice or fallback_voice == voice_name or (
            not _is_tts_quota_error(exc)
        ):
            raise
        logger.warning(
            "TTS_VOICE_DOWNGRADE language=%s from=%s to=%s reason=%s",
            language,
            voice_name,
            fallback_voice,
            str(exc)[:120],
        )
        return _tts_synthesize_with_retry(
            lambda: synth_for_voice(fallback_voice), attempts=3
        )


def synthesize_google_tts_cached(
    text: str,
    language: str,
    voice_name: str,
) -> Dict[str, Any]:
    if texttospeech is None:
        raise RuntimeError(
            "google-cloud-texttospeech is not installed"
        )

    # Inside the lru_cached body: a cache hit never reaches this line, so
    # only real synthesis is metered — matching the provider invoice.
    cost_meter.add(tts_chars=len(text[:4500]))

    client = (
        texttospeech
        .TextToSpeechClient()
    )

    def _synth(voice: str):
        return client.synthesize_speech(
            input=texttospeech.SynthesisInput(
                text=text[:4500]
            ),
            voice=texttospeech.VoiceSelectionParams(
                language_code=language,
                name=voice,
            ),
            audio_config=texttospeech.AudioConfig(
                audio_encoding=(
                    texttospeech
                    .AudioEncoding
                    .MP3
                ),
                speaking_rate=float(
                    os.getenv(
                        "GOOGLE_TTS_SPEAKING_RATE",
                        "0.94",
                    )
                ),
                pitch=float(
                    os.getenv(
                        "GOOGLE_TTS_PITCH",
                        "0.0",
                    )
                ),
            ),
        )

    response = _synthesize_with_voice_ladder(_synth, language, voice_name)

    return {
        "provider": "google",
        "audio_url": audio_data_url(
            response.audio_content
        ),
        "mime_type": "audio/mpeg",
        "voice": voice_name,
    }


def synthesize_text(
    text: str,
    language: str = "en-IN",
) -> Dict[str, Any]:
    text = str(
        text or ""
    ).strip()

    if not text:
        return {
            "provider": "none",
            "audio_url": "",
            "mime_type": "",
            "voice": "",
        }

    language = normalize_language(
        language
    )

    voice_name = get_google_voice_name(
        language
    )

    try:
        return synthesize_google_tts_cached(
            text=text,
            language=language,
            voice_name=voice_name,
        )

    except Exception as exc:
        logger.warning(
            "Google TTS failed: %r",
            exc,
        )

        return {
            "provider": "none",
            "audio_url": "",
            "mime_type": "",
            "voice": voice_name,
            "error": str(exc),
        }


def attach_tts(
    response: Dict[str, Any],
    language: str = "en-IN",
) -> Dict[str, Any]:
    bot_text = (
        response.get("bot_text")
        or response.get("reply")
        or response.get("message")
        or ""
    )

    tts_result = synthesize_text(
        str(bot_text),
        language,
    )

    response[
        "audio_url"
    ] = tts_result.get(
        "audio_url",
        "",
    )

    response[
        "tts_provider"
    ] = tts_result.get(
        "provider",
        "none",
    )

    response[
        "voice"
    ] = tts_result.get(
        "voice",
        "",
    )

    response[
        "audio_mime_type"
    ] = tts_result.get(
        "mime_type",
        "",
    )

    if tts_result.get("error"):
        response[
            "tts_error"
        ] = tts_result["error"]

    return response


# -------------------------------------------------------------------------
# Google STT
# -------------------------------------------------------------------------

def get_stt_languages(
    language: str,
) -> List[str]:
    """
    Keep the Google automatic-language list small.

    The customer's selected/session language is always first.
    """

    primary = normalize_language(
        language
    )

    languages = [primary]

    for fallback in (
        "en-IN",
        "hi-IN",
    ):
        if fallback not in languages:
            languages.append(fallback)

    return languages[:3]


def transcribe_google_stt(
    audio_bytes: bytes,
    language: str = "en-IN",
) -> str:
    if speech is None:
        raise RuntimeError(
            "google-cloud-speech is not installed"
        )

    if not audio_bytes:
        return ""

    languages = get_stt_languages(language)

    is_wav = (
        len(audio_bytes) >= 12
        and audio_bytes[:4] == b"RIFF"
        and audio_bytes[8:12] == b"WAVE"
    )

    common_options = {
        "language_code": languages[0],
        "alternative_language_codes": languages[1:],
        "enable_automatic_punctuation": True,
        "model": "default",
    }

    if is_wav:
        # Google reads LINEAR16 encoding and sample rate from the WAV header.
        recognition_config = speech.RecognitionConfig(
            **common_options
        )
    else:
        # Browser MediaRecorder input.
        recognition_config = speech.RecognitionConfig(
            encoding=(
                speech.RecognitionConfig
                .AudioEncoding.WEBM_OPUS
            ),
            sample_rate_hertz=48000,
            **common_options,
        )

    client = speech.SpeechClient()

    response = client.recognize(
        config=recognition_config,
        audio=speech.RecognitionAudio(
            content=audio_bytes
        ),
    )

    transcripts = []

    for result in response.results:
        if not result.alternatives:
            continue

        alternative = result.alternatives[0]
        transcript = str(
            alternative.transcript or ""
        ).strip()

        logger.info(
            "STT alternative: transcript=%r confidence=%s",
            transcript,
            alternative.confidence,
        )

        if transcript:
            transcripts.append(transcript)

    return " ".join(transcripts).strip()


def determine_reply_language(
    customer_text: str,
    current_language: str,
) -> str:
    """Reply language for the text paths (/chat-turn and local chat).

    detect_language_from_text only discriminates English from Hindi, so on a
    call already running in a third language every signal it can produce is a
    false positive. The ECI Telugu campaign answered a Telugu voter in Hindi
    because one turn's transcript carried Devanagari, so a non-EN/HI session
    keeps its language here exactly as decide_language_mirror does on the live
    audio path.
    """

    current = normalize_language(current_language)
    if current.split("-", 1)[0] not in {"en", "hi"}:
        return current
    return detect_language_from_text(
        customer_text,
        fallback=current,
    )


def localize_response(
    response: Dict[str, Any],
    language: str,
    include_audio: bool = True,
) -> Dict[str, Any]:
    language = normalize_language(
        language
    )

    bot_text = str(
        response.get(
            "bot_text"
        )
        or ""
    )

    if response.get(
        "localized_by_engine"
    ):
        response["bot_text"] = bot_text
    else:
        response[
            "bot_text"
        ] = translate_text(
            bot_text,
            language,
        )

    response[
        "detected_language"
    ] = language

    response[
        "reply_language"
    ] = language

    if not include_audio:
        return response

    return attach_tts(
        response,
        language,
    )


# -------------------------------------------------------------------------
# FreeSWITCH live-call helpers
# -------------------------------------------------------------------------

def external_base_url(request: Request) -> str:
    """Return the public HTTPS origin used by FreeSWITCH."""

    if VOXA_PUBLIC_BASE_URL:
        return VOXA_PUBLIC_BASE_URL

    forwarded_proto = str(
        request.headers.get("x-forwarded-proto")
        or request.url.scheme
        or "https"
    ).split(",", 1)[0].strip()
    forwarded_host = str(
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
    ).split(",", 1)[0].strip()

    if forwarded_proto == "http" and forwarded_host.endswith(".run.app"):
        forwarded_proto = "https"

    return f"{forwarded_proto}://{forwarded_host}".rstrip("/")


def websocket_base_url(http_base_url: str) -> str:
    if http_base_url.startswith("https://"):
        return "wss://" + http_base_url[len("https://") :]
    if http_base_url.startswith("http://"):
        return "ws://" + http_base_url[len("http://") :]
    raise ValueError("Public backend URL must use HTTP or HTTPS")


def live_turn_id(session: Any) -> str:
    turn_no = int(getattr(session, "turn_no", 0) or 0)
    return f"turn-{turn_no:04d}-{secrets.token_hex(4)}"


def normalize_live_action(
    response: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Translate campaign actions into the FreeSWITCH controller contract.

    When no transfer destination is configured, play a graceful
    closing message and end the call instead of repeatedly attempting
    an invalid transfer.
    """

    result = dict(response)

    action = str(
        result.get("action")
        or "continue"
    ).strip().lower()

    if action in {
        "listen_again",
        "listen",
        "speak",
        "capture_answer",
        "capture_callback",
    }:
        action = "continue"

    elif result.get("transfer_required"):
        action = "transfer"

    elif result.get("end_call"):
        action = "end_call"

    elif action not in {
        "continue",
        "play_audio",
        "transfer",
        "end_call",
    }:
        action = "continue"

    if action == "transfer":
        transfer_destination = str(
            result.get("transfer_destination")
            or LIVE_AGENT_QUEUE
            or ""
        ).strip()

        if transfer_destination:
            result["action"] = "transfer"
            result[
                "transfer_destination"
            ] = transfer_destination

            return result

        language = normalize_language(
            result.get("reply_language")
            or result.get("detected_language")
            or "en-IN"
        )

        if language == "hi-IN":
            fallback_text = (
                "धन्यवाद। हमारी सेवा टीम "
                "आपसे शीघ्र संपर्क करेगी।"
            )
        else:
            fallback_text = (
                "Thank you. Our service team "
                "will contact you shortly."
            )

        result["action"] = "end_call"
        result["end_call"] = True
        result["transfer_required"] = False
        result["transfer_destination"] = ""
        result["stage"] = "closing"
        result["bot_text"] = fallback_text
        result["reply_language"] = language
        result["detected_language"] = language
        result[
            "transfer_fallback_applied"
        ] = True

        logger.warning(
            "Transfer destination is not configured; "
            "using closing fallback"
        )

        return result

    result["action"] = action
    return result


# 512 entries could not hold two campaigns' worth of stage lines plus
# universal replies across languages once instances serve mixed traffic;
# WAVs are small (~100-300KB) so a deeper LRU is cheap insurance against
# re-billing TTS after scale-out or restart.
@lru_cache(maxsize=2048)
def synthesize_live_wav_cached(
    text: str,
    language: str,
    voice_name: str,
) -> bytes:
    """Generate a FreeSWITCH-playable 16-kHz mono LINEAR16 WAV."""

    if texttospeech is None:
        raise RuntimeError("google-cloud-texttospeech is not installed")

    client = get_live_tts_client()
    provider_started = time.perf_counter()

    # Cache hits never execute this body, so only billed synthesis counts.
    cost_meter.add(tts_chars=len(text[:4500]))

    def _synth(voice: str):
        return client.synthesize_speech(
            input=texttospeech.SynthesisInput(text=text[:4500]),
            voice=texttospeech.VoiceSelectionParams(
                language_code=language,
                name=voice,
            ),
            audio_config=texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                sample_rate_hertz=LIVE_SAMPLE_RATE_HZ,
                speaking_rate=float(
                    os.getenv("GOOGLE_TTS_SPEAKING_RATE", "0.94")
                ),
                pitch=float(os.getenv("GOOGLE_TTS_PITCH", "0.0")),
            ),
        )

    response = _synthesize_with_voice_ladder(_synth, language, voice_name)

    provider_ms = round(
        (time.perf_counter() - provider_started) * 1000,
        2,
    )

    logger.info(
        "LATENCY component=tts_provider language=%s "
        "provider_ms=%.2f characters=%s",
        language,
        provider_ms,
        len(text),
    )

    content = bytes(response.audio_content or b"")
    if not content:
        raise RuntimeError("Google TTS returned empty audio")

    if content.startswith(b"RIFF"):
        return content

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(LIVE_SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(LIVE_SAMPLE_RATE_HZ)
        wav_file.writeframes(content)
    return buffer.getvalue()


def synthesize_segments_wav(
    segments: List[str],
    language: str,
    voice_name: str,
) -> List[bytes]:
    """Synthesize a reply's sentences at the same time, in order.

    The WAV playback path plays nothing until the whole line exists, so a
    three-sentence reply used to wait for three provider round trips in a
    row. Cache hits stay in-thread; only the misses fan out.
    """

    bound_gender = _voice_gender_var.get()

    def one(part: str) -> bytes:
        _voice_gender_var.set(bound_gender)
        return synthesize_live_wav_cached(part, language, voice_name)

    if len(segments) <= 1:
        return [one(part) for part in segments]
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(segments), 4)
    ) as pool:
        return list(pool.map(one, segments))


_prerecorded_audio_cache: Dict[str, bytes] = {}
_prerecorded_audio_lock = threading.RLock()

# Runtime PCM cache for live streaming TTS. On the 2026-09-01 250-call batch
# two thirds of replies streamed live TTS, and most were the same campaign
# prompts and universal responses re-synthesized per call: streaming has no
# equivalent of synthesize_live_wav_cached, so every repeat was billed again
# and paid the provider's first-audio latency. A completed stream is stored
# here and replayed like a prerecorded clip on the next identical reply.
_stream_tts_cache: "OrderedDict[Tuple[str, str, str], bytes]" = OrderedDict()
_stream_tts_cache_lock = threading.RLock()
_STREAM_TTS_CACHE_BYTES = int(
    float(os.getenv("VOXA_STREAM_TTS_CACHE_MB", "96")) * 1024 * 1024
)


def _stream_tts_cache_key(text: str, language: str) -> Tuple[str, str, str]:
    return (
        str(text or "").strip(),
        str(language or ""),
        get_google_voice_name(language),
    )


def stream_tts_cache_get(text: str, language: str) -> Optional[bytes]:
    key = _stream_tts_cache_key(text, language)
    with _stream_tts_cache_lock:
        pcm = _stream_tts_cache.get(key)
        if pcm is not None:
            _stream_tts_cache.move_to_end(key)
        return pcm


def stream_tts_cache_put(text: str, language: str, pcm: bytes) -> None:
    if not pcm:
        return
    key = _stream_tts_cache_key(text, language)
    with _stream_tts_cache_lock:
        _stream_tts_cache[key] = pcm
        _stream_tts_cache.move_to_end(key)
        total = sum(len(v) for v in _stream_tts_cache.values())
        while total > _STREAM_TTS_CACHE_BYTES and len(_stream_tts_cache) > 1:
            _, evicted = _stream_tts_cache.popitem(last=False)
            total -= len(evicted)


def _prerecord_object(
    campaign_id: str,
    text: str,
    language: str,
    voice_name: str,
) -> Tuple[str, str]:
    text_hash = audio_text_hash(text, language, voice_name)
    object_name = campaign_audio_object(
        campaign_storage.prefix,
        campaign_storage.campaign_key(campaign_id),
        language,
        text_hash,
    )
    return text_hash, object_name


def _refresh_campaign_for_audio_build(campaign_id: str) -> Campaign:
    """Load durable latest state so an older revision cannot rebuild stale YAML."""

    latest_yaml = campaign_storage.get_latest_yaml(campaign_id)
    if not latest_yaml:
        return store.get_campaign(campaign_id)

    record = yaml.safe_load(latest_yaml) or {}
    if not isinstance(record, dict) or not isinstance(record.get("config"), dict):
        raise ValueError(f"Invalid latest campaign record for {campaign_id}")

    current = store.campaigns.get(campaign_id)
    current_version = int(
        (current.config.get("version", 0) if current else 0) or 0
    )
    latest_version = int(record.get("version", 0) or 0)
    if current is not None and current_version >= latest_version:
        return current

    path = campaign_record_path(campaign_id)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(latest_yaml, encoding="utf-8")
    temp_path.replace(path)
    return restore_compiled_campaign(path)


def _persist_audio_campaign_if_current(campaign: Campaign) -> bool:
    """Prevent a slow/stale audio worker from replacing a newer campaign."""

    latest_yaml = campaign_storage.get_latest_yaml(campaign.campaign_id)
    if latest_yaml:
        record = yaml.safe_load(latest_yaml) or {}
        latest_version = int(
            (record.get("version", 0) if isinstance(record, dict) else 0) or 0
        )
        build_version = int(campaign.config.get("version", 0) or 0)
        if latest_version > build_version:
            logger.warning(
                "AUDIO_BUILD campaign_id=%s status=superseded "
                "build_version=%s latest_version=%s",
                campaign.campaign_id,
                build_version,
                latest_version,
            )
            return False

    persist_campaign(campaign)
    return True


def build_campaign_audio(campaign_id: str) -> Dict[str, Any]:
    """Build all static EN/HI campaign audio into content-addressed GCS."""

    campaign = _refresh_campaign_for_audio_build(campaign_id)
    if not VOXA_TTS_PREWARM:
        campaign.config["audio_status"] = "disabled"
        return {"audio_status": "disabled", "object_count": 0}
    if not VOXA_AUDIO_CACHE_GCS or not campaign_storage.cloud_enabled:
        raise RuntimeError(
            "VOXA audio prewarm requires Cloud Storage source-of-truth"
        )

    campaign.config["audio_status"] = "building"
    campaign.config["audio_error"] = ""
    manifest: Dict[str, Dict[str, Any]] = {}
    created = 0
    reused = 0
    build_gender = campaign_voice_gender(campaign.config)
    # Worker-thread context: quota-fallback voice lookups inside the synth
    # ladder read the contextvar, so it must match the build's gender.
    _voice_gender_var.set(build_gender)
    try:
        for entry in iter_static_campaign_audio(campaign.config):
            language = normalize_language(entry["language"])
            voice_name = get_google_voice_name(language, build_gender)
            text_hash, object_name = _prerecord_object(
                campaign_id,
                entry["text"],
                language,
                voice_name,
            )
            if campaign_storage.object_exists(object_name):
                reused += 1
            else:
                audio_bytes = synthesize_live_wav_cached(
                    entry["text"],
                    language,
                    voice_name,
                )
                campaign_storage.upload_bytes(
                    object_name,
                    audio_bytes,
                    content_type="audio/wav",
                )
                created += 1
            manifest[text_hash] = {
                **entry,
                "text_hash": text_hash,
                "object": object_name,
                "uri": campaign_storage.gs_uri(object_name),
                "voice": voice_name,
            }

        campaign.config["audio_manifest"] = manifest
        campaign.config["audio_status"] = "ready"
        campaign.config["audio_ready_at"] = time.time()
        campaign.config["audio_object_count"] = len(manifest)
        if not _persist_audio_campaign_if_current(campaign):
            return {
                "audio_status": "superseded",
                "object_count": len(manifest),
                "created": created,
                "reused": reused,
            }
        logger.info(
            "AUDIO_BUILD campaign_id=%s status=ready objects=%s "
            "created=%s reused=%s",
            campaign_id,
            len(manifest),
            created,
            reused,
        )
        return {
            "audio_status": "ready",
            "object_count": len(manifest),
            "created": created,
            "reused": reused,
        }
    except Exception as exc:
        campaign.config["audio_status"] = "failed"
        campaign.config["audio_error"] = str(exc)[:500]
        _persist_audio_campaign_if_current(campaign)
        logger.exception("AUDIO_BUILD campaign_id=%s status=failed", campaign_id)
        raise


def enqueue_campaign_audio_build(campaign: Campaign) -> str:
    """Enqueue durable audio generation; never use request-scoped threads."""

    if not VOXA_TTS_PREWARM:
        campaign.config["audio_status"] = "disabled"
        return "disabled"
    campaign.config["audio_status"] = "pending"
    campaign.config["audio_error"] = ""
    persist_campaign(campaign)

    if not (
        tasks_v2
        and VOXA_AUDIO_BUILD_QUEUE
        and VOXA_AUDIO_BUILD_URL
        and VOXA_AUDIO_BUILD_TOKEN
    ):
        campaign.config["audio_status"] = "failed"
        campaign.config["audio_error"] = (
            "Cloud Tasks audio-build configuration is incomplete"
        )
        persist_campaign(campaign)
        logger.error(
            "AUDIO_BUILD campaign_id=%s status=failed reason=queue_config",
            campaign.campaign_id,
        )
        return "failed"

    client = tasks_v2.CloudTasksClient()
    parent = client.queue_path(
        VOXA_AUDIO_BUILD_PROJECT,
        VOXA_AUDIO_BUILD_LOCATION,
        VOXA_AUDIO_BUILD_QUEUE,
    )
    body = json.dumps(
        {"campaign_id": campaign.campaign_id}
    ).encode("utf-8")
    task = {
        "http_request": {
            "http_method": tasks_v2.HttpMethod.POST,
            "url": (
                f"{VOXA_AUDIO_BUILD_URL}/internal/campaigns/"
                f"{campaign.campaign_id}/build-audio"
            ),
            "headers": {
                "Content-Type": "application/json",
                "X-Audio-Build-Token": VOXA_AUDIO_BUILD_TOKEN,
            },
            "body": body,
        }
    }
    try:
        response = client.create_task(parent=parent, task=task)
        campaign.config["audio_task_name"] = str(response.name)
        persist_campaign(campaign)
        logger.info(
            "AUDIO_BUILD campaign_id=%s status=pending task=%s",
            campaign.campaign_id,
            response.name,
        )
        return "pending"
    except Exception as exc:
        campaign.config["audio_status"] = "failed"
        campaign.config["audio_error"] = str(exc)[:500]
        persist_campaign(campaign)
        logger.exception(
            "AUDIO_BUILD campaign_id=%s status=failed reason=enqueue",
            campaign.campaign_id,
        )
        return "failed"


def load_prerecorded_wav(
    campaign_id: str,
    text: str,
    language: str,
) -> Optional[bytes]:
    if not (VOXA_TTS_PREWARM and VOXA_AUDIO_CACHE_GCS):
        return None
    try:
        campaign = store.get_campaign(campaign_id)
    except KeyError:
        return None
    # Explicit gender: the manifest was built with the campaign's configured
    # voice, so the lookup hash must use the same voice name.
    voice_name = get_google_voice_name(
        language, campaign_voice_gender(campaign.config)
    )
    text_hash, object_name = _prerecord_object(
        campaign_id,
        text,
        language,
        voice_name,
    )
    manifest = campaign.config.get("audio_manifest") or {}
    if (
        campaign.config.get("audio_status") != "ready"
        or text_hash not in manifest
    ):
        return None
    with _prerecorded_audio_lock:
        cached = _prerecorded_audio_cache.get(object_name)
    if cached is not None:
        return cached
    content = campaign_storage.download_bytes(object_name)
    if not content:
        return None
    with _prerecorded_audio_lock:
        _prerecorded_audio_cache[object_name] = content
    return content


def _live_audio_object_name(call_id: str, turn_id: str) -> str:
    """Shared-storage location for one turn's WAV (multi-instance fetch)."""

    return (
        f"{campaign_storage.prefix}/live_audio/"
        f"{safe_filename(call_id, 'call')}/"
        f"{safe_filename(turn_id, 'turn')}.wav"
    )


def _upload_live_audio_copy(
    call_id: str,
    turn_id: str,
    audio_bytes: bytes,
) -> None:
    try:
        campaign_storage.upload_bytes(
            _live_audio_object_name(call_id, turn_id),
            audio_bytes,
            content_type="audio/wav",
        )
    except Exception:
        logger.debug(
            "Live-audio GCS mirror failed for %s/%s",
            call_id,
            turn_id,
            exc_info=True,
        )


def attach_live_tts(
    response: Dict[str, Any],
    call_id: str,
    base_url: str,
    stream_token: str,
) -> Dict[str, Any]:
    result = normalize_live_action(response)
    session = store.get_session(call_id)
    language = normalize_language(
        result.get("reply_language")
        or session.preferred_language
        or "en-IN"
    )
    bot_text = str(result.get("bot_text") or "").strip()
    turn_id = live_turn_id(session)

    result["turn_id"] = turn_id
    result["reply_language"] = language
    result["detected_language"] = language
    result["audio_url"] = ""
    result["audio_base64"] = ""
    result["audio_transport"] = "none"
    result["audio_mime_type"] = ""
    result["tts_provider"] = "none"

    if bot_text:
        # HTTP path with its own request context: bind before synthesis so
        # a cache miss lands on this call's cost accumulator and the voice
        # matches the campaign's configured gender.
        cost_meter.set_current_call(call_id)
        bind_call_voice(session.campaign_id)
        voice_name = get_google_voice_name(language)

        cache_before = synthesize_live_wav_cached.cache_info()
        tts_started = time.perf_counter()

        # Prefer the campaign's prerecorded GCS audio: survives restarts and
        # multi-instance scale-out, and costs nothing to replay.
        audio_bytes = None
        try:
            audio_bytes = load_prerecorded_wav(
                session.campaign_id,
                bot_text,
                language,
            )
        except Exception:
            logger.debug(
                "Prerecorded lookup failed for %s", call_id, exc_info=True
            )
        if audio_bytes is None:
            audio_bytes = synthesize_live_wav_cached(
                bot_text,
                language,
                voice_name,
            )

        tts_total_ms = round(
            (time.perf_counter() - tts_started) * 1000,
            2,
        )
        cache_after = synthesize_live_wav_cached.cache_info()
        cache_hit = cache_after.hits > cache_before.hits

        try:
            with wave.open(io.BytesIO(audio_bytes)) as wav_file:
                result["audio_ms"] = round(
                    wav_file.getnframes() * 1000.0 / wav_file.getframerate()
                )
        except Exception:
            pass

        logger.info(
            "LATENCY component=tts_total call_id=%s "
            "language=%s tts_ms=%.2f cache_hit=%s "
            "characters=%s audio_bytes=%s",
            call_id,
            language,
            tts_total_ms,
            cache_hit,
            len(bot_text),
            len(audio_bytes),
        )

        inline_audio = (
            os.getenv("LIVE_INLINE_AUDIO", "true")
            .strip()
            .lower()
            in {"1", "true", "yes", "on"}
        )

        if inline_audio:
            result["audio_base64"] = base64.b64encode(
                audio_bytes
            ).decode("ascii")
            result["audio_transport"] = "inline_base64"
        else:
            call_directory = (
                LIVE_AUDIO_DIR
                / safe_filename(call_id, "call")
            )
            call_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            audio_path = (
                call_directory
                / f"{safe_filename(turn_id, 'turn')}.wav"
            )
            audio_path.write_bytes(audio_bytes)

            # Multi-instance safety: the controller's GET for this URL can
            # land on a different instance whose disk never saw the WAV.
            # On 2026-09-03 that 404 made the VM controller raise
            # RuntimeError and hang up answered calls. Mirror the bytes to
            # shared storage off the turn path so any instance can serve
            # the fetch.
            threading.Thread(
                target=_upload_live_audio_copy,
                args=(call_id, turn_id, audio_bytes),
                daemon=True,
            ).start()

            result["audio_url"] = (
                f"{base_url}/api/v1/calls/{call_id}/audio/{turn_id}"
                f"?token={stream_token}"
            )
            result["audio_transport"] = "audio_url"

        result["audio_mime_type"] = "audio/wav"
        result["tts_provider"] = "google"
        result["voice"] = voice_name

    return result



# -------------------------------------------------------------------------
# Low-latency streaming STT/TTS helpers
# -------------------------------------------------------------------------


def _stt_active_target() -> Tuple[str, str, bool]:
    """Return model, location, and whether the primary is being probed."""

    with _stt_failover_state["lock"]:
        if not _stt_failover_state["active_is_fallback"]:
            return STT_V2_MODEL, STT_V2_LOCATION, True
        elapsed = time.time() - float(
            _stt_failover_state["primary_failed_at"] or 0.0
        )
        if elapsed >= STT_PRIMARY_RETRY_SECONDS:
            return STT_V2_MODEL, STT_V2_LOCATION, True
        return (
            STT_V2_FALLBACK_MODEL,
            STT_V2_FALLBACK_LOCATION,
            False,
        )


def _stt_mark_primary_failed() -> None:
    with _stt_failover_state["lock"]:
        _stt_failover_state["active_is_fallback"] = True
        _stt_failover_state["primary_failed_at"] = time.time()


def _stt_mark_primary_ok() -> None:
    with _stt_failover_state["lock"]:
        recovered = bool(_stt_failover_state["active_is_fallback"])
        _stt_failover_state["active_is_fallback"] = False
        _stt_failover_state["primary_failed_at"] = 0.0
    if recovered:
        logger.warning(
            "STT_FAILOVER primary recovered model=%s location=%s",
            STT_V2_MODEL,
            STT_V2_LOCATION,
        )


def _is_stt_unsupported_target_error(exc: Exception) -> bool:
    """The model/location cannot serve this language, however healthy it is.

    Separate from _is_stt_failover_error, which means "the provider is having
    trouble" and starts a timed cooldown on the primary. This verdict is
    permanent for the pair, so the caller records it and moves to the next
    recognizer instead of waiting out a cooldown.
    """

    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "is not supported by the model",
            "multiple language recognition is only available",
            "does not support feature",
            "does not exist in the location",
        )
    )


def _stt_mark_target_unsupported(
    model: str,
    location: str,
    language: str,
) -> None:
    key = (model, location, base_language(language))
    with _stt_unsupported_lock:
        first_time = key not in _stt_unsupported_targets
        _stt_unsupported_targets.add(key)
    if first_time:
        logger.warning(
            "STT_TARGET_UNSUPPORTED model=%s location=%s language=%s",
            model,
            location,
            key[2],
        )


def _stt_targets_for(
    language: str,
    mode: str = "batch",
) -> List[Tuple[str, str]]:
    """Recognizers worth trying for this call, known-bad pairs removed."""

    candidates = stt_candidates(
        STT_V2_MODEL,
        STT_V2_LOCATION,
        STT_V2_FALLBACK_MODEL,
        STT_V2_FALLBACK_LOCATION,
        language=language,
        mode=mode,
    )
    base = base_language(language)
    with _stt_unsupported_lock:
        usable = [
            (model, location)
            for model, location in candidates
            if (model, location, base) not in _stt_unsupported_targets
        ]
    # A failed primary was still tried first on every later turn: on the
    # 2026-10-12 batch chirp_3@eu answered RESOURCE_EXHAUSTED 38 times, each
    # one a wasted round trip before chirp_3@us. Streaming picks its target
    # through _stt_active_target itself.
    if mode == "batch" and len(usable) > 1 and not _stt_active_target()[2]:
        usable = [
            target for target in usable
            if target != (STT_V2_MODEL, STT_V2_LOCATION)
        ] or usable
    # Everything ruled out means V1 handles the turn; keep one entry so the
    # caller still reports which target it tried last.
    return usable or candidates[-1:]


def _is_stt_failover_error(exc: Exception) -> bool:
    """Provider/model failures that should enter fallback cooldown."""

    name = type(exc).__name__.lower()
    if any(
        marker in name
        for marker in (
            "permissiondenied",
            "notfound",
            "invalidargument",
            "failedprecondition",
            "unavailable",
            "resourceexhausted",
        )
    ):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "no longer generally available",
            "not generally available",
            "permission denied",
            "not supported",
            "does not support",
            "not found",
            "unavailable",
            "unimplemented",
        )
    )


def _stt_v2_recognizer(location: str) -> str:
    return (
        f"projects/{GCP_PROJECT_ID}/locations/{location}/recognizers/_"
    )


def _stt_v2_config(
    model: str,
    language: str,
    location: str = "",
) -> Any:
    if cloud_speech is None:
        raise RuntimeError("google-cloud-speech V2 is not installed")
    languages = language_codes_for(
        model,
        language,
        STT_V2_AUTO_LANGUAGE_MODELS,
        location=location,
    )
    return cloud_speech.RecognitionConfig(
        explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
            encoding=(
                cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16
            ),
            sample_rate_hertz=LIVE_SAMPLE_RATE_HZ,
            audio_channel_count=1,
        ),
        language_codes=languages,
        model=model,
        features=cloud_speech.RecognitionFeatures(
            enable_automatic_punctuation=punctuation_supported(
                model,
                language,
            ),
            max_alternatives=3,
        ),
    )


def _parse_v2_results(response: Any) -> Tuple[str, str]:
    transcripts: List[str] = []
    detected_language = ""
    for result in getattr(response, "results", None) or []:
        alternatives = getattr(result, "alternatives", None) or []
        if alternatives:
            text = str(alternatives[0].transcript or "").strip()
            if text:
                transcripts.append(text)
        result_language = str(
            getattr(result, "language_code", "") or ""
        ).strip()
        if result_language:
            detected_language = result_language
    return " ".join(transcripts).strip(), detected_language


def _transcribe_v2_target(
    audio_bytes: bytes,
    language: str,
    model: str,
    location: str,
) -> Tuple[str, str]:
    client = get_live_speech_v2_client(location)
    response = client.recognize(
        request=cloud_speech.RecognizeRequest(
            recognizer=_stt_v2_recognizer(location),
            config=_stt_v2_config(model, language, location),
            content=audio_bytes,
        )
    )
    return _parse_v2_results(response)


def _transcribe_v2_with_failover(
    audio_bytes: bytes,
    language: str,
) -> Tuple[str, str]:
    """Recognize buffered audio, walking recognizers until one can hear.

    The buffer is held in memory, so an unusable recognizer can be retried on
    the next candidate within the same turn. That matters because the Telugu
    call proved the failure is often per-language rather than per-provider: the
    fallback model has no Telugu, and no amount of cooldown changes that.
    """

    primary_target = (STT_V2_MODEL, STT_V2_LOCATION)
    last_detected = ""
    unclear_seen = False

    for model, location in _stt_targets_for(language):
        is_primary = (model, location) == primary_target
        # Every attempt re-sends the whole buffer, so it is billed again.
        cost_meter.add(
            stt_batch_s=len(audio_bytes)
            / (LIVE_SAMPLE_RATE_HZ * LIVE_SAMPLE_WIDTH_BYTES)
        )
        try:
            transcript, detected = _transcribe_v2_target(
                audio_bytes,
                language,
                model,
                location,
            )
        except Exception as exc:
            if _is_stt_unsupported_target_error(exc):
                _stt_mark_target_unsupported(model, location, language)
                continue
            if is_primary and _is_stt_failover_error(exc):
                _stt_mark_primary_failed()
            logger.exception(
                "STT_TARGET_FAILED model=%s location=%s language=%s",
                model,
                location,
                language,
            )
            continue

        if transcript_is_clear(
            transcript,
            detected,
            trusted_langs_for(language),
            STT_MIN_CLEAR_TOKENS,
        ):
            if is_primary:
                _stt_mark_primary_ok()
            return transcript, detected

        unclear_seen = True
        last_detected = detected or last_detected
        logger.warning(
            "STT_REPLAY reason=empty_or_untrusted model=%s location=%s "
            "detected_language=%s transcript=%r",
            model,
            location,
            detected,
            transcript[:120],
        )

    # Every V2 recognizer either refused the language or returned garble. A
    # refusal must not make the bot deaf, so V1 gets the audio; garble that V2
    # already rejected is not worth re-asserting through a weaker model.
    if unclear_seen:
        return "", last_detected

    logger.warning(
        "STT_FAILOVER all V2 targets exhausted; using V1 model=%s "
        "language=%s",
        LIVE_STT_MODEL,
        language,
    )
    return _transcribe_v1_linear16(audio_bytes, language), ""


def _transcribe_v1_linear16(
    audio_bytes: bytes,
    language: str,
) -> str:
    if speech is None:
        raise RuntimeError("google-cloud-speech is not installed")
    if not audio_bytes:
        return ""

    languages = get_stt_languages(language)
    client = get_live_speech_client()
    response = client.recognize(
        config=speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=LIVE_SAMPLE_RATE_HZ,
            language_code=languages[0],
            alternative_language_codes=languages[1:],
            enable_automatic_punctuation=True,
            model=LIVE_STT_MODEL,
        ),
        audio=speech.RecognitionAudio(content=audio_bytes),
    )
    transcripts: List[str] = []
    for item in response.results:
        if item.alternatives:
            text = str(item.alternatives[0].transcript or "").strip()
            if text:
                transcripts.append(text)
    return " ".join(transcripts).strip()


# 16 workers each queued rescues behind 5s Gemini calls at the 2026-10-12
# batch peak (297 turns/min), so the 3s wait often ran out before the
# request was even sent.
_STT_RESCUE_GEMINI_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=64, thread_name_prefix="stt-rescue-gemini",
)
_STT_RESCUE_CHAIN_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=64, thread_name_prefix="stt-rescue-chain",
)
# Whether Gemini answered within the wait, for the latest rescues. On the
# 2026-10-12 batch 1279 of 1378 rescues waited the full 3s for nothing; once
# most recent ones miss, a rescue stops giving Gemini a head start. Gemini is
# still asked every time: on the 2026-10-14 gate the chain alone came back
# empty on 53 rescues while Gemini was not asked at all.
STT_RESCUE_GEMINI_WINDOW = 20
STT_RESCUE_GEMINI_MIN_SAMPLES = 10
STT_RESCUE_GEMINI_MAX_MISS_RATE = 0.5
_stt_rescue_gemini_outcomes: Deque[bool] = deque(
    maxlen=STT_RESCUE_GEMINI_WINDOW
)
_stt_rescue_gemini_lock = threading.Lock()


def _record_stt_rescue_gemini(answered: bool) -> None:
    with _stt_rescue_gemini_lock:
        _stt_rescue_gemini_outcomes.append(answered)


def _stt_rescue_gemini_plan() -> str:
    """"wait" to give Gemini a head start, or "race" it with the chain."""

    with _stt_rescue_gemini_lock:
        window = list(_stt_rescue_gemini_outcomes)
    if (
        len(window) < STT_RESCUE_GEMINI_MIN_SAMPLES
        or window.count(False) / len(window)
        <= STT_RESCUE_GEMINI_MAX_MISS_RATE
    ):
        return "wait"
    return "race"


def stt_rescue_uses_gemini(language: str) -> bool:
    return (
        STT_RESCUE_ENGINE == "gemini"
        and base_language(language) == "hi"
        and STT_USE_V2
        and speech_v2 is not None
        and cloud_speech is not None
    )


def _rescue_result(
    future: "concurrent.futures.Future",
    deadline: float,
    engine: str,
) -> Any:
    """The future's result if it lands by ``deadline``, else None."""

    try:
        return future.result(timeout=max(0.0, deadline - time.monotonic()))
    except Exception as exc:
        logger.warning(
            "STT_RESCUE %s unavailable: %s: %s",
            engine, type(exc).__name__, str(exc)[:160],
        )
        return None


def _gemini_rescue_then_chain(
    audio_bytes: bytes,
    language: str,
) -> Tuple[str, str]:
    rescue_started = time.monotonic()
    deadline = rescue_started + STT_RESCUE_BUDGET_SECONDS
    plan = _stt_rescue_gemini_plan()
    chain = _STT_RESCUE_CHAIN_POOL.submit(
        _transcribe_v2_with_failover, audio_bytes, language,
    )
    gemini = _STT_RESCUE_GEMINI_POOL.submit(
        transcribe_turn_audio, audio_bytes,
    )
    heard = None
    if plan == "wait":
        heard = _rescue_result(
            gemini,
            min(deadline, rescue_started + STT_RESCUE_GEMINI_WAIT_SECONDS),
            "gemini",
        )
        _record_stt_rescue_gemini(heard is not None)
    else:
        logger.info("STT_RESCUE gemini_plan=%s", plan)

        def _raced_done(future: "concurrent.futures.Future") -> None:
            in_time = (
                time.monotonic() - rescue_started
                <= STT_RESCUE_GEMINI_WAIT_SECONDS
            )
            ok = (
                not future.cancelled()
                and future.exception() is None
                and future.result() is not None
            )
            _record_stt_rescue_gemini(in_time and ok)

        gemini.add_done_callback(_raced_done)

    chain_text: Optional[str] = None
    detected = ""
    if heard is None:
        chain_result = _rescue_result(chain, deadline, "chain")
        if chain_result is not None:
            chain_text, detected = chain_result
        if not chain_text:
            # An empty or failed chain is not the answer while Gemini may
            # still hear the caller inside the budget.
            heard = _rescue_result(gemini, deadline, "gemini")
    elif STT_RESCUE_CROSSCHECK and needs_crosscheck(heard):
        chain_result = _rescue_result(chain, min(deadline, max(
            time.monotonic() + STT_RESCUE_CROSSCHECK_SECONDS,
            rescue_started + STT_RESCUE_GEMINI_WAIT_SECONDS,
        )), "chain")
        if chain_result is not None:
            chain_text, detected = chain_result
    elif chain.done() and chain.exception() is None:
        chain_text, detected = chain.result()

    if not STT_RESCUE_CROSSCHECK:
        if heard is not None:
            logger.info("STT_RESCUE engine=gemini heard=%r", heard[:80])
            return heard, language
        logger.info("STT_RESCUE engine=chain heard=%r", (chain_text or "")[:80])
        return chain_text or "", detected or language

    reading = reconcile_rescue(heard, chain_text)
    logger.info(
        "STT_RESCUE engine=%s verdict=%s ms=%d heard=%r gemini=%r chain=%r",
        reading.engine,
        reading.verdict,
        (time.monotonic() - rescue_started) * 1000,
        reading.text[:80],
        None if heard is None else heard[:80],
        None if chain_text is None else chain_text[:80],
    )
    return reading.text, (detected if reading.engine == "chain" else language)


def transcribe_live_linear16_with_language(
    audio_bytes: bytes,
    language: str,
) -> Tuple[str, str]:
    if stt_rescue_uses_gemini(language):
        return _gemini_rescue_then_chain(audio_bytes, language)
    if STT_USE_V2 and speech_v2 is not None and cloud_speech is not None:
        return _transcribe_v2_with_failover(
            audio_bytes,
            language,
        )

    if speech is None:
        raise RuntimeError("google-cloud-speech is not installed")

    if not audio_bytes:
        return "", ""

    stt_started = time.perf_counter()
    transcript = _transcribe_v1_linear16(audio_bytes, language)

    stt_ms = round(
        (time.perf_counter() - stt_started) * 1000,
        2,
    )

    audio_duration_ms = round(
        len(audio_bytes)
        / LIVE_SAMPLE_WIDTH_BYTES
        / LIVE_SAMPLE_RATE_HZ
        * 1000,
        2,
    )

    logger.info(
        "LATENCY component=stt language=%s "
        "stt_ms=%.2f audio_duration_ms=%.2f audio_bytes=%s",
        language,
        stt_ms,
        audio_duration_ms,
        len(audio_bytes),
    )

    return transcript, ""


def transcribe_live_linear16(
    audio_bytes: bytes,
    language: str,
) -> str:
    transcript, _ = transcribe_live_linear16_with_language(
        audio_bytes,
        language,
    )
    return transcript


# Diagnostic capture for empty-STT turns. Disabled by default; when
# LIVE_DEBUG_EMPTY_STT=true the exact caller buffer the recognizer rejected is
# saved to GCS so the miss can be replayed offline instead of guessed at.
# Defaults to the campaigns bucket because the Cloud Run service account already
# has write access there; override if a dedicated debug bucket is provisioned.
_DEBUG_EMPTY_STT_BUCKET = os.getenv(
    "LIVE_DEBUG_EMPTY_STT_BUCKET", "proj-go2market-dev-voxa-campaigns"
)
_debug_empty_stt_client: Any = None


def capture_empty_stt_audio(
    call_id: str,
    retry: int,
    audio_bytes: bytes,
) -> None:
    """Fire-and-forget: the GCS upload runs on a daemon thread.

    The caller is the async turn handler; a synchronous upload there would
    block the event loop for every live call on the instance whenever GCS
    has a slow request. The thread copies nothing mutable -- audio_bytes is
    an immutable bytes snapshot of the utterance buffer.
    """
    if os.getenv("LIVE_DEBUG_EMPTY_STT", "false").strip().lower() != "true":
        return
    if not audio_bytes:
        return
    threading.Thread(
        target=_capture_debug_audio_sync,
        args=(call_id, "_debug_empty_stt", f"retry{retry}", audio_bytes),
        daemon=True,
        name="empty-stt-capture",
    ).start()


def capture_turn_audio(call_id: str, audio_bytes: bytes) -> None:
    """Save EVERY finished utterance of a call, not just the dead ones.

    Ground-truth audit (LOCAL-cfb6c0406760, 2026-09-12): live STT
    mis-served 9 of 13 utterances but only fully-empty turns were being
    captured, so there was no audio to replay offline and compare against
    what the pipeline logged. With LIVE_DEBUG_CAPTURE_TURNS=true each
    utterance buffer lands in _debug_turn_audio/<call>/utt-<ms>.wav; the
    millisecond timestamp lines up with the turn logs.
    scripts/compare_call_stt.py does the offline-vs-live diff.
    """
    if os.getenv(
        "LIVE_DEBUG_CAPTURE_TURNS", "false"
    ).strip().lower() != "true":
        return
    if not audio_bytes:
        return
    threading.Thread(
        target=_capture_debug_audio_sync,
        args=(call_id, "_debug_turn_audio", "utt", audio_bytes),
        daemon=True,
        name="turn-audio-capture",
    ).start()


def _capture_debug_audio_sync(
    call_id: str,
    prefix: str,
    tag: str,
    audio_bytes: bytes,
) -> None:
    global _debug_empty_stt_client
    try:
        from google.cloud import storage as _storage

        if _debug_empty_stt_client is None:
            _debug_empty_stt_client = _storage.Client()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(LIVE_SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(LIVE_SAMPLE_RATE_HZ)
            wav_file.writeframes(audio_bytes)
        safe_call = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(call_id or "call"))
        object_name = (
            f"{prefix}/{safe_call}/"
            f"{tag}-{int(time.time() * 1000)}.wav"
        )
        blob = _debug_empty_stt_client.bucket(
            _DEBUG_EMPTY_STT_BUCKET
        ).blob(object_name)
        blob.upload_from_string(buffer.getvalue(), content_type="audio/wav")
        logger.info(
            "DEBUG_AUDIO_CAPTURE call_id=%s gs://%s/%s bytes=%s",
            call_id,
            _DEBUG_EMPTY_STT_BUCKET,
            object_name,
            len(audio_bytes),
        )
    except Exception as exc:  # never let diagnostics affect the call
        logger.warning("DEBUG_AUDIO_CAPTURE failed call_id=%s: %s",
                       call_id, exc)


# --- Streaming-session watchdog -------------------------------------------
# During the 2026-09-11 13:30-14:30 IST degradation, streaming sessions that
# should close ~1.5s after half-close instead lived 60-137s (Google slow to
# flush and close). The lingerers piled onto the shared connections until new
# sessions could not consume audio at all (unheard_ms spanned whole
# utterances on LOCAL-9b05bec31e87). The turn logic had long since moved on
# via the batch fallback, so nothing was lost by the lingering -- except that
# it starved every session that came after. One watchdog thread cancels any
# session that outlives its welcome and logs a once-a-minute gauge so the
# next pile-up is visible while it forms.
# Rollback: VOXA_STT_STREAM_CLOSE_GRACE_S=0 disables the deadline (gauge
# stays).
STT_STREAM_CLOSE_GRACE_S = float(
    os.getenv("VOXA_STT_STREAM_CLOSE_GRACE_S", "8")
)
# Failsafe for a session that somehow never got finish(): no utterance
# legitimately runs this long (VAD hard-ends turns well before it).
STT_STREAM_MAX_LIFETIME_S = float(
    os.getenv("VOXA_STT_STREAM_MAX_LIFETIME_S", "45")
)
STT_STREAM_GAUGE_INTERVAL_S = float(
    os.getenv("VOXA_STT_STREAM_GAUGE_INTERVAL_S", "60")
)

_stt_stream_registry: "weakref.WeakSet[LiveStreamingRecognizer]" = (
    weakref.WeakSet()
)
_stt_stream_registry_lock = threading.Lock()
_stt_watchdog_started = False


def _stt_stream_expired(
    started_at: float,
    finished_at: float,
    now: float,
) -> bool:
    """Whether a still-open streaming session should be cancelled."""

    if (
        STT_STREAM_CLOSE_GRACE_S > 0
        and finished_at
        and now - finished_at > STT_STREAM_CLOSE_GRACE_S
    ):
        return True
    return (
        STT_STREAM_MAX_LIFETIME_S > 0
        and now - started_at > STT_STREAM_MAX_LIFETIME_S
    )


def _stt_watchdog_loop() -> None:  # pragma: no cover - thread loop
    last_gauge = 0.0
    while True:
        time.sleep(2.0)
        try:
            now = time.perf_counter()
            with _stt_stream_registry_lock:
                sessions = list(_stt_stream_registry)
            active = [s for s in sessions if not s.done()]
            for session in active:
                if _stt_stream_expired(
                    session.started_at, session.finished_at, now
                ):
                    session.cancel_stream("watchdog_deadline")
            if now - last_gauge >= STT_STREAM_GAUGE_INTERVAL_S:
                last_gauge = now
                oldest_s = (
                    max(now - s.started_at for s in active)
                    if active
                    else 0.0
                )
                logger.info(
                    "STT_STREAM_GAUGE active=%d pending_close=%d "
                    "oldest_s=%.1f",
                    len(active),
                    sum(1 for s in active if s.finished_at),
                    oldest_s,
                )
        except Exception:
            logger.exception("STT stream watchdog iteration failed")


def _ensure_stt_watchdog() -> None:
    global _stt_watchdog_started
    if _stt_watchdog_started:
        return
    with _stt_stream_registry_lock:
        if _stt_watchdog_started:
            return
        _stt_watchdog_started = True
    threading.Thread(
        target=_stt_watchdog_loop,
        name="voxa-stt-watchdog",
        daemon=True,
    ).start()


class LiveStreamingRecognizer:
    """One Google streaming-recognize session for one caller utterance."""

    def __init__(self, language: str, call_id: str = ""):
        self.language = normalize_language(language or "en-IN")
        self.call_id = str(call_id or "")
        self._audio_queue = queue.Queue(maxsize=600)
        self._done = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"voxa-stt-{int(time.time() * 1000)}",
            daemon=True,
        )
        self.final_transcript = ""
        self.interim_transcript = ""
        self.detected_language_code = ""
        self.error: Optional[Exception] = None
        self.started_at = time.perf_counter()
        # Set by finish(); the watchdog cancels sessions that stay open too
        # long after this (see the watchdog comment above).
        self.finished_at = 0.0
        self.deadline_cancelled = False
        self.model = ""
        self._responses: Any = None
        # Audio accounting, used to prove whether a transcript could have
        # covered the whole utterance. See unheard_ms().
        self.audio_bytes_fed = 0
        self.audio_bytes_sent = 0
        with _stt_stream_registry_lock:
            _stt_stream_registry.add(self)
        _ensure_stt_watchdog()

    def start(self) -> None:
        self._thread.start()

    def feed(self, audio_chunk: bytes) -> None:
        if not audio_chunk:
            return
        # Counted BEFORE the early returns below. Audio the recognizer never
        # received is exactly what makes a transcript incomplete, and both
        # ways of losing it matter: Google closing the stream while the
        # caller is still talking (self._done set, every later chunk
        # discarded here in silence) and a backed-up queue.
        self.audio_bytes_fed += len(audio_chunk)
        if self._done.is_set():
            return
        try:
            self._audio_queue.put(audio_chunk, timeout=0.25)
        except queue.Full:
            logger.warning(
                "Streaming STT queue is full; dropping one audio chunk"
            )
            return
        cost_meter.add(
            stt_stream_s=len(audio_chunk)
            / (LIVE_SAMPLE_RATE_HZ * LIVE_SAMPLE_WIDTH_BYTES)
        )

    def unheard_ms(self) -> float:
        """Utterance audio the recognizer provably never received.

        This is a measurement, not an inference from words per second, so it
        catches a truncation of any length -- including the marginal ones a
        word-rate rule reads as plausible speech. A small backlog can sit
        between the queue and the request generator when this is read, which
        is what LIVE_STT_UNHEARD_TOLERANCE_MS absorbs.
        """

        missing = self.audio_bytes_fed - self.audio_bytes_sent
        if missing <= 0:
            return 0.0
        return missing / (
            LIVE_SAMPLE_RATE_HZ * LIVE_SAMPLE_WIDTH_BYTES / 1000.0
        )

    def finish(self) -> None:
        if not self.finished_at:
            self.finished_at = time.perf_counter()
        if self._done.is_set():
            return
        try:
            self._audio_queue.put(None, timeout=0.25)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            self._audio_queue.put_nowait(None)

    def cancel_stream(self, reason: str) -> None:
        """Force-close a session that outlived its close grace.

        The turn that owned this session moved on long ago (batch fallback);
        the only thing a lingering session does is occupy a stream slot and
        starve the sessions after it. Cancelling is therefore safe: whatever
        transcript was already captured stands.
        """

        if self._done.is_set() or self.deadline_cancelled:
            return
        self.deadline_cancelled = True
        logger.warning(
            "STT_STREAM_DEADLINE_CANCEL call_id=%s reason=%s age_s=%.1f "
            "after_finish_s=%.1f",
            self.call_id,
            reason,
            time.perf_counter() - self.started_at,
            (time.perf_counter() - self.finished_at)
            if self.finished_at
            else -1.0,
        )
        responses = self._responses
        try:
            if responses is not None and hasattr(responses, "cancel"):
                responses.cancel()
        except Exception:
            pass
        # Unblock the request generator if it is still parked on the queue.
        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            pass

    def done(self) -> bool:
        """Whether the recognizer thread has already finished."""

        return self._done.is_set()

    def wait(self, timeout: float) -> str:
        transcript = (
            self.final_transcript
            or self.interim_transcript
            or ""
        ).strip()

        if transcript:
            return transcript

        self._done.wait(max(0.0, timeout))

        return (
            self.final_transcript
            or self.interim_transcript
            or ""
        ).strip()

    def wait_final(self, timeout: float) -> str:
        """The FINAL transcript, waiting for it even when an interim exists.

        wait() above returns the moment any text exists, which makes it
        useless for upgrading an interim: the interim is exactly what it
        would return. Waits on the recognizer finishing, then returns the
        final if one was delivered, and the empty string otherwise so the
        caller knows the interim is all there is.
        """

        final = str(self.final_transcript or "").strip()
        if final:
            return final

        self._done.wait(max(0.0, timeout))

        return str(self.final_transcript or "").strip()

    def _requests(self):
        while True:
            chunk = self._audio_queue.get()
            if chunk is None:
                return
            self.audio_bytes_sent += len(chunk)
            yield speech.StreamingRecognizeRequest(
                audio_content=chunk
            )

    def _v2_requests(self, model: str, location: str):
        yield cloud_speech.StreamingRecognizeRequest(
            recognizer=_stt_v2_recognizer(location),
            streaming_config=cloud_speech.StreamingRecognitionConfig(
                config=_stt_v2_config(model, self.language, location),
                streaming_features=(
                    cloud_speech.StreamingRecognitionFeatures(
                        interim_results=True
                    )
                ),
            ),
        )
        while True:
            chunk = self._audio_queue.get()
            if chunk is None:
                return
            self.audio_bytes_sent += len(chunk)
            yield cloud_speech.StreamingRecognizeRequest(audio=chunk)

    def _capture_result(
        self,
        result: Any,
        final_parts: List[str],
    ) -> bool:
        alternatives = getattr(result, "alternatives", None) or []
        if not alternatives:
            return False
        transcript = str(alternatives[0].transcript or "").strip()
        detected = str(
            getattr(result, "language_code", "") or ""
        ).strip()
        session_trusted = trusted_langs_for(self.language)
        if not transcript_is_clear(
            transcript,
            detected,
            session_trusted,
            STT_MIN_CLEAR_TOKENS,
        ):
            if transcript and not is_trusted_language(
                detected,
                session_trusted,
            ):
                logger.warning(
                    "STT_UNTRUSTED_LANGUAGE detected=%s transcript=%r",
                    detected,
                    transcript[:120],
                )
            return False
        if detected:
            self.detected_language_code = detected
        if bool(getattr(result, "is_final", False)):
            final_parts.append(transcript)
            self.final_transcript = " ".join(final_parts).strip()
        else:
            self.interim_transcript = transcript
        return True

    def _run_v1(self) -> None:
        languages = get_stt_languages(self.language)
        client = get_live_speech_client()
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=LIVE_SAMPLE_RATE_HZ,
            language_code=languages[0],
            alternative_language_codes=languages[1:],
            enable_automatic_punctuation=True,
            model=LIVE_STT_MODEL,
        )
        responses = client.streaming_recognize(
            config=speech.StreamingRecognitionConfig(
                config=config,
                interim_results=True,
                single_utterance=False,
            ),
            requests=self._requests(),
        )
        self._responses = responses
        final_parts: List[str] = []
        for response in responses:
            for result in response.results:
                self._capture_result(result, final_parts)

    def _run_v2(self) -> None:
        model, location, is_primary = _stt_active_target()
        # A stream cannot be replayed: its audio queue is consumed as it goes.
        # So a recognizer already known to refuse this language is skipped up
        # front rather than discovered again mid-utterance.
        usable = _stt_targets_for(self.language, mode="streaming")
        if language_stt_preferences(self.language, "streaming"):
            # This language has a proven streaming recognizer order; the env
            # primary demonstrably mishears it (chirp_2 turned Telugu into
            # Devanagari garble), so the preference head wins outright.
            model, location = usable[0]
            is_primary = (model, location) == (
                STT_V2_MODEL,
                STT_V2_LOCATION,
            )
        elif (model, location) not in usable:
            model, location = usable[0]
            is_primary = (model, location) == (
                STT_V2_MODEL,
                STT_V2_LOCATION,
            )
        self.model = model
        logger.info(
            "STT_ENGINE engine=v2 model=%s location=%s language_mode=%s",
            model,
            location,
            ",".join(
                language_codes_for(
                    model,
                    self.language,
                    STT_V2_AUTO_LANGUAGE_MODELS,
                    location=location,
                )
            ),
        )
        client = get_live_speech_v2_client(location)
        final_parts: List[str] = []
        accepted = False
        try:
            responses = client.streaming_recognize(
                requests=self._v2_requests(model, location)
            )
            self._responses = responses
            for response in responses:
                for result in response.results:
                    accepted = (
                        self._capture_result(result, final_parts)
                        or accepted
                    )
            if is_primary and accepted:
                _stt_mark_primary_ok()
        except Exception as exc:
            if self.deadline_cancelled:
                # Our own watchdog closed a lingering session. Not a
                # provider failure: the captured transcript (if any)
                # stands, and the primary must not enter cooldown for it.
                return
            if _is_stt_unsupported_target_error(exc):
                _stt_mark_target_unsupported(model, location, self.language)
            elif is_primary and _is_stt_failover_error(exc):
                _stt_mark_primary_failed()
            raise

    def _run(self) -> None:
        try:
            if STT_USE_V2 and speech_v2 is not None:
                self._run_v2()
            else:
                self._run_v1()
            elapsed_ms = round(
                (time.perf_counter() - self.started_at) * 1000,
                2,
            )
            logger.info(
                "LATENCY component=streaming_stt engine=%s call_id=%s "
                "language=%s detected_language=%s elapsed_ms=%.2f "
                "transcript=%r",
                "v2" if STT_USE_V2 and speech_v2 is not None else "v1",
                self.call_id,
                self.language,
                self.detected_language_code,
                elapsed_ms,
                (
                    self.final_transcript
                    or self.interim_transcript
                )[:160],
            )
        except Exception as exc:
            if self.deadline_cancelled:
                # v1 path (v2 swallows this inside _run_v2): the watchdog
                # cancelled a lingering session; not an error worth a
                # traceback in the logs.
                logger.info(
                    "Streaming STT session closed by watchdog call_id=%s",
                    self.call_id,
                )
            else:
                self.error = exc
                logger.exception(
                    "Google streaming STT failed engine=%s language=%s",
                    "v2" if STT_USE_V2 else "v1",
                    self.language,
                )
        finally:
            self._done.set()


def get_google_streaming_voice_name(language: str) -> str:
    normalized = normalize_language(language or "en-IN")
    env_suffix = normalized.replace("-", "_").upper()
    configured = os.getenv(
        f"GOOGLE_STREAMING_TTS_VOICE_{env_suffix}",
        "",
    ).strip()
    if configured:
        return configured
    # Same gender-aware lookup as every other TTS path. This used to
    # hardcode Aoede (female): a male-voice campaign played its prerecorded
    # greeting in Charon and then every live-synthesized turn in Aoede --
    # the caller on 2026-09-04 asked mid-call why the voice had changed
    # from male to female. It also disagreed with _stream_tts_cache_key,
    # which already keyed on the gender-aware name.
    return get_google_voice_name(normalized)


def build_streaming_synthesis_config(
    language: str,
) -> Any:
    """Build the explicit audio profile expected by FreeSWITCH playback."""

    normalized = normalize_language(language or "en-IN")
    return texttospeech.StreamingSynthesizeConfig(
        voice=texttospeech.VoiceSelectionParams(
            name=get_google_streaming_voice_name(normalized),
            language_code=normalized,
        ),
        # The FreeSWITCH stream leg, prerecorded WAVs, and STT all run at
        # LIVE_SAMPLE_RATE_HZ. Streaming TTS must match: 24 kHz PCM played
        # through the 16 kHz leg runs at ~0.67x, the deep "devil" voice.
        streaming_audio_config=texttospeech.StreamingAudioConfig(
            audio_encoding=texttospeech.AudioEncoding.PCM,
            sample_rate_hertz=LIVE_SAMPLE_RATE_HZ,
            speaking_rate=float(
                os.getenv("GOOGLE_TTS_SPEAKING_RATE", "0.94")
            ),
        ),
    )


def split_streaming_tts_text(
    text: str,
    max_chars: int = 260,
) -> List[str]:
    # Dashes are SPOKEN by Google TTS: "--" comes out as the word "minus".
    # On LOCAL-8fba13818cac (2026-09-11) the caller heard "माफ़ कीजिए
    # minus महंगाई, या बेरोज़गारी?" three times -- Gemini copies the dash
    # style from its own prompt example. A comma buys the same pause
    # without a spoken word. Word-internal single hyphens ("ठीक-ठाक")
    # are deliberately untouched. Only the speech path is cleaned; the
    # stored transcript keeps the model's original text.
    cleaned = re.sub(r"\s*(?:--+|—|–)\s*", ", ", str(text or ""))
    cleaned = re.sub(r",\s*,", ",", cleaned)
    cleaned = re.sub(r"^\s*,\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []

    sentences = re.split(
        r"(?<=[.!?।])\s+",
        cleaned,
    )
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        candidate = (
            f"{current} {sentence}".strip()
            if current
            else sentence.strip()
        )
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = sentence.strip()
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks


async def send_live_json(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    payload: Dict[str, Any],
) -> None:
    # A slow turn can outlive the call: on LOCAL-71402e8da370 (2026-09-16)
    # an 8s arbitration turn finished after the caller hung up and the send
    # sprayed three tracebacks. A dead socket is a normal end-of-call race,
    # not an error worth a stack trace.
    if websocket.client_state != WebSocketState.CONNECTED:
        return
    async with send_lock:
        try:
            await websocket.send_json(payload)
        except (WebSocketDisconnect, RuntimeError):
            return


def pcm_playout_ms(byte_count: int) -> float:
    """Playout duration of 16-bit mono PCM streamed at the live sample rate."""

    if byte_count <= 0:
        return 0.0
    return byte_count / (LIVE_SAMPLE_RATE_HZ * 2) * 1000.0


def queued_playout_ms(sent_bytes: int, streaming_started_at: float) -> float:
    """Audio still queued in FreeSWITCH once the last chunk has been sent.

    Chunks are pushed far faster than real time, so the controller cannot infer
    the remaining playout from when streaming finished. It has no progress
    signal either, so the terminal hangup needs this figure to avoid cutting a
    long closing line mid-sentence.
    """

    if sent_bytes <= 0 or not streaming_started_at:
        return 0.0
    elapsed_ms = (time.perf_counter() - streaming_started_at) * 1000.0
    return max(0.0, pcm_playout_ms(sent_bytes) - elapsed_ms)


# --- Paced outbound audio ---------------------------------------------------
# RCA 2026-09-11 (LOCAL-be05f7a1125b, LOCAL-9b05bec31e87 + QA one-way-audio
# cluster): during loaded hours callers stopped hearing the bot mid-call even
# though the server shipped every byte with zero websocket errors. Recordings
# prove FreeSWITCH never wrote the audio to the line. The tell inside
# LOCAL-be05f7a1125b: the live-synthesized greeting (drip-fed at Google's
# synthesis pace) was audible; every cached reply after it -- blasted into the
# websocket as one burst, e.g. 82 chunks / 8s of audio at once -- was silent.
# Pacing reproduces the drip that works: a prebuffer ships immediately so
# first-audio latency is untouched, the remainder goes at slightly faster
# than real time so the module's buffer never starves or floods. A paced turn
# also makes per-chunk cancel_event checks effective, so barge-in now stops
# unplayed audio instead of racing a fully shipped burst.
# Rollback: VOXA_TTS_SEND_PACE_FACTOR=0 restores burst sends.
try:
    TTS_SEND_PREBUFFER_MS = float(
        os.getenv("VOXA_TTS_SEND_PREBUFFER_MS", "800")
    )
except (TypeError, ValueError):
    TTS_SEND_PREBUFFER_MS = 800.0
try:
    TTS_SEND_PACE_FACTOR = float(os.getenv("VOXA_TTS_SEND_PACE_FACTOR", "0.8"))
except (TypeError, ValueError):
    TTS_SEND_PACE_FACTOR = 0.8


class PacedAudioSender:
    """Wall-clock governor for outbound audio chunks (one per playback)."""

    def __init__(self) -> None:
        self._audio_ms = 0.0
        self._started = 0.0

    def next_delay_s(self, chunk_byte_count: int, now: float) -> float:
        """Seconds to wait AFTER sending this chunk; 0 while prebuffering."""
        if TTS_SEND_PACE_FACTOR <= 0:
            return 0.0
        if not self._started:
            self._started = now
        self._audio_ms += pcm_playout_ms(chunk_byte_count)
        ahead_ms = self._audio_ms - TTS_SEND_PREBUFFER_MS
        if ahead_ms <= 0:
            return 0.0
        target = self._started + (ahead_ms * TTS_SEND_PACE_FACTOR) / 1000.0
        # Cap defensively; chunks are ~100ms so an honest delay is below it.
        return min(max(0.0, target - now), 0.5)

    async def gate(self, chunk_byte_count: int) -> None:
        delay = self.next_delay_s(chunk_byte_count, time.perf_counter())
        if delay > 0:
            await asyncio.sleep(delay)


async def stream_thinking_filler(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    call_id: str,
    language: str,
    situation: str,
    variant: int,
    cancel_event: threading.Event,
) -> None:
    """Cover an unavoidable model wait with a short holding line.

    No ``tts_complete`` is sent: this audio belongs to no turn, so the
    controller must not treat it as a turn's playback finishing. ``turn_id`` is
    left empty for the same reason -- the controller only overwrites its
    streaming turn when a non-empty one arrives.
    """

    # A WAV-playback call has no stream channel, and a WAV filler would queue
    # in front of the reply instead of being cut by it.
    if call_uses_wav_playback(call_id):
        return

    def build() -> bytes:
        return build_filler_pcm(
            language,
            situation,
            variant,
            LIVE_SAMPLE_RATE_HZ,
            lambda text, code: synthesize_live_wav_cached(
                text,
                code,
                get_google_voice_name(code),
            ),
            with_typing_bed=LIVE_THINKING_FILLER_KEYBOARD,
        )

    try:
        pcm = await asyncio.to_thread(build)
    except Exception:
        logger.exception(
            "Thinking filler synthesis failed: call_id=%s language=%s",
            call_id,
            language,
        )
        return

    if cancel_event.is_set():
        return

    started = time.perf_counter()
    chunk_bytes = 3200  # 100ms at 16-kHz mono LINEAR16.
    sequence = 0
    pacer = PacedAudioSender()
    for offset in range(0, len(pcm), chunk_bytes):
        if cancel_event.is_set():
            break
        sequence += 1
        chunk = pcm[offset : offset + chunk_bytes]
        await send_live_json(
            websocket,
            send_lock,
            {
                "type": "streamAudio",
                "data": {
                    "audioDataType": "raw",
                    "sampleRate": LIVE_SAMPLE_RATE_HZ,
                    "seq": sequence,
                    "call_id": call_id,
                    "turn_id": "",
                    "audioData": base64.b64encode(
                        chunk
                    ).decode("ascii"),
                },
            },
        )
        await pacer.gate(len(chunk))

    logger.info(
        "THINKING_FILLER call_id=%s language=%s situation=%s variant=%s "
        "chunks=%s audio_ms=%.2f send_ms=%.2f cancelled=%s keyboard=%s "
        "text=%r",
        call_id,
        language,
        situation,
        variant,
        sequence,
        len(pcm) / (LIVE_SAMPLE_RATE_HZ * 2) * 1000,
        round((time.perf_counter() - started) * 1000, 2),
        cancel_event.is_set(),
        LIVE_THINKING_FILLER_KEYBOARD,
        filler_line(language, situation, variant),
    )


def call_uses_wav_playback(call_id: str) -> bool:
    session = store.sessions.get(call_id)
    return bool(session is not None and session.answers.get("_wav_playback"))


async def send_wav_playback(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    call_id: str,
    result: Dict[str, Any],
    bot_text: str,
    turn_id: str,
    language: str,
    speech_segments: List[str],
    prerecorded_clips: Optional[List[bytes]],
    cached_pcm: Optional[bytes],
    cancel_event: threading.Event,
) -> float:
    """Send a whole line as one WAV to a call without a stream playback channel.

    Returns the line's playout milliseconds: the WAV lands at once, so all of
    it is still queued when this returns.
    """

    started = time.perf_counter()

    def build() -> Tuple[bytes, str]:
        if prerecorded_clips:
            return b"".join(wav_to_pcm(clip) for clip in prerecorded_clips), "prerecord"
        if cached_pcm is not None:
            return cached_pcm, "stream_cache"
        voice = get_google_voice_name(language)
        return b"".join(
            wav_to_pcm(wav) for wav in synthesize_segments_wav(speech_segments, language, voice)
        ), "sync_tts"

    pcm, tts_source = await asyncio.to_thread(build)
    if cancel_event.is_set() or not pcm:
        await send_live_json(
            websocket,
            send_lock,
            {
                "type": "tts_complete",
                "call_id": call_id,
                "turn_id": turn_id,
                "chunk_count": 0,
                "cancelled": cancel_event.is_set(),
                "failed": not pcm,
                "audio_ms": 0.0,
                "pending_playout_ms": 0.0,
            },
        )
        return 0.0

    await send_live_json(
        websocket,
        send_lock,
        {
            "type": "tts_fallback",
            "call_id": call_id,
            "turn_id": f"{turn_id}-wav" if turn_id else f"wav-{int(time.time() * 1000)}",
            "original_turn_id": turn_id,
            "stage": result.get("stage"),
            "action": result.get("action", "continue"),
            "transfer_destination": result.get("transfer_destination", ""),
            "hangup_cause": result.get("hangup_cause", "NORMAL_CLEARING"),
            "bot_text": bot_text,
            "reply_language": language,
            "detected_language": language,
            "audio_base64": base64.b64encode(_linear16_wav(pcm)).decode("ascii"),
            "audio_mime_type": "audio/wav",
            "audio_transport": "wav_playback",
            "tts_streaming": False,
            "tts_provider": tts_source,
        },
    )
    audio_ms = pcm_playout_ms(len(pcm))
    logger.info(
        "LATENCY component=tts_total call_id=%s language=%s tts_ms=%.2f "
        "tts_source=%s transport=wav_playback audio_ms=%.2f segments=%s",
        call_id,
        language,
        (time.perf_counter() - started) * 1000,
        tts_source,
        audio_ms,
        len(prerecorded_clips) if prerecorded_clips else len(speech_segments),
    )
    return audio_ms


async def stream_live_tts(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    call_id: str,
    result: Dict[str, Any],
    cancel_event: threading.Event,
) -> float:
    """Stream TTS to FreeSWITCH; fall back to a complete WAV if startup fails.

    Returns the milliseconds of audio still queued in FreeSWITCH at the
    moment sending finished. Chunks are pushed faster than real time, so
    "task done" is NOT "caller heard the line" -- on Lalit's test calls
    (LOCAL-d37a01c8285c 2026-09-12, LOCAL-76da54ce0e8b same day) the idle
    clock started at send-complete and nudged him mid-question five times.
    The idle loop adds this figure so its clock starts when the caller can
    actually begin to answer.
    """

    bot_text = str(result.get("bot_text") or "").strip()
    turn_id = str(result.get("turn_id") or "").strip()
    language = normalize_language(
        result.get("reply_language")
        or result.get("detected_language")
        or "en-IN"
    )

    if not bot_text:
        await send_live_json(
            websocket,
            send_lock,
            {
                "type": "tts_complete",
                "call_id": call_id,
                "turn_id": turn_id,
                "chunk_count": 0,
                "cancelled": False,
                "failed": False,
                "audio_ms": 0.0,
                "pending_playout_ms": 0.0,
            },
        )
        return 0.0

    # A reply is often an answer joined to the pending stage prompt. Audio is
    # cached per part, so resolve each part instead of hashing the composite,
    # which is never a stored object.
    speech_segments = [
        str(part).strip()
        for part in (result.get("speech_segments") or [])
        if str(part or "").strip()
    ] or [bot_text]

    def load_segment_clips() -> Optional[List[bytes]]:
        # All-or-nothing: a partial hit still needs live synthesis for the
        # remainder, so leave those replies on the streaming path.
        session = store.get_session(call_id)
        clips: List[bytes] = []
        for part in speech_segments:
            clip = load_prerecorded_wav(
                session.campaign_id,
                part,
                language,
            )
            if not clip:
                return None
            clips.append(clip)
        return clips

    try:
        prerecorded_clips = await asyncio.to_thread(load_segment_clips)
    except Exception:
        prerecorded_clips = None
        logger.exception(
            "Prerecorded audio lookup failed: call_id=%s turn_id=%s",
            call_id,
            turn_id,
        )

    tts_source = "prerecord"
    cached_pcm = None
    if not prerecorded_clips:
        cached_pcm = stream_tts_cache_get(bot_text, language)
        if cached_pcm is not None:
            prerecorded_clips = None
            tts_source = "stream_cache"

    if call_uses_wav_playback(call_id):
        return await send_wav_playback(
            websocket,
            send_lock,
            call_id,
            result,
            bot_text,
            turn_id,
            language,
            speech_segments,
            prerecorded_clips,
            cached_pcm,
            cancel_event,
        )

    if prerecorded_clips or tts_source == "stream_cache":
        try:
            if prerecorded_clips:
                pcm = b"".join(
                    wav_to_pcm(clip) for clip in prerecorded_clips
                )
            else:
                pcm = cached_pcm
            chunk_bytes = 3200  # 100ms at 16-kHz mono LINEAR16.
            sequence = 0
            sent_bytes = 0
            streaming_started_at = 0.0
            pacer = PacedAudioSender()
            for offset in range(0, len(pcm), chunk_bytes):
                if cancel_event.is_set():
                    break
                sequence += 1
                chunk = pcm[offset : offset + chunk_bytes]
                if not streaming_started_at:
                    streaming_started_at = time.perf_counter()
                await send_live_json(
                    websocket,
                    send_lock,
                    {
                        "type": "streamAudio",
                        "data": {
                            "audioDataType": "raw",
                            "sampleRate": LIVE_SAMPLE_RATE_HZ,
                            "seq": sequence,
                            "call_id": call_id,
                            "turn_id": turn_id,
                            "audioData": base64.b64encode(
                                chunk
                            ).decode("ascii"),
                        },
                    },
                )
                sent_bytes += len(chunk)
                await pacer.gate(len(chunk))
            logger.info(
                "LATENCY component=tts_total call_id=%s language=%s "
                "tts_ms=0.00 tts_source=%s chunks=%s audio_bytes=%s "
                "segments=%s",
                call_id,
                language,
                tts_source,
                sequence,
                len(pcm),
                len(prerecorded_clips) if prerecorded_clips else 1,
            )
            pending_ms = queued_playout_ms(
                sent_bytes, streaming_started_at
            )
            await send_live_json(
                websocket,
                send_lock,
                {
                    "type": "tts_complete",
                    "call_id": call_id,
                    "turn_id": turn_id,
                    "chunk_count": sequence,
                    "cancelled": cancel_event.is_set(),
                    "failed": False,
                    "tts_source": tts_source,
                    "audio_ms": round(pcm_playout_ms(sent_bytes), 2),
                    "pending_playout_ms": round(pending_ms, 2),
                },
            )
            return pending_ms
        except Exception:
            logger.exception(
                "Cached audio playback failed; falling back to live TTS: "
                "call_id=%s turn_id=%s",
                call_id,
                turn_id,
            )

    loop = asyncio.get_running_loop()
    output_queue: asyncio.Queue = asyncio.Queue()
    started_at = time.perf_counter()

    def worker() -> None:
        try:
            client = get_live_tts_client()
            streaming_config = build_streaming_synthesis_config(language)

            def requests():
                yield texttospeech.StreamingSynthesizeRequest(
                    streaming_config=streaming_config
                )
                for text_chunk in split_streaming_tts_text(bot_text):
                    if cancel_event.is_set():
                        return
                    # Raw thread: the cost contextvar does not propagate
                    # here, so attribute explicitly. Every chunk submitted
                    # to Google is billed, even if the turn is cancelled
                    # mid-stream.
                    cost_meter.add(call_id, tts_chars=len(text_chunk))
                    yield texttospeech.StreamingSynthesizeRequest(
                        input=texttospeech.StreamingSynthesisInput(
                            text=text_chunk
                        )
                    )

            first_chunk = True
            for response in client.streaming_synthesize(requests()):
                if cancel_event.is_set():
                    break

                audio = bytes(response.audio_content or b"")
                if not audio:
                    continue

                if first_chunk:
                    first_chunk = False
                    first_audio_ms = round(
                        (time.perf_counter() - started_at) * 1000,
                        2,
                    )
                    logger.info(
                        "LATENCY component=streaming_tts_first_audio "
                        "call_id=%s turn_id=%s language=%s "
                        "first_audio_ms=%.2f tts_source=live",
                        call_id,
                        turn_id,
                        language,
                        first_audio_ms,
                    )

                loop.call_soon_threadsafe(
                    output_queue.put_nowait,
                    ("audio", audio),
                )
        except Exception as exc:
            logger.exception(
                "Google streaming TTS failed: "
                "call_id=%s turn_id=%s language=%s",
                call_id,
                turn_id,
                language,
            )
            loop.call_soon_threadsafe(
                output_queue.put_nowait,
                ("error", str(exc)[:300]),
            )
        finally:
            loop.call_soon_threadsafe(
                output_queue.put_nowait,
                ("done", None),
            )

    threading.Thread(
        target=worker,
        name=f"voxa-tts-{turn_id or call_id}",
        daemon=True,
    ).start()

    sequence = 0
    error_message = ""
    sent_bytes = 0
    streaming_started_at = 0.0
    collected_pcm: List[bytes] = []
    pacer = PacedAudioSender()

    while True:
        kind, payload = await output_queue.get()

        if kind == "audio":
            if cancel_event.is_set():
                continue

            sequence += 1
            if not streaming_started_at:
                streaming_started_at = time.perf_counter()
            await send_live_json(
                websocket,
                send_lock,
                {
                    "type": "streamAudio",
                    "data": {
                        "audioDataType": "raw",
                        "sampleRate": LIVE_SAMPLE_RATE_HZ,
                        "seq": sequence,
                        "call_id": call_id,
                        "turn_id": turn_id,
                        "audioData": base64.b64encode(
                            payload
                        ).decode("ascii"),
                    },
                },
            )
            sent_bytes += len(payload)
            collected_pcm.append(payload)
            await pacer.gate(len(payload))
            continue

        if kind == "error":
            error_message = str(payload or "streaming TTS failed")
            continue

        break

    # A fully delivered stream is reusable: the next identical reply plays
    # from memory at zero provider cost. Cancelled or failed streams are
    # partial audio and must never be cached.
    if (
        collected_pcm
        and not cancel_event.is_set()
        and not error_message
    ):
        stream_tts_cache_put(bot_text, language, b"".join(collected_pcm))

    # Use the existing WAV path only if streaming failed before sending audio.
    if (
        error_message
        and sequence == 0
        and not cancel_event.is_set()
    ):
        try:
            fallback_voice = get_google_voice_name(language)
            fallback_wav = await asyncio.to_thread(
                synthesize_live_wav_cached,
                bot_text,
                language,
                fallback_voice,
            )
            fallback_turn_id = (
                f"{turn_id}-fallback"
                if turn_id
                else f"fallback-{int(time.time() * 1000)}"
            )

            await send_live_json(
                websocket,
                send_lock,
                {
                    "type": "tts_fallback",
                    "call_id": call_id,
                    "turn_id": fallback_turn_id,
                    "original_turn_id": turn_id,
                    "stage": result.get("stage"),
                    "action": result.get("action", "continue"),
                    "transfer_destination": result.get(
                        "transfer_destination",
                        "",
                    ),
                    "hangup_cause": result.get(
                        "hangup_cause",
                        "NORMAL_CLEARING",
                    ),
                    "bot_text": bot_text,
                    "reply_language": language,
                    "detected_language": language,
                    "audio_base64": base64.b64encode(
                        fallback_wav
                    ).decode("ascii"),
                    "audio_mime_type": "audio/wav",
                    "audio_transport": "wav_fallback",
                    "tts_streaming": False,
                    "tts_provider": "google_sync_fallback",
                    "streaming_error": error_message,
                },
            )
            logger.warning(
                "Streaming TTS fell back to WAV: "
                "call_id=%s turn_id=%s error=%s",
                call_id,
                turn_id,
                error_message,
            )
            tts_session = store.sessions.get(call_id)
            if tts_session is not None:
                annotate_transcript_turn(
                    tts_session,
                    "TTS",
                    "recovered",
                    "Streaming TTS failed, but synchronous WAV fallback "
                    f"succeeded: {error_message[:160]}",
                    speaker="BOT",
                )
                mirror_live_call(call_id, "tts_fallback")
            # The whole WAV lands at once, so everything is still queued;
            # the text-length estimate is the best available figure.
            return estimated_playback_seconds(bot_text) * 1000.0
        except Exception as fallback_exc:
            logger.exception(
                "Streaming and fallback TTS both failed: "
                "call_id=%s turn_id=%s",
                call_id,
                turn_id,
            )
            error_message = (
                f"{error_message}; fallback failed: "
                f"{str(fallback_exc)[:200]}"
            )

    total_ms = round(
        (time.perf_counter() - started_at) * 1000,
        2,
    )
    logger.info(
        "LATENCY component=streaming_tts_total "
        "call_id=%s turn_id=%s language=%s "
        "total_ms=%.2f chunks=%s cancelled=%s failed=%s tts_source=live",
        call_id,
        turn_id,
        language,
        total_ms,
        sequence,
        cancel_event.is_set(),
        bool(error_message),
    )

    pending_ms = queued_playout_ms(sent_bytes, streaming_started_at)
    if error_message:
        tts_session = store.sessions.get(call_id)
        if tts_session is not None:
            annotate_transcript_turn(
                tts_session,
                "TTS",
                "error",
                "TTS delivery failed or was incomplete: "
                f"{error_message[:200]}",
                speaker="BOT",
            )
            mirror_live_call(call_id, "tts_error")
    await send_live_json(
        websocket,
        send_lock,
        {
            "type": "tts_complete",
            "call_id": call_id,
            "turn_id": turn_id,
            "chunk_count": sequence,
            "cancelled": cancel_event.is_set(),
            "failed": bool(error_message),
            "error": error_message,
            "tts_source": "live",
            "audio_ms": round(pcm_playout_ms(sent_bytes), 2),
            "pending_playout_ms": round(pending_ms, 2),
        },
    )
    return pending_ms


def process_live_transcript(
    call_id: str,
    transcript: str,
) -> Dict[str, Any]:
    """Run campaign logic from an already-streamed final transcript."""

    turn_lock = get_live_turn_lock(call_id)

    with turn_lock:
        session = store.get_session(call_id)
        current_language = normalize_language(
            session.preferred_language
            or "en-IN"
        )
        transcript = str(transcript or "").strip()

        if not transcript:
            return {
                "type": "turn_result",
                "call_id": call_id,
                "turn_id": live_turn_id(session),
                "stage": session.stage,
                "transcript": "",
                "customer_text": "",
                "intent": "silence",
                "action": "continue",
                "bot_text": "",
                "audio_url": "",
                "audio_base64": "",
                "audio_transport": "none",
                "tts_streaming": False,
                "reply_language": current_language,
                "detected_language": current_language,
            }

        hold_until = float(
            session.answers.pop("_hold_until_epoch", 0.0) or 0.0
        )
        if hold_until:
            session.answers.pop("_hold_requested_seconds", None)
            session.answers.pop("_hold_stage", None)
            session.answers.pop("_hold_resume_text", None)
            logger.info(
                "CALLER_HOLD_CANCELLED call_id=%s reason=caller_returned "
                "remaining_s=%.1f",
                call_id,
                max(0.0, hold_until - time.time()),
            )

        logger.info(
            "Processing streamed transcript: "
            "call_id=%s language=%s transcript=%r",
            call_id,
            current_language,
            transcript,
        )

        response = engine.handle_turn(
            call_id,
            transcript,
        )

        reply_language = normalize_language(
            response.get("reply_language")
            or response.get("requested_language")
            or session.preferred_language
            or current_language
        )
        session.preferred_language = reply_language

        response["transcript"] = transcript
        response["customer_text"] = transcript

        if not response.get("localized_by_engine"):
            response["bot_text"] = translate_text(
                str(response.get("bot_text") or ""),
                reply_language,
            )

        response["content_language"] = (
            response.get("content_language")
            or reply_language
        )
        response["reply_language"] = reply_language
        response["detected_language"] = reply_language

        result = normalize_live_action(response)
        sync_last_bot_turn(session, str(result.get("bot_text") or ""))
        result["type"] = "turn_result"
        result["turn_id"] = live_turn_id(session)
        result["audio_url"] = ""
        result["audio_base64"] = ""
        result["audio_mime_type"] = ""
        result["tts_provider"] = (
            "google_streaming"
            if str(result.get("bot_text") or "").strip()
            else "none"
        )
        result["audio_transport"] = (
            "websocket_stream"
            if str(result.get("bot_text") or "").strip()
            else "none"
        )
        result["tts_streaming"] = bool(
            str(result.get("bot_text") or "").strip()
        )
        result["voice"] = (
            get_google_streaming_voice_name(
                reply_language
            )
            if result["tts_streaming"]
            else ""
        )

        logger.info(
            "Completed streamed turn: "
            "call_id=%s stage=%s action=%s "
            "language=%s transcript=%r",
            call_id,
            result.get("stage"),
            result.get("action"),
            reply_language,
            transcript,
        )

        return result


def caller_hold_remaining_seconds(
    session: Any,
    now_epoch: Optional[float] = None,
) -> float:
    """Positive while an explicit caller-requested hold is active."""

    until = float(
        getattr(session, "answers", {}).get("_hold_until_epoch", 0.0)
        or 0.0
    )
    if until <= 0:
        return 0.0
    return max(0.0, until - (time.time() if now_epoch is None else now_epoch))


def consume_hold_resume_text(session: Any) -> str:
    """Clear a due hold and return the saved question to resume."""

    answers = getattr(session, "answers", {})
    text = str(answers.pop("_hold_resume_text", "") or "").strip()
    answers.pop("_hold_until_epoch", None)
    answers.pop("_hold_requested_seconds", None)
    answers.pop("_hold_stage", None)
    return text


def process_live_utterance(
    call_id: str,
    audio_bytes: bytes,
    base_url: str,
    stream_token: str,
) -> Dict[str, Any]:
    """Batch fallback retained for safety if streaming STT fails."""

    session = store.get_session(call_id)
    current_language = normalize_language(
        session.preferred_language
        or "en-IN"
    )
    transcript = transcribe_live_linear16(
        audio_bytes,
        current_language,
    )
    return process_live_transcript(
        call_id,
        transcript,
    )


# --- Audio arbitration fallback ---------------------------------------------
# RCA 2026-09-12 (LOCAL-428ac26ff267): trunk shredding delivers 200-400ms of a
# spoken word and the text path then fails in one of two ways. chirp_2
# hallucinated 'हेलो' from a 240ms shred of "खराब" (answered with the
# hello-ladder), and heard "बालचंद" where the caller said "बीजेपी" -- his
# next line was "मैंने बोला बीजेपी बीजेपी". Replaying those exact buffers
# through Gemini flash with the stage's CLOSED answer set returned
# kharab/bjp/samanya/behtar correctly (probe scripts/_probe_audio_llm.py,
# 5/5 with a 256-token thinking budget and an enum-constrained response).
#
# So when the text path has demonstrably failed -- the engine asked a
# clarification, ran its noise audio-checkin, or a short-voiced bare "हेलो"
# matched social_greeting at a menu stage -- the utterance AUDIO is sent to
# the model with the stage question and choice ids. It may only answer from
# that closed set or UNCLEAR. A choice re-runs the turn with that choice's
# canonical phrase; UNCLEAR, timeout, or any failure keeps today's reply, so
# the bounded re-ask ladders are unchanged. Rollback:
# LIVE_AUDIO_ARBITRATION=false.
LIVE_AUDIO_ARBITRATION = (
    os.getenv("LIVE_AUDIO_ARBITRATION", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
LIVE_AUDIO_ARB_TIMEOUT_SECONDS = float(
    os.getenv("LIVE_AUDIO_ARB_TIMEOUT_SECONDS", "6.0")
)
LIVE_AUDIO_ARB_MAX_PER_CALL = int(
    os.getenv("LIVE_AUDIO_ARB_MAX_PER_CALL", "4")
)
LIVE_GEMINI_STT_MAX_PER_CALL = int(
    os.getenv("LIVE_GEMINI_STT_MAX_PER_CALL", "6")
)
# Audio requests take ~2.4s on asia-south1 (2026-10-09), so the text calls'
# 2.5s first-try cutoff would abandon half of them just before they answer.
LIVE_AUDIO_MODEL_FIRST_TRY_MS = int(
    os.getenv("LIVE_AUDIO_MODEL_FIRST_TRY_MS", "4000")
)
# Transcription is raced instead: with a 4s first try the global retry could
# never land inside the rescue's 3s wait, and on the 2026-10-13 gate Gemini
# missed that wait often enough to be skipped on 149 rescues. flash@asia-south1
# transcribes a turn in p50 1.4s / p90 2.2s idle, so past this the same request
# also goes to GEMINI_VERTEX_RETRY_LOCATION and the first answer is used.
LIVE_AUDIO_MODEL_HEDGE_MS = int(
    os.getenv("LIVE_AUDIO_MODEL_HEDGE_MS", "1800")
)
# A genuine "can I hear you" hello is also short, so this threshold does not
# try to separate the two: a real hello simply comes back UNCLEAR from the
# closed set and the original social_greeting reply stands. Measured on
# 2026-09-12 calls: hallucinated hellos carried 160-220ms of voice, genuine
# answers 340-900ms.
LIVE_AUDIO_ARB_MAX_HELLO_VOICED_MS = float(
    os.getenv("LIVE_AUDIO_ARB_MAX_HELLO_VOICED_MS", "400")
)
# Below this the audio holds too little to choose an option from: on
# 2026-10-09 a 120ms "यस!" came back "mehangai" (LOCAL-9da7f4d1ca44), and
# 140ms came back haan_tay_hai from a caller whose next words were "नहीं
# नहीं, वो सब तो टाइम-टाइम का बात है" (LOCAL-4acc09427860). The shreds it was
# built to recover carried 200-280ms.
LIVE_AUDIO_ARB_MIN_VOICED_MS = float(
    os.getenv("LIVE_AUDIO_ARB_MIN_VOICED_MS", "200")
)

_HELLO_CLASS_TOKENS = {
    "हेलो", "हैलो", "हलो", "हेल्लो", "hello", "helo", "hallo", "hullo",
}
_YES_NO_CHOICES = {"affirm", "negate", "callback"}

_AUDIO_PHONETIC_REPAIR_PROMPT = """A Hindi phone recognizer returned:
ORIGINAL: {original}

One acoustically similar candidate is:
CORRECTED: {corrected}

Listen to the attached caller audio and reply with exactly ORIGINAL or
CORRECTED. Choose only by what was spoken; do not infer the desired survey
answer."""

_AUDIO_ARB_PROMPT = """You are verifying a phone survey answer. The surveyor asked (in Hindi):
"{question}"

The attached audio is the caller's answer on a bad telephone line; it may
be a clipped fragment of a word. Decide which option the caller said.

The options (id: spoken forms):
{options}

Reply with JSON: "heard" is exactly what the caller said, transcribed
verbatim in Devanagari (do not substitute an option's wording); "choice"
is one id from the set, or UNCLEAR.

Rules: choose an option only if the caller actually said it or its clear
equivalent; if the audio is a greeting, a "go on", an unrelated remark, or
could match none or several options, choice is UNCLEAR."""

_audio_arb_client: Any = None
_audio_arb_client_lock = threading.Lock()


def _audio_arb_genai_client() -> Any:
    global _audio_arb_client
    if types is None:
        return None
    with _audio_arb_client_lock:
        if _audio_arb_client is None:
            _audio_arb_client = make_gemini_client()
        return _audio_arb_client


def phonetic_repair_candidate(
    transcript: str,
    stage_def: Dict[str, Any],
) -> str:
    """A narrowly-scoped candidate for known Hindi STT minimal pairs."""

    original = str(transcript or "").strip()
    if not original:
        return ""
    stage_text = " ".join(
        [
            str(stage_def.get("bot") or ""),
            *[
                str(phrase)
                for choice in (stage_def.get("choices") or {}).values()
                for phrase in (choice or {}).get("phrases") or []
            ],
        ]
    )
    stage_value = engine_clean_text(stage_text)
    tokens = set(engine_clean_text(original).split())

    if "दुष्ट" in tokens and "संतुष्ट" in stage_value:
        return original.replace("दुष्ट", "संतुष्ट")

    if "पार्टी" in stage_value:
        party_repairs = {
            "छोड़ूंगा": "चुनूंगा",
            "छोडूंगा": "चुनूंगा",
            "छोड़ूंगी": "चुनूंगी",
            "छोडूंगी": "चुनूंगी",
        }
        for heard, corrected in party_repairs.items():
            if heard in tokens:
                return original.replace(heard, corrected)
    return ""


async def maybe_repair_phonetic_transcript(
    call_id: str,
    transcript: str,
    audio_bytes: bytes,
    stage_def: Dict[str, Any],
) -> str:
    """Use audio only to choose between a known STT minimal-pair ambiguity."""

    corrected = phonetic_repair_candidate(transcript, stage_def)
    if not corrected or not LIVE_AUDIO_ARBITRATION or not audio_bytes:
        return transcript

    with live_calls_lock:
        state = live_calls.get(call_id)
    if state is None:
        return transcript
    used = int(state.stats.get("audio_arbitrations", 0))
    if used >= LIVE_AUDIO_ARB_MAX_PER_CALL:
        return transcript
    state.stats["audio_arbitrations"] = used + 1

    def choose() -> str:
        client = _audio_arb_genai_client()
        if client is None:
            return ""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(LIVE_SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(LIVE_SAMPLE_RATE_HZ)
            wav_file.writeframes(audio_bytes)
        response = live_generate_content(
            client,
            model=os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
            contents=[
                _AUDIO_PHONETIC_REPAIR_PROMPT.format(
                    original=transcript,
                    corrected=corrected,
                ),
                types.Part.from_bytes(
                    data=buffer.getvalue(),
                    mime_type="audio/wav",
                ),
            ],
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=64,
                response_mime_type="text/x.enum",
                response_schema={
                    "type": "STRING",
                    "enum": ["ORIGINAL", "CORRECTED"],
                },
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
            first_try_ms=LIVE_AUDIO_MODEL_FIRST_TRY_MS,
        )
        return str(response.text or "").strip()

    started = time.perf_counter()
    try:
        verdict = await asyncio.wait_for(
            asyncio.to_thread(choose),
            timeout=LIVE_AUDIO_ARB_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning(
            "AUDIO_PHONETIC_REPAIR failed call_id=%s: %s",
            call_id,
            exc,
        )
        return transcript
    applied = verdict == "CORRECTED"
    logger.info(
        "AUDIO_PHONETIC_REPAIR call_id=%s verdict=%s applied=%s "
        "elapsed_ms=%.0f original=%r corrected=%r",
        call_id,
        verdict or "none",
        applied,
        (time.perf_counter() - started) * 1000.0,
        transcript[:80],
        corrected[:80],
    )
    return corrected if applied else transcript


def audio_arbitration_trigger(
    source: str,
    intent: str,
    transcript: str,
    voiced_ms: float,
    stage_def: Dict[str, Any],
) -> str:
    """Which failure class earned this turn an audio look, if any.

    Only turns whose text path is measurably wrong 90-100% of the time may
    trigger (see the tradeoff analysis, 2026-09-12): confident local matches
    must keep their ~10ms path, or every call gets slower for nothing.
    """

    choices = stage_def.get("choices") or {}
    if len(choices) < 2:
        return ""
    if source == "stage_clarification" and voiced_ms >= LIVE_AUDIO_ARB_MIN_VOICED_MS:
        return "clarification"
    # The model re-asking a short reply is the same failure: on
    # LOCAL-a35cf0f3ca18 (2026-10-10) "अच्छी है" reached STT as "सी है",
    # "ई है", "की है" and was re-asked three times, then stored as no answer.
    if (
        source == "gemini"
        and intent == "gemini_grounded_answer"
        and voiced_ms >= LIVE_AUDIO_ARB_MIN_VOICED_MS
        and 0 < len(engine_clean_text(transcript).split()) <= 3
    ):
        return "model_reask"
    if (
        source == "noise_policy"
        and intent == "audio_checkin"
        and voiced_ms >= LIVE_AUDIO_ARB_MIN_VOICED_MS
    ):
        return "noise_checkin"
    # A hello is how nearly every caller answers the greeting and consent
    # lines, and at a yes/no question the hello-ladder already re-asks it.
    # Sending each one to the model cost 3-5s of silence on 2026-10-08
    # (rev 00317) -- long enough that callers said "हेलो" again.
    if source == "universal_intent" and intent == "social_greeting" and not (
        set(choices) <= _YES_NO_CHOICES
    ):
        tokens = engine_clean_text(transcript).split()
        if (
            tokens
            and len(tokens) <= 2
            and all(token in _HELLO_CLASS_TOKENS for token in tokens)
            and 0 < voiced_ms <= LIVE_AUDIO_ARB_MAX_HELLO_VOICED_MS
        ):
            return "hello_fragment"
    return ""


def confirm_audio_verdict(
    stage_def: Dict[str, Any], heard: str, choice: str,
) -> str:
    """The model's choice only if its own transcription selects it locally.

    A bare closed-set verdict carried no evidence, and on the 2026-10-09
    batches it filed "बोलिए" as bilkul_asantusht, "सबने बढ़िया काम करे" as
    akhilesh_yadav and "आप वोट की बात कर रहे हैं ना" as tay_karna_baki_hai.
    """

    if choice not in (stage_def.get("choices") or {}):
        return "UNCLEAR"
    match = detect_stage_choice(stage_def, heard)
    if match and match.get("choice") == choice:
        return choice
    return "UNCLEAR"


def heard_shares_a_word(transcript: str, heard: str) -> bool:
    """Whether STT and the audio model agree on at least one content word."""

    stt_words = set(engine_clean_text(transcript).split())
    heard_words = set(engine_clean_text(heard).split())
    return bool((stt_words & heard_words) - _FUNCTION_WORD_TOKENS)


_AUDIO_TRANSCRIBE_PROMPT = (
    "Transcribe this Hindi phone-call utterance verbatim in Devanagari. "
    "Output only the words spoken, nothing else. If there is no speech, "
    "output an empty string."
)
# gemini-3.5-flash sometimes answers a near-silent turn with "00:00".
_TIMESTAMP_ONLY = re.compile(r"^(?:\d{1,2}:\d{2}(?::\d{2})?[\s,.।]*)+$")


def _linear16_wav(audio_bytes: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(LIVE_SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(LIVE_SAMPLE_RATE_HZ)
        wav_file.writeframes(audio_bytes)
    return buffer.getvalue()


def transcribe_turn_audio(audio_bytes: bytes) -> Optional[str]:
    """What Gemini hears in the turn, told nothing about the question.

    None when the model cannot be reached, "" when it hears no speech.
    Listing the options in the prompt made the model pick one: on
    LOCAL-ec676127ba21 (2026-10-10) Lalit's "हेलो" came back as "खराब" and
    law_and_order was stored from his "हाँ जी" to the offer. Told only to
    transcribe, gemini-2.5-flash heard "हेलो" -- and also "किसी और को",
    "पचास ऊपर" and "हां जी" on the four other turns chirp_3 got wrong.
    """

    client = _audio_arb_genai_client()
    if client is None or not audio_bytes:
        return None
    response = live_generate_content_hedged(
        client,
        model=os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
        contents=[
            types.Part.from_bytes(
                data=_linear16_wav(audio_bytes), mime_type="audio/wav"
            ),
            _AUDIO_TRANSCRIBE_PROMPT,
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=200,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
        hedge_after_ms=LIVE_AUDIO_MODEL_HEDGE_MS,
        first_try_ms=LIVE_AUDIO_MODEL_FIRST_TRY_MS,
    )
    heard = str(response.text or "").strip().strip('"').strip()
    return "" if _TIMESTAMP_ONLY.match(heard) else heard


def arbitrate_stage_answer_audio(
    audio_bytes: bytes,
    stage_def: Dict[str, Any],
) -> Tuple[str, str]:
    """(answer id or UNCLEAR, what the model heard); '' when it cannot run.

    The model only transcribes; the local matcher decides what the words
    answer, exactly as it does for STT text.
    """

    heard = transcribe_turn_audio(audio_bytes)
    if heard is None:
        return "", ""
    choices = stage_def.get("choices") or {}
    match = detect_stage_choice(stage_def, heard) if heard else None
    verdict = "UNCLEAR"
    if match:
        verdict = next(
            (
                str(raw) for raw in choices
                if str(raw) == str(match.get("choice"))
                or canonical_intent(str(raw)) == match.get("intent")
            ),
            "UNCLEAR",
        )
    logger.info(
        "AUDIO_ARB_EVIDENCE capture=%s heard=%r verdict=%s",
        stage_def.get("capture") or "", heard[:80], verdict,
    )
    return verdict, heard


async def maybe_audio_arbitrate(
    call_id: str,
    result: Dict[str, Any],
    transcript: str,
    audio_bytes: bytes,
    voiced_ms: float,
) -> Dict[str, Any]:
    """Re-run the turn from audio when the text path failed; else no-op."""

    if not LIVE_AUDIO_ARBITRATION:
        result["_audio_fallback"] = {
            "status": "disabled",
            "message": "Gemini audio fallback is disabled.",
        }
        return result
    if not audio_bytes:
        result["_audio_fallback"] = {
            "status": "not_available",
            "message": "Gemini audio fallback had no buffered audio.",
        }
        return result

    stage = str(result.get("stage") or "")
    stage_def: Dict[str, Any] = {}
    try:
        session = store.get_session(call_id)
        stage_def = (
            store.get_campaign(session.campaign_id)
            .config.get("stages", {})
            .get(stage)
            or {}
        )
    except Exception:
        result["_audio_fallback"] = {
            "status": "not_available",
            "message": "Gemini audio fallback could not load the stage.",
        }
        return result

    reason = audio_arbitration_trigger(
        str(result.get("source") or ""),
        str(result.get("intent") or ""),
        transcript,
        voiced_ms,
        stage_def,
    )
    if not reason:
        route_source = str(result.get("source") or "")
        result["_audio_fallback"] = {
            "status": "not_triggered",
            "message": (
                "Gemini audio fallback was not triggered because the text "
                f"route was accepted as {route_source or 'confident'}."
            ),
        }
        return result

    with live_calls_lock:
        state = live_calls.get(call_id)
    if state is None:
        result["_audio_fallback"] = {
            "status": "not_available",
            "message": "Gemini audio fallback had no live-call state.",
        }
        return result
    used = int(state.stats.get("audio_arbitrations", 0))
    if used >= LIVE_AUDIO_ARB_MAX_PER_CALL:
        result["_audio_fallback"] = {
            "status": "skipped",
            "message": "Gemini audio fallback call budget was exhausted.",
        }
        return result
    state.stats["audio_arbitrations"] = used + 1

    arb_started = time.perf_counter()
    fallback_error = ""
    heard = ""
    try:
        verdict, heard = await asyncio.wait_for(
            asyncio.to_thread(
                arbitrate_stage_answer_audio, audio_bytes, stage_def
            ),
            timeout=LIVE_AUDIO_ARB_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        verdict = ""
        fallback_error = "Gemini audio fallback timed out."
    except Exception as exc:
        logger.warning(
            "AUDIO_ARB failed call_id=%s stage=%s: %s",
            call_id, stage, exc,
        )
        verdict = ""
        fallback_error = (
            "Gemini audio fallback failed: "
            f"{type(exc).__name__}: {str(exc)[:160]}"
        )
    arb_ms = round((time.perf_counter() - arb_started) * 1000, 2)

    choices = stage_def.get("choices") or {}
    phrases = (
        (choices.get(verdict) or {}).get("phrases")
        if verdict and verdict != "UNCLEAR"
        else None
    )
    logger.info(
        "AUDIO_ARB call_id=%s stage=%s reason=%s verdict=%s arb_ms=%.0f "
        "voiced_ms=%.0f transcript=%r applied=%s",
        call_id, stage, reason, verdict or "none", arb_ms, voiced_ms,
        transcript[:80], bool(phrases),
    )
    if not phrases:
        # UNCLEAR / timeout / error: the engine's reply (clarification,
        # checkin, or hello-ladder) stands, with its existing bounds.
        result["_audio_fallback"] = {
            "status": "error" if fallback_error else "unclear",
            "message": fallback_error or (
                "Gemini audio fallback was attempted but returned UNCLEAR."
            ),
        }
        return result

    # When STT and the audio model share no word, one of them invented it,
    # so put the option back to the caller instead of filing it. On
    # LOCAL-7b4005403c19 (2026-10-10) STT heard "सबका", the model "योगी", and
    # the recording has "टाइम बताएगा": cm_preference was stored as Yogi.
    # A yes to the offer is captured by the engine's confirmed_offer path.
    if not heard_shares_a_word(transcript, heard):
        label = next(
            (
                str(p) for p in phrases
                if any("\u0900" <= ch <= "\u097f" for ch in str(p))
            ),
            str(phrases[0]),
        )
        offer = f"माफ़ कीजिए, {label}?"
        superseded_bot = str(result.get("bot_text") or "")
        try:
            session = store.get_session(call_id)
            session.last_bot_text = offer
            for entry in reversed(session.transcript):
                if (
                    str(entry.get("speaker") or "").upper() == "BOT"
                    and str(entry.get("text") or "") == superseded_bot
                ):
                    entry["text"] = offer
                    entry["intent"] = "audio_offer_confirm"
                    entry["source"] = "audio_offer"
                    break
        except Exception:
            pass
        logger.info(
            "AUDIO_ARB_CONFIRM call_id=%s stage=%s verdict=%s heard=%r "
            "transcript=%r",
            call_id, stage, verdict, heard[:80], transcript[:80],
        )
        result.update({
            "intent": "audio_offer_confirm",
            "source": "audio_offer",
            "bot_text": offer,
            "speech_segments": [offer],
            "_audio_fallback": {
                "status": "confirm",
                "message": (
                    "Gemini audio fallback heard the closed-set answer "
                    f"{verdict} but STT disagreed; asking the caller."
                ),
            },
        })
        return result

    # The superseded exchange (the shredded customer text and the
    # clarification/check-in the caller will never hear, because this
    # rerun's reply replaces it before anything plays) must not stay in
    # the session transcript: on LOCAL-1abc7e664dd2 (2026-09-16) the
    # dashboard showed "आपकी आवाज़ साफ़ नहीं आ रही है" lines that
    # arbitration had already superseded, and the client read them as the
    # bot repeatedly blaming a clear speaker. The raw STT text survives in
    # the AUDIO_ARB log line. Holding lines recorded around the pair did
    # play, so they stay.
    try:
        session = store.get_session(call_id)
        superseded_bot = str(result.get("bot_text") or "")
        tail = session.transcript
        spoken = [
            i for i, entry in enumerate(tail)
            if entry.get("source") != "thinking_filler"
        ]
        if (
            len(spoken) >= 2
            and str(tail[spoken[-1]].get("speaker") or "").upper() == "BOT"
            and str(tail[spoken[-1]].get("text") or "") == superseded_bot
            and str(tail[spoken[-2]].get("speaker") or "").upper()
            == "CUSTOMER"
        ):
            del tail[spoken[-1]]
            del tail[spoken[-2]]
    except Exception:
        pass

    rerun = await asyncio.to_thread(
        process_live_transcript, call_id, str(phrases[0])
    )
    # The wire-level transcript stays what STT heard; the substitution is
    # visible in the AUDIO_ARB log line and the session's turn records.
    rerun["transcript"] = transcript
    rerun["_audio_fallback"] = {
        "status": "applied",
        "message": (
            "Gemini audio fallback replaced the failed text route with "
            f"the closed-set answer {verdict}."
        ),
    }
    return rerun


# --- Answer verification ----------------------------------------------------
# Arbitration above only looks at turns whose text path failed. A turn whose
# text path succeeded and stored a wrong answer went unchecked: on
# 2026-10-15 "अरे, सुनाओ ना" was filed as a refusal and a ringtone's
# "बीजेपी Tring Tring" advanced a stage. Gemini transcribes the utterance
# in parallel with STT and the engine (see app/answer_verify.py for what
# counts as a conflict); the model is only waited for up to
# LIVE_ANSWER_VERIFY_WAIT_MS past the engine result, so a slow region costs
# at most that and never changes what was stored.
#
# Off by default: on the 2026-10-15 11:17 IST batch (20 live calls) the
# hedged audio reads competed with the text replies for the same Gemini
# model -- engine p95 went 1.6s -> 6.6s, 25 turns waited >5s, and 8 of 12
# reads were late anyway. Turn on with LIVE_ANSWER_VERIFY=true once the
# reads have their own capacity (or restrict them with
# LIVE_ANSWER_VERIFY_MAX_VOICED_MS=700 to the short bursts that hallucinate).
LIVE_ANSWER_VERIFY = (
    os.getenv("LIVE_ANSWER_VERIFY", "false").strip().lower()
    in {"1", "true", "yes", "on"}
)
LIVE_ANSWER_VERIFY_WAIT_MS = float(
    os.getenv("LIVE_ANSWER_VERIFY_WAIT_MS", "1500")
)
LIVE_ANSWER_VERIFY_MAX_PER_CALL = int(
    os.getenv("LIVE_ANSWER_VERIFY_MAX_PER_CALL", "10")
)
# Long answers are not where polarity flips and invented words happen, and
# they take the model longest to transcribe.
LIVE_ANSWER_VERIFY_MAX_VOICED_MS = float(
    os.getenv("LIVE_ANSWER_VERIFY_MAX_VOICED_MS", "6000")
)
# Above this much voice a silent reading from the model is the less likely
# of the two to be right.
LIVE_ANSWER_VERIFY_NOTHING_MAX_VOICED_MS = float(
    os.getenv("LIVE_ANSWER_VERIFY_NOTHING_MAX_VOICED_MS", "700")
)


def start_answer_verification(
    state: LiveCallState,
    audio_bytes: bytes,
    voiced_ms: float,
    stage: str,
    stage_def: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Begin transcribing the utterance for a cross-check, or None."""

    if not LIVE_ANSWER_VERIFY or not audio_bytes:
        return None
    if len(stage_def.get("choices") or {}) < 2:
        return None
    if not (
        LIVE_AUDIO_ARB_MIN_VOICED_MS
        <= voiced_ms
        <= LIVE_ANSWER_VERIFY_MAX_VOICED_MS
    ):
        return None
    used = int(state.stats.get("answer_verifications", 0))
    if used >= LIVE_ANSWER_VERIFY_MAX_PER_CALL:
        return None
    state.stats["answer_verifications"] = used + 1
    task = asyncio.create_task(
        asyncio.to_thread(transcribe_turn_audio, audio_bytes)
    )
    # A read that arrives after the wait budget is never awaited again; take
    # its exception so asyncio does not log it as never retrieved.
    task.add_done_callback(
        lambda done: done.cancelled() or done.exception()
    )
    return {
        "task": task,
        "started": time.perf_counter(),
        "stage": stage,
        "stage_def": stage_def,
    }


async def maybe_verify_stored_answer(
    state: LiveCallState,
    result: Dict[str, Any],
    transcript: str,
    pre_turn_state: Dict[str, Any],
    verification: Optional[Dict[str, Any]],
    voiced_ms: float,
) -> Dict[str, Any]:
    """Cross-check an answer this turn stored; put a conflict back to the caller."""

    if verification is None or result.get("end_call"):
        return result
    call_id = state.call_id
    session = store.get_session(call_id)
    stage = str(pre_turn_state.get("stage") or "")
    if stage != verification["stage"]:
        return result
    if not stage_answer_stored(pre_turn_state["answers"], session.answers):
        return result
    stage_def = verification["stage_def"]
    stored = answer_verify.stored_choice_id(stage_def, result.get("intent"))
    if not stored:
        return result

    remaining = (
        LIVE_ANSWER_VERIFY_WAIT_MS / 1000.0
        - (time.perf_counter() - verification["started"])
    )
    try:
        heard = await asyncio.wait_for(
            asyncio.shield(verification["task"]),
            timeout=max(0.05, remaining),
        )
    except asyncio.TimeoutError:
        logger.info(
            "ANSWER_VERIFY call_id=%s stage=%s stored=%s verdict=late "
            "waited_ms=%.0f",
            call_id, stage, stored,
            (time.perf_counter() - verification["started"]) * 1000.0,
        )
        return result
    except Exception as exc:
        logger.warning(
            "ANSWER_VERIFY failed call_id=%s stage=%s: %s", call_id, stage, exc,
        )
        return result

    verdict = answer_verify.verification_verdict(
        stage_def, stored, transcript, heard, voiced_ms,
        nothing_max_voiced_ms=LIVE_ANSWER_VERIFY_NOTHING_MAX_VOICED_MS,
    )
    logger.info(
        "ANSWER_VERIFY call_id=%s stage=%s stored=%s verdict=%s detail=%s "
        "elapsed_ms=%.0f voiced_ms=%.0f transcript=%r heard=%r",
        call_id, stage, stored, verdict.kind, verdict.detail,
        (time.perf_counter() - verification["started"]) * 1000.0,
        voiced_ms, transcript[:80], (heard or "")[:80],
    )
    if verdict.kind in {"agree", "keep"}:
        return result

    confirmed = state.stats.setdefault("answer_verify_confirmed_stages", [])
    if verdict.kind != "nothing_heard" and stage in confirmed:
        # Asked back once already at this stage: the caller's second
        # answer stands, whatever the model makes of it.
        return result

    rollback_unspoken_reply(session, pre_turn_state)
    if verdict.kind == "nothing_heard":
        result["_answer_verify"] = "nothing_heard"
        return result

    confirmed.append(stage)
    last_question = str(pre_turn_state.get("last_bot_text") or "").strip()
    if answer_verify.is_yes_no_stage(stage_def) and last_question:
        offer = f"माफ़ कीजिए, मैं ठीक से सुन नहीं पाई। {last_question}"
    else:
        offer = f"माफ़ कीजिए, {answer_verify.choice_label(stage_def, stored)}?"
    session.last_bot_text = offer
    record_system_turn(session, offer, "answer_verify_confirm", "answer_verify")
    result.update({
        "stage": stage,
        "intent": "answer_verify_confirm",
        "source": "answer_verify",
        "action": "listen",
        "end_call": False,
        "transfer_required": False,
        "bot_text": offer,
        "speech_segments": [offer],
        "audio_url": "",
        "audio_base64": "",
        "_answer_verify": verdict.kind,
    })
    return result


def validate_live_token(call_id: str, token: str) -> LiveCallState:
    with live_calls_lock:
        state = live_calls.get(call_id)

    if state is not None:
        if state.ended:
            raise HTTPException(
                status_code=410, detail="Live call has ended"
            )
        if time.time() > state.expires_at:
            raise HTTPException(
                status_code=401, detail="Live-call token has expired"
            )
        if not token or not (
            secrets.compare_digest(token, state.stream_token)
            or _parse_stream_token(call_id, token) > 0
        ):
            raise HTTPException(
                status_code=401, detail="Invalid live-call token"
            )
        return state

    # Unknown locally: with multiple instances the call may have been
    # started elsewhere. A verified HMAC token plus the persisted session
    # is sufficient to adopt it here.
    expiry = _parse_stream_token(call_id, token)
    if expiry <= 0:
        raise HTTPException(
            status_code=404, detail="Live call was not found"
        )
    if time.time() > expiry:
        raise HTTPException(
            status_code=401, detail="Live-call token has expired"
        )
    if call_id not in store.sessions and not restore_live_session(call_id):
        raise HTTPException(
            status_code=404, detail="Live call session was not found"
        )
    if store.sessions[call_id].ended:
        raise HTTPException(status_code=410, detail="Live call has ended")
    return adopt_live_call(call_id, token, expiry)


def validate_api_key_value(x_api_key: Optional[str]) -> None:
    if not CLIENT_API_KEY:
        if REQUIRE_CLIENT_API_KEY:
            raise HTTPException(
                status_code=503,
                detail="VOXA_CLIENT_API_KEY is not configured on the campaign service.",
            )
        return

    if not x_api_key or not secrets.compare_digest(x_api_key, CLIENT_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")


# -------------------------------------------------------------------------
# Startup campaign loading
# -------------------------------------------------------------------------

@app.on_event("startup")
async def start_live_call_sweeper() -> None:
    asyncio.create_task(live_call_sweeper())


# Every turn's STT, engine and TTS work runs through asyncio.to_thread, i.e.
# the loop's default executor, which Python sizes at min(32, cpus + 4): 12
# threads on an 8-vCPU instance serving 40 calls. Those threads mostly wait
# on Google, and each turn holds one for 1-7s, so under load the pool
# saturated and queueing inflated stt_ms and engine_ms together (p50 4.4s /
# p90 13s on 2026-10-17 16:30 IST, all instances alike). Size it for the
# instance's call concurrency instead. Rollback: LIVE_WORKER_THREADS=0.
LIVE_WORKER_THREADS = int(os.getenv("LIVE_WORKER_THREADS", "96"))


@app.on_event("startup")
async def size_default_executor() -> None:
    if LIVE_WORKER_THREADS <= 0:
        return
    asyncio.get_running_loop().set_default_executor(
        concurrent.futures.ThreadPoolExecutor(
            max_workers=LIVE_WORKER_THREADS, thread_name_prefix="live-worker",
        )
    )
    logger.info("Default executor sized to %s threads", LIVE_WORKER_THREADS)


@app.on_event("startup")
def load_campaigns() -> None:
    """
    Load both:

    1. Previously compiled dynamic campaigns.
    2. Preloaded YAML/YML campaigns.
    """

    # Pull durable Cloud Storage records into the local instance cache.
    try:
        synced_count = campaign_storage.sync_latest_to_local()
        if synced_count:
            logger.info(
                "Synchronized %s compiled campaigns from Cloud Storage.",
                synced_count,
            )
    except Exception as exc:
        if REQUIRE_CLOUD_STORAGE:
            raise RuntimeError(
                "Could not load campaigns from Cloud Storage."
            ) from exc

        logger.warning(
            "Cloud campaign synchronization failed: %r",
            exc,
        )

    # Restore dynamically generated campaigns first.
    compiled_paths = [
        *COMPILED_CAMPAIGN_DIR.glob("*.yaml"),
        *COMPILED_CAMPAIGN_DIR.glob("*.yml"),
        *COMPILED_CAMPAIGN_DIR.glob("*.json"),
    ]

    for path in sorted(compiled_paths):
        try:
            restore_compiled_campaign(
                path
            )

        except Exception as exc:
            logger.warning(
                "Could not restore campaign %s: %r",
                path,
                exc,
            )

    # Load preconfigured campaigns.
    for pattern in (
        "*.yaml",
        "*.yml",
    ):
        for path in sorted(
            CAMPAIGN_DIR.glob(
                pattern
            )
        ):
            try:
                script = path.read_text(
                    encoding="utf-8"
                )

                parsed = (
                    yaml.safe_load(
                        script
                    )
                    or {}
                )

                if not isinstance(
                    parsed,
                    dict,
                ):
                    parsed = {}

                campaign_id = str(
                    parsed.get(
                        "campaign_id"
                    )
                    or path.stem.upper()
                ).strip()

                campaign_name = str(
                    parsed.get(
                        "campaign_name"
                    )
                    or path.stem.replace(
                        "_",
                        " ",
                    ).title()
                ).strip()

                # A persisted dynamic campaign with the same ID takes priority.
                if campaign_id in store.campaigns:
                    continue

                campaign, _ = upsert_or_reuse_campaign(
                    campaign_id=campaign_id,
                    campaign_name=campaign_name,
                    campaign_script=script,
                    status=str(parsed.get("status") or "APPROVED"),
                    source_filename=path.name,
                )

                # Preloaded YAML is already manually structured.
                campaign.config[
                    "campaign_source"
                ] = "preloaded"

            except Exception as exc:
                logger.warning(
                    "Could not load preloaded campaign %s: %r",
                    path,
                    exc,
                )


# -------------------------------------------------------------------------
# Basic endpoints
# -------------------------------------------------------------------------

@app.get(
    "/",
    response_class=HTMLResponse,
)
def index():
    return FileResponse(
        STATIC_DIR
        / "index.html"
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "campaign_count": len(
            store.campaigns
        ),
        "campaigns_loaded": list(
            store.campaigns.keys()
        ),
        "document_support": {
            "docx": DocxDocument is not None,
            "xlsx": load_workbook is not None,
            "pdf": PdfReader is not None,
        },
        "stt_available": (
            speech_v2 is not None
            if STT_USE_V2
            else speech is not None
        ),
        "stt": {
            "engine": "v2" if STT_USE_V2 else "v1",
            "model": STT_V2_MODEL if STT_USE_V2 else LIVE_STT_MODEL,
            "location": STT_V2_LOCATION if STT_USE_V2 else "global",
            # The codes actually requested, not the model's capability. This
            # read "auto" whenever the model COULD open-set detect, while
            # open-set has been off by default since language_codes_for was
            # written -- so it reported auto on calls running a pinned pair,
            # and hid which languages a turn could come back in.
            "language_mode": ",".join(
                language_codes_for(
                    STT_V2_MODEL,
                    "hi-IN",
                    STT_V2_AUTO_LANGUAGE_MODELS,
                    location=STT_V2_LOCATION,
                )
            ),
            "fallback_model": (
                STT_V2_FALLBACK_MODEL if STT_USE_V2 else ""
            ),
            "fallback_location": (
                STT_V2_FALLBACK_LOCATION if STT_USE_V2 else ""
            ),
        },
        "tts_available": texttospeech is not None,
        "live_audio_enabled": True,
        # Active, not resident. This used to be len(live_calls), which counted
        # every call since container start because ended calls were never
        # removed, so a 7-call test reported 175 live.
        "live_call_count": sum(
            1 for state in list(live_calls.values()) if not state.ended
        ),
        "live_calls_resident": len(live_calls),
        "live_call_endpoints": {
            "start": "/api/v1/calls/start",
            "media": "/api/v1/calls/{call_id}/media",
            "event": "/api/v1/calls/{call_id}/event",
            "end": "/api/v1/calls/{call_id}/end",
            "audio": "/api/v1/calls/{call_id}/audio/{turn_id}",
        },
        "campaign_compile_api": (
            "/api/v1/campaigns/compile"
        ),
        "campaign_storage": campaign_storage.health(),
        "compiled_campaign_cache": str(
            COMPILED_CAMPAIGN_DIR
        ),
        "client_api_key_required": bool(
            CLIENT_API_KEY
            or REQUIRE_CLIENT_API_KEY
        ),
        "auto_approve_valid_campaigns": (
            AUTO_APPROVE_VALID_CAMPAIGNS
        ),
        "audio_build": {
            "prewarm_enabled": VOXA_TTS_PREWARM,
            "gcs_cache_enabled": VOXA_AUDIO_CACHE_GCS,
            "queue_configured": bool(
                VOXA_AUDIO_BUILD_QUEUE
                and VOXA_AUDIO_BUILD_URL
                and VOXA_AUDIO_BUILD_TOKEN
            ),
        },
        "routing": {
            "auto_language_mirror": VOXA_AUTO_LANG_MIRROR,
            "language_switch_min_turns": LIVE_LANGUAGE_SWITCH_MIN_TURNS,
            "sense_shadow": VOXA_SENSE_SHADOW,
            "sense_live": VOXA_SENSE_LIVE,
        },
    }


@app.post("/internal/campaigns/{campaign_id}/build-audio")
def build_campaign_audio_api(
    campaign_id: str,
    x_audio_build_token: Optional[str] = Header(
        default=None,
        alias="X-Audio-Build-Token",
    ),
):
    if (
        not VOXA_AUDIO_BUILD_TOKEN
        or not x_audio_build_token
        or not secrets.compare_digest(
            x_audio_build_token,
            VOXA_AUDIO_BUILD_TOKEN,
        )
    ):
        raise HTTPException(status_code=401, detail="Invalid audio build token.")
    try:
        return build_campaign_audio(campaign_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        # Non-2xx makes Cloud Tasks retry according to queue policy.
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# -------------------------------------------------------------------------
# FreeSWITCH real-time call APIs
# -------------------------------------------------------------------------

@app.post(
    "/api/v1/calls/start",
    dependencies=[Depends(verify_client_api_key)],
)
def start_live_call(
    req: LiveCallStartRequest,
    request: Request,
):
    """Create a campaign session and return the greeting plus media URL."""

    # Load shedding. On 2026-09-02 the dialer ignored its schedule and blasted
    # ~10,000 dials in 8 minutes; the backend happily created 1,622 sessions
    # while the FreeSWITCH VM (4 vCPU, load avg 18) could not move audio for
    # them, so 1,584 real people answered into ~96 seconds of silence. A fast
    # 503 here makes the telephony layer drop the call at connect instead --
    # a missed call is recoverable, dead air to a citizen is not. The cap is
    # sized to the AUDIO path (the VM), not to this service.
    if MAX_LIVE_CALLS > 0:
        active_now = sum(
            1 for state in list(live_calls.values()) if not state.ended
        )
        if active_now >= MAX_LIVE_CALLS:
            logger.warning(
                "LIVE_CALL_SHED active=%d cap=%d campaign=%s",
                active_now,
                MAX_LIVE_CALLS,
                req.campaign_id,
            )
            raise HTTPException(
                status_code=503,
                detail=(
                    f"At live-call capacity ({active_now}/{MAX_LIVE_CALLS}); "
                    "retry shortly."
                ),
            )

    resolved_campaign_id = resolve_live_campaign_id(req.campaign_id)
    if resolved_campaign_id is None:
        raise HTTPException(
            status_code=404,
            detail=f"Campaign '{req.campaign_id}' not found",
        )
    req.campaign_id = resolved_campaign_id
    campaign = store.get_campaign(resolved_campaign_id)

    if campaign.status != "APPROVED":
        raise HTTPException(
            status_code=409,
            detail=(
                f"Campaign {req.campaign_id} is {campaign.status}. "
                "Only APPROVED campaigns can receive live calls."
            ),
        )

    validation = validate_compiled_campaign(
        campaign.config
    )

    if validation["live_blocking_errors"]:
        raise HTTPException(
            status_code=409,
            detail={
                "message": (
                    "Campaign is approved but its compiled YAML "
                    "is not safe for a live call."
                ),
                "campaign_id": req.campaign_id,
                "validation_errors": validation["live_blocking_errors"],
            },
        )

    if validation["depth_errors"]:
        logger.warning(
            "CAMPAIGN_DEPTH_SHORTFALL campaign_id=%s score=%s errors=%s",
            req.campaign_id,
            validation["compile_depth_score"],
            validation["depth_errors"],
        )

    language = normalize_language(
        req.language
        or campaign.config.get("default_language", "en-IN")
    )
    variables = dict(req.variables or {})
    variables.update({
        "campaign_name": req.campaign_name or campaign.campaign_name,
        "caller_number": req.caller_number,
        "destination_number": req.destination_number,
        "freeswitch_uuid": req.freeswitch_uuid,
    })

    # Empty-value fallbacks and confirm-stage skipping moved into
    # store.start_session (campaign_engine), which is the only place where
    # req.customer_name, campaign customer_variables and SIP variables are
    # all merged. Checking here on the raw SIP dict wrongly flagged
    # customer_name as missing on 2026-09-02 test calls (it travels as a
    # separate request field), which skipped the greeting stage entirely.

    session = store.start_session(
        campaign_id=req.campaign_id,
        customer_id=req.customer_id,
        customer_name=req.customer_name,
        variables=variables,
        preferred_language=language,
    )

    token_expires_at = time.time() + LIVE_STREAM_TOKEN_TTL_SECONDS
    token = make_stream_token(session.call_id, token_expires_at)
    state = LiveCallState(
        call_id=session.call_id,
        freeswitch_uuid=req.freeswitch_uuid,
        campaign_id=req.campaign_id,
        stream_token=token,
        expires_at=token_expires_at,
    )
    # A controller that dies mid-call never posts /end, so reaping only on end
    # would let abandoned calls accumulate. Starting a call is the one moment
    # this service is guaranteed to be running and is cheap to piggyback on.
    reap_finished_live_calls()

    with live_calls_lock:
        live_calls[session.call_id] = state

    base_url = external_base_url(request)
    stream_url = (
        f"{websocket_base_url(base_url)}"
        f"/api/v1/calls/{session.call_id}/media?token={token}"
    )

    try:
        response = engine.start_call(session)
        response["campaign_status"] = campaign.status
        result = attach_live_tts(
            response,
            session.call_id,
            base_url,
            token,
        )
        # Kept on the session, not the instance: the media WebSocket may
        # land on another instance (see the persist below).
        session.answers["_greeting_audio_ms"] = float(result.get("audio_ms") or 0)
        # The controller sets this when every mod_audio_stream playback
        # channel is taken; streamed audio for this call would be dropped.
        if str(req.telephony.get("playback") or "").lower() == "wav":
            session.answers["_wav_playback"] = True
            logger.info(
                "WAV_PLAYBACK call_id=%s freeswitch_uuid=%s",
                session.call_id,
                req.freeswitch_uuid,
            )
    except Exception:
        with live_calls_lock:
            live_calls.pop(session.call_id, None)
        store.sessions.pop(session.call_id, None)
        logger.exception("Could not start live call %s", req.freeswitch_uuid)
        raise HTTPException(
            status_code=503,
            detail="Could not create the live voice session.",
        )

    # Synchronous persist: the WebSocket may land on another instance within
    # a second of this response, so the session must already be readable.
    try:
        backend = state_store.get_state_store()
        if backend is not None:
            backend.put("sessions", session.call_id, asdict(session))
    except Exception:
        logger.warning(
            "Initial session persist failed for %s (multi-instance "
            "adoption unavailable for this call)",
            session.call_id,
            exc_info=True,
        )

    # Mirror at start, not only at stream-connect: calls that die before
    # any media event (e.g. greeting playback failure on the controller)
    # were otherwise invisible on the dashboard and in post-hoc audits.
    mirror_live_call(session.call_id, "started")

    result["stream_url"] = stream_url
    result["freeswitch_uuid"] = req.freeswitch_uuid
    return result



@app.websocket("/api/v1/calls/{call_id}/media")
async def live_call_media(
    websocket: WebSocket,
    call_id: str,
    token: str = "",
):
    """Full-duplex caller audio, streaming STT, and streaming TTS."""

    try:
        state = validate_live_token(call_id, token)
        store.get_session(call_id)
    except (HTTPException, KeyError):
        await websocket.close(code=4401)
        return

    await websocket.accept()
    state.websocket_connected = True
    state.last_event = "stream_connected"
    # Bind this task (and everything it spawns, including to_thread work)
    # to the call so provider usage lands on the right cost accumulator
    # and TTS speaks in the campaign's configured voice gender.
    cost_meter.set_current_call(call_id)
    bind_call_voice(state.campaign_id)
    # Campaign creation option: when off, caller speech never cuts bot
    # audio; normal turn-taking after playback is unaffected.
    barge_in_enabled = campaign_barge_in_enabled(state.campaign_id)
    mirror_live_call(call_id, "stream_connected")

    send_lock = asyncio.Lock()
    speech_detector = CallerSpeechDetector()
    prebuffer = bytearray()
    prebuffer_seconds = max(0.05, LIVE_AUDIO_PREBUFFER_MS / 1000.0)
    prebuffer_limit = int(
        LIVE_SAMPLE_RATE_HZ
        * LIVE_SAMPLE_WIDTH_BYTES
        * prebuffer_seconds
    )
    utterance = bytearray()
    speaking = False
    voiced_ms = 0.0
    silence_ms = 0.0
    total_ms = 0.0
    speech_start_sent = False
    empty_stt_retries = 0
    # Consecutive capped, mostly voiced, wordless utterances (television,
    # music, IVR on the line). See utterance_is_continuous_audio.
    continuous_audio_strikes = 0
    recognizer: Optional[LiveStreamingRecognizer] = None
    tts_task: Optional[asyncio.Task] = None
    tts_cancel_event: Optional[threading.Event] = None
    filler_task: Optional[asyncio.Task] = None
    filler_cancel_event: Optional[threading.Event] = None
    filler_variant = 0
    # When the last holding line played. A human says "एक क्षण" once and then
    # simply pauses; the bot said it before nearly every question of the UP
    # survey (client, 2026-09-10) because most turns cross the 1s delay while
    # Gemini classifies the route. A recent filler raises this turn's bar to
    # the repeat delay instead: a ~2s natural pause needs no cover, and only
    # a genuinely slow turn earns the line again.
    last_filler_at: Optional[float] = None
    fillers_played = 0
    # Barge-in V2 state. connected_at anchors the greeting grace window (the
    # greeting plays on FreeSWITCH with no backend TTS task, so wall time is
    # the only signal). bot_audio_started_at anchors the per-turn grace.
    connected_at = time.perf_counter()
    bot_audio_started_at = 0.0
    # How far into the current bot line the utterance opened, or None when
    # the bot was quiet. Feeds the delivery gate for speech that did NOT cut
    # the line (see LAGGING_SPEECH below).
    utterance_into_line_ms: Optional[float] = None
    # Where in that line the option list begins (0 when unknown).
    utterance_line_options_ms = 0.0
    barge_run_ms = 0.0
    barge_rejects_logged: set = set()
    # Consecutive wordless discards; reset by any utterance that reaches STT.
    wordless_streak = 0
    # Consecutive junk-text discards (see NOISE_TEXT_DISCARD below).
    noise_text_streak = 0
    # This line has returned the bot's own voice (see LIVE_ECHO_LATCH).
    echo_latched = False
    # A stage answer held back because the caller kept talking (see
    # LIVE_TURN_HOLD_ANSWER): text, voiced_ms, audio, transcript_len.
    held_turn: Optional[Dict[str, Any]] = None
    # When the greeting is asked again after an absorbed hello; 0 = never.
    greeting_reask_at = 0.0
    # When the pending question's options are re-asked after a dropped
    # lagging utterance; 0 = never. Cleared by any new speech.
    lagging_reask_at = 0.0
    lagging_reasks = 0
    # Pause that ends a turn once STT has words. A caller who cuts a fresh
    # question in its first moments was still finishing his previous answer
    # (LOCAL-71290f40b387, 2026-10-08: four question restarts in one call),
    # so from then on this call waits the full LIVE_VAD_SILENCE_MS.
    early_silence_ms = LIVE_VAD_EARLY_SILENCE_MS
    # Last (stage, early, interim text) the silence budgets were worked out
    # for, and those budgets.
    silence_budget_key: Any = None
    silence_budget: Tuple[float, float] = (
        float(early_silence_ms), float(LIVE_VAD_SILENCE_MS),
    )

    def current_stage_def() -> Dict[str, Any]:
        """Definition of the stage the caller is answering, or {}."""
        try:
            session = store.get_session(call_id)
            return (
                store.get_campaign(session.campaign_id)
                .config.get("stages", {})
                .get(session.stage)
                or {}
            )
        except Exception:
            return {}

    # Stage at which the faint-speech line was last spoken (once per stage).
    faint_line_stage = ""
    # The turn result whose audio is currently streaming, and the one a
    # confirmed barge-in cut. A false barge (utterance dissolved as noise)
    # re-speaks interrupted_line instead of leaving half a sentence.
    active_tts_result: Optional[Dict[str, Any]] = None
    interrupted_line: Optional[Dict[str, Any]] = None
    # When the current reply line stops playing on FreeSWITCH. Audio is sent
    # faster than real time, so a finished send is not a finished line.
    bot_line_until = 0.0
    # Audio is read off the socket by inbound_pump, so caller speech is seen
    # as it arrives even while a turn is resolving.
    inbound: asyncio.Queue = asyncio.Queue()
    resume_tracker = CallerResumeTracker(CallerSpeechDetector())
    chunk_arrived_at = time.perf_counter()
    barge_resumes = 0
    utterance_start_run = 0
    # False until the caller's first utterance has been processed; while
    # False the greeting may still be playing on FreeSWITCH, which the
    # backend cannot otherwise observe.
    any_turn_finished = False
    # Idle guard: restart the clock on caller speech, on bot audio-send
    # completion, and on every idle reprompt issued.
    last_interaction = time.perf_counter()
    idle_clock_before_utterance = last_interaction
    idle_reprompts = 0
    # Survey questions carried past because the caller never answered them.
    # Capped by NO_ANSWER_MAX_ADVANCES so a line that goes quiet for good is
    # not read the rest of the questionnaire.
    no_answer_advances = 0
    # True after the first recognized transcript; gates the idle reprompt
    # budget (never-spoke lines get the short ladder).
    caller_ever_spoke = False
    # Set when the campaign session first shows ended=True (terminal goodbye
    # already sent); the loop closes the socket after a short playout grace.
    terminal_stage_at = 0.0
    # Set once when IDLE_GIVE_UP fires. Before 2026-09-02 the guard kept
    # re-firing every LIVE_IDLE_REPROMPT_SECONDS: each re-fire cancelled the
    # goodbye TTS mid-stream and reset the controller's terminal watchdog, so
    # the hangup never executed and silent calls ran 290-470s (33 GIVE_UP
    # events against 12 reprompts in one batch). Now the guard fires once and
    # the server closes the socket itself after a short goodbye grace.
    idle_gave_up_at = 0.0
    last_done_tts_task: Optional[asyncio.Task] = None

    async def settle_thinking_filler() -> None:
        """Let an in-flight holding line finish before the answer plays."""

        nonlocal filler_task, filler_cancel_event

        if filler_task is not None and not filler_task.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(filler_task),
                    timeout=LIVE_THINKING_FILLER_MAX_WAIT_SECONDS,
                )
            except asyncio.TimeoutError:
                if filler_cancel_event is not None:
                    filler_cancel_event.set()
            except Exception:
                logger.exception(
                    "Thinking filler task failed: call_id=%s",
                    call_id,
                )

        filler_task = None
        filler_cancel_event = None

    async def inbound_pump() -> None:
        try:
            while True:
                message = await websocket.receive()
                arrived_at = time.perf_counter()
                if message.get("bytes"):
                    resume_tracker.feed(message["bytes"], arrived_at)
                inbound.put_nowait((arrived_at, message))
                if message.get("type") == "websocket.disconnect":
                    return
        except Exception:
            logger.debug("Media receive ended: call_id=%s", call_id, exc_info=True)
            inbound.put_nowait(
                (time.perf_counter(), {"type": "websocket.disconnect"})
            )

    def bot_line_playing() -> bool:
        if tts_task is not None and not tts_task.done():
            return True
        if filler_task is not None and not filler_task.done():
            return True
        return time.perf_counter() < bot_line_until

    def track_line_playout(
        task: asyncio.Task,
        cancel_event: threading.Event,
    ) -> None:
        def _done(finished: asyncio.Task) -> None:
            nonlocal bot_line_until
            if cancel_event.is_set() or finished.cancelled():
                return
            if finished.exception() is not None:
                return
            pending_ms = min(max(float(finished.result() or 0.0), 0.0), 30000.0)
            bot_line_until = time.perf_counter() + pending_ms / 1000.0

        task.add_done_callback(_done)

    async def cancel_active_tts() -> None:
        nonlocal tts_task, tts_cancel_event

        if tts_cancel_event is not None:
            tts_cancel_event.set()

        if tts_task is not None and not tts_task.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(tts_task),
                    timeout=0.20,
                )
            except asyncio.TimeoutError:
                pass
            except Exception:
                logger.exception(
                    "Streaming TTS task failed during cancellation: "
                    "call_id=%s",
                    call_id,
                )

    async def finish_utterance() -> None:
        nonlocal utterance
        nonlocal speaking
        nonlocal voiced_ms
        nonlocal silence_ms
        nonlocal total_ms
        nonlocal speech_start_sent
        nonlocal empty_stt_retries
        nonlocal recognizer
        nonlocal tts_task
        nonlocal tts_cancel_event
        nonlocal filler_task
        nonlocal filler_cancel_event
        nonlocal filler_variant
        nonlocal last_filler_at
        nonlocal fillers_played
        nonlocal barge_run_ms
        nonlocal bot_audio_started_at
        nonlocal any_turn_finished
        nonlocal idle_reprompts
        nonlocal caller_ever_spoke
        nonlocal noise_text_streak
        nonlocal echo_latched
        nonlocal wordless_streak
        nonlocal last_interaction
        nonlocal active_tts_result
        nonlocal interrupted_line
        nonlocal barge_resumes
        nonlocal bot_line_until
        nonlocal held_turn
        nonlocal greeting_reask_at
        nonlocal lagging_reask_at
        nonlocal continuous_audio_strikes

        first_turn = not any_turn_finished
        utterance_cut_bot = speech_start_sent
        any_turn_finished = True
        speech_end_at = chunk_arrived_at
        heard_over_bot_line = not utterance_cut_bot and bot_line_playing()
        lagging_into_line_ms = utterance_into_line_ms
        lagging_options_ms = utterance_line_options_ms

        def caller_resumed() -> bool:
            return resume_tracker.spoke_at > speech_end_at

        def caller_talking() -> bool:
            return resume_tracker.talking(time.perf_counter())

        turn_t0 = time.perf_counter()
        turn_diagnostics: List[Tuple[str, str, str]] = []
        audio_bytes = bytes(utterance)
        # Debug-only (env-gated, default off): every utterance to GCS so
        # offline ground-truth transcription can be diffed against what the
        # live pipeline heard. No-op unless LIVE_DEBUG_CAPTURE_TURNS=true.
        capture_turn_audio(call_id, audio_bytes)
        active_recognizer = recognizer
        utterance_ms_snapshot = total_ms
        # Captured before the reset below: the noise gate only discards
        # short voiced blips, and voiced_ms is zeroed for the next turn.
        voiced_ms_snapshot = voiced_ms
        # The audio cross-check starts now, alongside STT's final result
        # and the engine, so by the time an answer is stored its second
        # reading is usually already in. Not for a turn that will absorb a
        # held fragment: its audio is only part of what gets answered.
        verification = None
        if held_turn is None:
            verification = start_answer_verification(
                state,
                audio_bytes,
                voiced_ms_snapshot,
                store.get_session(call_id).stage,
                current_stage_def(),
            )

        speaking = False
        utterance = bytearray()
        voiced_ms = 0.0
        silence_ms = 0.0
        total_ms = 0.0
        speech_start_sent = False
        recognizer = None
        speech_detector.reset()
        barge_run_ms = 0.0
        barge_rejects_logged.clear()

        if audio_bytes or held_turn is None:
            await send_live_json(
                websocket,
                send_lock,
                {
                    "type": "speech_end",
                    "call_id": call_id,
                    "timestamp_ms": int(time.time() * 1000),
                },
            )

        held_merged = False

        def take_held_turn(continuation: str, how: str) -> str:
            """Fold the held answer into this turn; returns the text to answer."""

            nonlocal held_turn
            nonlocal held_merged
            nonlocal audio_bytes
            nonlocal voiced_ms_snapshot
            held = held_turn
            held_turn = None
            held_merged = True
            drop_held_customer_line(store.get_session(call_id), held)
            voiced_ms_snapshot += float(held.get("voiced_ms") or 0.0)
            audio_bytes = bytes(held.get("audio") or b"") + audio_bytes
            text = f"{held['text']} {continuation}".strip()
            logger.info(
                "TURN_HOLD_%s call_id=%s held=%r continuation=%r",
                how.upper(),
                call_id,
                held["text"],
                continuation,
            )
            turn_diagnostics.append(
                (
                    "TURN",
                    "Held answer merged" if how == "merge"
                    else "Held answer committed",
                    f"Answered as one turn: {text}",
                )
            )
            return text

        transcript = ""
        current_language = normalize_language(
            store.get_session(call_id).preferred_language
            or "en-IN"
        )

        stt_started = time.perf_counter()
        batch_task: Optional[asyncio.Task] = None
        streaming_so_far = ""
        unheard_ms = 0.0
        if active_recognizer is not None:
            streaming_so_far = (
                active_recognizer.final_transcript
                or active_recognizer.interim_transcript
                or ""
            ).strip()
            unheard_ms = active_recognizer.unheard_ms()
        final_only_stream = (
            active_recognizer is not None
            and getattr(active_recognizer, "model", "") in STT_FINAL_ONLY_MODELS
        )
        if (
            LIVE_EMPTY_STT_BATCH_FALLBACK
            and audio_bytes
            and active_recognizer is not None
            and (
                (not streaming_so_far and not final_only_stream)
                # A fragment too short for the voiced audio needs the same
                # rescue and needs it just as early, so it races the grace
                # wait rather than queueing behind it.
                or live_transcript_looks_truncated(
                    streaming_so_far,
                    voiced_ms_snapshot,
                    unheard_ms,
                )
            )
        ):
            # The stream has produced NOTHING by speech end. On the
            # 2026-09-01 batches such streams almost never deliver during
            # the grace (many are already closed server-side with zero
            # results while the caller was still talking), so the rescue
            # starts NOW and races the grace wait instead of running after
            # it -- saving its full head start on 40% of turns.
            batch_task = asyncio.create_task(
                asyncio.to_thread(
                    transcribe_live_linear16_with_language,
                    audio_bytes,
                    current_language,
                )
            )

        if active_recognizer is not None:
            transcript = streaming_so_far

            active_recognizer.finish()

            if not transcript:
                # A dead stream cannot deliver anything; skip the grace.
                grace = (
                    0.0
                    if active_recognizer.done()
                    else LIVE_STREAMING_STT_FINAL_ONLY_GRACE_SECONDS
                    if final_only_stream
                    else LIVE_STREAMING_STT_FINAL_GRACE_SECONDS
                )
                transcript = await asyncio.to_thread(
                    active_recognizer.wait,
                    grace,
                )
            elif not str(active_recognizer.final_transcript or "").strip():
                # An interim in hand is not the finished sentence. On
                # LOCAL-c2ba88371fb3 the interim was the 3-word tail and
                # the 6-word final landed 151ms later, unheard; the caller
                # was re-asked a question he had answered and hung up. The
                # final is the recognizer's own completed hypothesis of the
                # same audio, so it wins whenever it says at least as much;
                # a shorter final (a stream cut mid-utterance) does not
                # replace an interim that heard more.
                grace = (
                    0.0
                    if active_recognizer.done()
                    else LIVE_STREAMING_STT_INTERIM_FINAL_GRACE_SECONDS
                )
                final_text = await asyncio.to_thread(
                    active_recognizer.wait_final,
                    grace,
                )
                if (
                    final_text
                    and len(final_text.split()) >= len(transcript.split())
                ):
                    logger.info(
                        "STT_FINAL_UPGRADE call_id=%s interim_words=%s "
                        "final_words=%s",
                        call_id,
                        len(transcript.split()),
                        len(final_text.split()),
                    )
                    turn_diagnostics.append((
                        "STT",
                        "recovered",
                        "A short interim transcript was replaced by the "
                        "recognizer's complete final result.",
                    ))
                    transcript = final_text

        # Re-read: the stream can die during the grace wait above, which is
        # itself the truncation we are looking for.
        if active_recognizer is not None:
            unheard_ms = max(unheard_ms, active_recognizer.unheard_ms())
            if active_recognizer.error is not None:
                turn_diagnostics.append((
                    "STT",
                    "error",
                    "Streaming recognition failed: "
                    f"{type(active_recognizer.error).__name__}: "
                    f"{str(active_recognizer.error)[:160]}",
                ))

        truncated = live_transcript_looks_truncated(
            transcript,
            voiced_ms_snapshot,
            unheard_ms,
        )

        if transcript and not truncated and batch_task is not None:
            batch_task.cancel()
            batch_task = None

        if (
            (not transcript or truncated)
            and LIVE_EMPTY_STT_BATCH_FALLBACK
            and audio_bytes
        ):
            # Rescue the utterance in the language the caller actually spoke.
            # The batch chain for a Hindi call starts at
            # chirp_2@asia-southeast1, and a regional recognizer may not be
            # given a language pair (see MULTI_LANGUAGE_LOCATIONS), so it is
            # pinned to hi-IN. Asked for Hindi, it renders English speech as
            # Devanagari: on LOCAL-0ac8b07c2f55 (2026-09-08) "Yes I have done
            # it on the PM Kisan portal" came back as
            # 'आई हैव डन ए पीएम किसान पोर्टल।'. That text then won the
            # longer-transcript comparison below, so the caller's five English
            # turns each reached the engine as Devanagari and the language
            # mirror -- which reads script -- kept the call in Hindi to the
            # end. Streaming had it right every time: it runs at global with
            # [hi-IN, en-IN] and tagged all five en-IN.
            batch_language = current_language
            streaming_language = str(
                getattr(active_recognizer, "detected_language_code", "")
                if active_recognizer is not None
                else ""
            )
            if (
                # Only the truncation path. With no streaming text there is no
                # detection to trust and nothing to corroborate it with.
                transcript
                and streaming_language
                and base_language(streaming_language)
                != base_language(current_language)
                and is_trusted_language(
                    streaming_language,
                    trusted_langs_for(current_language),
                )
                and live_script_corroborates_language(
                    transcript,
                    streaming_language,
                )
            ):
                batch_language = normalize_language(streaming_language)
                if batch_task is not None:
                    # Started speculatively before the detection was known, so
                    # it is running against the wrong language. Its answer
                    # would be a transliteration, and longer-wins would take
                    # it over the good fragment.
                    batch_task.cancel()
                    batch_task = None

            try:
                if batch_task is None:
                    batch_task = asyncio.create_task(
                        asyncio.to_thread(
                            transcribe_live_linear16_with_language,
                            audio_bytes,
                            batch_language,
                        )
                    )
                # The stream was given up on at the grace, but it is still
                # open and its final often lands moments later: on
                # LOCAL-53440cd089ab (2026-10-16) a chirp_3 final arrived
                # 1.9s after speech end -- 0.1s past the grace -- and was
                # thrown away while the rescue ran another 1.1s and came
                # back with less. While the rescue runs, a final that lands
                # first is taken; the rescue is cancelled. No extra request
                # is made, so quota is untouched.
                watch_stream = bool(
                    not transcript
                    and active_recognizer is not None
                    and not active_recognizer.done()
                )
                late_final = ""
                rescue_deadline = (
                    time.perf_counter()
                    + LIVE_EMPTY_STT_BATCH_DEADLINE_SECONDS
                )
                while True:
                    remaining = rescue_deadline - time.perf_counter()
                    if remaining <= 0:
                        raise asyncio.TimeoutError()
                    finished, _ = await asyncio.wait(
                        {batch_task},
                        timeout=min(0.1, remaining) if watch_stream else remaining,
                    )
                    if finished:
                        recovered, recovered_language = batch_task.result()
                        break
                    late_final = str(
                        active_recognizer.final_transcript or ""
                    ).strip()
                    if late_final and not live_transcript_looks_truncated(
                        late_final, voiced_ms_snapshot, active_recognizer.unheard_ms(),
                    ):
                        batch_task.cancel()
                        recovered, recovered_language = (
                            late_final,
                            str(active_recognizer.detected_language_code or ""),
                        )
                        logger.info(
                            "STT_LATE_FINAL call_id=%s after_speech_end_ms=%.0f "
                            "transcript=%r",
                            call_id,
                            (time.perf_counter() - stt_started) * 1000,
                            late_final[:80],
                        )
                        turn_diagnostics.append((
                            "STT",
                            "recovered",
                            "The streaming final landed after the grace and "
                            "was taken ahead of the buffered rescue.",
                        ))
                        break
                    if active_recognizer.done():
                        # Closed with nothing: only the rescue is left.
                        watch_stream = False
                recovered = (recovered or "").strip()
                # The batch pass reads the WHOLE buffered utterance, so on a
                # truncated stream it is a superset of the fragment. Taking
                # the longer text means a mis-fired truncation check can only
                # cost one batch call, never shorten a good transcript.
                if recovered and (
                    len(recovered.split()) > len(transcript.split())
                ):
                    # Adopt the batch tag only when streaming heard nothing.
                    # A pinned recognizer reports back the one code it was
                    # given, so on the truncation path its tag carries no
                    # information and simply echoes batch_language -- while
                    # the streaming tag it would overwrite came from a real
                    # two-code choice at global. That overwrite is what left
                    # LOCAL-0ac8b07c2f55 in Hindi through five en-IN turns.
                    if (
                        active_recognizer is not None
                        and recovered_language
                        and not transcript
                    ):
                        active_recognizer.detected_language_code = (
                            recovered_language
                        )
                    logger.info(
                        "%s call_id=%s batch_chars=%s voiced_ms=%.0f "
                        "unheard_ms=%.0f streaming=%r detected_language=%s "
                        "asked_language=%s stream_language=%s",
                        (
                            "TRUNCATED_STT_RECOVERED"
                            if transcript
                            else "LATE_FINAL_STT_RECOVERED"
                            if late_final
                            else "EMPTY_STT_RECOVERED"
                        ),
                        call_id,
                        len(recovered),
                        voiced_ms_snapshot,
                        unheard_ms,
                        transcript[:60],
                        recovered_language,
                        batch_language,
                        streaming_language or "unknown",
                    )
                    if not late_final:
                        turn_diagnostics.append((
                            "STT",
                            "recovered",
                            (
                                "Empty streaming STT was recovered by buffered "
                                "batch recognition."
                                if not transcript
                                else "A truncated streaming transcript was "
                                "replaced by buffered batch recognition."
                            ),
                        ))
                    transcript = recovered
            except asyncio.TimeoutError:
                batch_task.cancel()
                logger.warning(
                    "EMPTY_STT batch fallback timed out call_id=%s", call_id
                )
                turn_diagnostics.append((
                    "STT",
                    "error",
                    "Buffered STT fallback timed out.",
                ))
            except Exception as exc:
                logger.warning(
                    "EMPTY_STT batch fallback failed call_id=%s: %s",
                    call_id,
                    exc,
                )
                turn_diagnostics.append((
                    "STT",
                    "error",
                    "Buffered STT fallback failed: "
                    f"{type(exc).__name__}: {str(exc)[:160]}",
                ))

        # Both chirp passes empty on a voiced turn: Lalit's "हाँ" on
        # LOCAL-ec676127ba21 (2026-10-10) drew "मैं सुन नहीं पाई" though
        # gemini-2.5-flash transcribes it from the same buffer.
        gemini_stt_used = int(state.stats.get("gemini_stt", 0))
        if (
            not transcript
            and LIVE_AUDIO_ARBITRATION
            and audio_bytes
            and voiced_ms_snapshot >= LIVE_AUDIO_ARB_MIN_VOICED_MS
            and gemini_stt_used < LIVE_GEMINI_STT_MAX_PER_CALL
            and not (
                LIVE_EMPTY_STT_BATCH_FALLBACK
                and stt_rescue_uses_gemini(current_language)
            )
        ):
            state.stats["gemini_stt"] = gemini_stt_used + 1
            try:
                heard = await asyncio.wait_for(
                    asyncio.to_thread(transcribe_turn_audio, audio_bytes),
                    timeout=LIVE_AUDIO_ARB_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                heard = None
                logger.warning(
                    "GEMINI_STT failed call_id=%s: %s", call_id, exc,
                )
            logger.info(
                "GEMINI_STT_RECOVERED call_id=%s voiced_ms=%.0f heard=%r",
                call_id, voiced_ms_snapshot, (heard or "")[:80],
            )
            if heard:
                turn_diagnostics.append((
                    "STT",
                    "recovered",
                    "Streaming and buffered STT were empty; Gemini "
                    "transcribed the buffered audio.",
                ))
                transcript = heard

        stt_ms = round((time.perf_counter() - stt_started) * 1000, 2)

        line_unusable = False
        if utterance_is_continuous_audio(
            utterance_ms_snapshot, voiced_ms_snapshot, transcript
        ):
            continuous_audio_strikes += 1
            line_unusable = (
                continuous_audio_strikes >= LIVE_CONTINUOUS_AUDIO_STRIKES
            )
            logger.info(
                "CONTINUOUS_AUDIO call_id=%s strike=%s/%s utterance_ms=%.0f "
                "voiced_ms=%.0f transcript=%r",
                call_id,
                continuous_audio_strikes,
                LIVE_CONTINUOUS_AUDIO_STRIKES,
                utterance_ms_snapshot,
                voiced_ms_snapshot,
                transcript[:40],
            )
            turn_diagnostics.append((
                "AUDIO",
                "continuous",
                "The line carried continuous sound with almost no words "
                "(television, music or a recording); treated as nothing "
                "heard.",
            ))
            # The word or two STT found in it is not the caller: take the
            # empty-STT ladder (soft reprompt, then close).
            transcript = ""
        else:
            continuous_audio_strikes = 0

        if not transcript and held_turn is not None and not line_unusable:
            transcript = take_held_turn("", "commit")

        # The identity question is yes/no and its answer is one short word,
        # which is exactly what a noisy line loses. A caller who has twice
        # produced voice that neither recogniser could read, after already
        # being asked again, has in practice said yes: a real "no" or "wrong
        # number" is said again at the next question and still ends the
        # call. Without this the question is asked a third time and the
        # call is scored stuck_in_greeting (2026-10-17).
        if (
            not transcript
            and not line_unusable
            and empty_stt_retries >= 1
            and voiced_ms_snapshot >= LIVE_GREETING_ASSUME_YES_MIN_VOICED_MS
        ):
            _greeting_session = store.get_session(call_id)
            if (
                _greeting_session.stage in LIVE_GREETING_ASSUME_YES_STAGES
                and not _greeting_session.ended
            ):
                transcript = "yes" if current_language.startswith("en") else "हाँ"
                logger.info(
                    "GREETING_ASSUMED_YES call_id=%s voiced_ms=%.0f "
                    "unheard_turns=%s",
                    call_id, voiced_ms_snapshot, empty_stt_retries,
                )
                turn_diagnostics.append((
                    "STT",
                    "assumed_yes",
                    "The caller answered the identity question twice and "
                    "neither recogniser could read it; taken as yes.",
                ))

        if not transcript:
            # Streaming was empty and the bounded batch fallback could not
            # recover it either. One soft reprompt, then stay silent, then
            # close the call once the line is clearly unusable.
            empty_stt_retries += 1
            state.stats["empty_stt"] = (
                state.stats.get("empty_stt", 0) + 1
            )
            mirror_live_call(call_id, "turn_empty_stt")
            logger.info(
                "TURN_LATENCY call_id=%s outcome=empty_stt "
                "utterance_ms=%.2f stt_ms=%.2f retry=%s "
                "audio_bytes=%s total_ms=%.2f",
                call_id,
                utterance_ms_snapshot,
                stt_ms,
                empty_stt_retries,
                len(audio_bytes),
                round((time.perf_counter() - turn_t0) * 1000, 2),
            )
            capture_empty_stt_audio(call_id, empty_stt_retries, audio_bytes)

            give_up = line_unusable or (
                LIVE_MAX_EMPTY_STT_TURNS > 0
                and empty_stt_retries >= LIVE_MAX_EMPTY_STT_TURNS
            )

            if not give_up and not (
                LIVE_EMPTY_STT_REPROMPT and empty_stt_retries <= 1
            ):
                return

            session = store.get_session(call_id)

            if give_up:
                logger.info(
                    "EMPTY_STT_GIVE_UP call_id=%s consecutive=%s stage=%s",
                    call_id,
                    empty_stt_retries,
                    session.stage,
                )

            result = {
                "type": "turn_result",
                "call_id": call_id,
                "turn_id": live_turn_id(session),
                "stage": session.stage,
                "transcript": "",
                "customer_text": "",
                "intent": "no_usable_audio" if give_up else "silence",
                # "listen" not "listen_again": the deployed VM controller's
                # action set predates listen_again and logs it as an unknown
                # action (client audit finding #6). Same no-op semantics.
                "action": "end_call" if give_up else "listen",
                "end_call": bool(give_up),
                "bot_text": (
                    (
                        "I am unable to hear you. I will end this call. "
                        "Thank you for your time."
                        if current_language.startswith("en")
                        else "माफ़ कीजिए, आपकी आवाज़ नहीं आ पा रही है। "
                             "मैं यह कॉल समाप्त कर रही हूँ। धन्यवाद।"
                    )
                    if give_up
                    else (
                        "Sorry, I could not hear that clearly. "
                        "Please say that again."
                        if current_language.startswith("en")
                        else "माफ़ कीजिए, मैं सुन नहीं पाई। कृपया एक बार फिर बताइए।"
                    )
                ),
                "audio_url": "",
                "audio_base64": "",
                "audio_transport": "stream",
                "tts_streaming": True,
                "reply_language": current_language,
                "detected_language": current_language,
            }
            record_system_turn(
                session,
                str(result.get("bot_text") or ""),
                str(result.get("intent") or ""),
                "empty_stt_give_up" if give_up else "empty_stt_reprompt",
            )
            if not turn_diagnostics:
                turn_diagnostics.append((
                    "STT",
                    "error",
                    "Streaming and buffered STT returned no transcript.",
                ))
            for component, status, message in turn_diagnostics:
                annotate_transcript_turn(
                    session,
                    component,
                    status,
                    message,
                    speaker="BOT",
                )
            # Re-mirror: the mirror above ran before this line existed, so
            # without it the dashboard transcript lags a turn behind.
            mirror_live_call(call_id, "turn_empty_stt")
            # The caller is about to hear a reply, so the consecutive
            # silent-ignore budget starts over.
            wordless_streak = 0
            noise_text_streak = 0
            await send_live_json(websocket, send_lock, result)
            await cancel_active_tts()
            tts_cancel_event = threading.Event()
            tts_task = asyncio.create_task(
                stream_live_tts(
                    websocket,
                    send_lock,
                    call_id,
                    result,
                    tts_cancel_event,
                )
            )
            # The reprompt re-asks anyway; any cut line is superseded.
            active_tts_result = result
            interrupted_line = None
            return

        noise_session = store.get_session(call_id)
        noise_stage_def = {}
        try:
            noise_stage_def = (
                store.get_campaign(noise_session.campaign_id)
                .config.get("stages", {})
                .get(noise_session.stage)
                or {}
            )
        except Exception:
            pass
        if (
            LIVE_ECHO_LATCH
            and not echo_latched
            and transcript_opens_with_bot_words(
                transcript, noise_session.last_bot_text, noise_stage_def
            )
        ):
            echo_latched = True
            logger.info(
                "ECHO_LATCHED call_id=%s stage=%s transcript=%r",
                call_id,
                noise_session.stage,
                transcript[:80],
            )
        # Echo is discarded on the same path as hallucinated junk: both are
        # the bot hearing something that is not the caller, and both must
        # keep listening rather than draw a reply. It skips the
        # voiced-duration cap below because a replayed bot sentence is as
        # long as the sentence, not as short as noise. It also skips the
        # streak budget: the budget protects a caller from being ignored,
        # and our own sentence coming back is not the caller. A line that
        # returns nothing but echo still ends through the idle ladder.
        transcript_is_echo = live_transcript_echoes_bot(
            transcript, noise_session, noise_stage_def
        )
        discard_as_noise = transcript_is_echo or (
            # Wordless and noise-text discards are the same caller
            # experience -- being ignored -- so they share one consecutive
            # budget. On the 2026-09-05 call the separate counters allowed
            # three silent ignores in a row (wordless, noise, wordless)
            # and the caller hung up.
            wordless_streak + noise_text_streak < LIVE_NOISE_TEXT_MAX_STREAK
            and (
                LIVE_NOISE_TEXT_MAX_VOICED_MS <= 0
                or voiced_ms_snapshot <= LIVE_NOISE_TEXT_MAX_VOICED_MS
            )
            and live_transcript_is_noise(transcript, noise_stage_def)
        )
        if discard_as_noise and held_turn is not None:
            transcript = take_held_turn("", "commit")
        if held_merged:
            discard_as_noise = False
        if discard_as_noise:
            # Hallucinated junk ("life", "book") must not draw a spoken
            # reply: answering it is how the bot ends up talking non-stop
            # over a silent caller. Discard, keep listening, and give the
            # idle clock back its credit so a line producing only junk
            # still reaches the idle ladder.
            noise_text_streak += 1
            state.stats["noise_text_discards"] = (
                state.stats.get("noise_text_discards", 0) + 1
            )
            logger.info(
                "NOISE_TEXT_DISCARD call_id=%s stage=%s streak=%s kind=%s "
                "transcript=%r",
                call_id,
                noise_session.stage,
                noise_text_streak,
                "echo" if transcript_is_echo else "noise",
                transcript[:60],
            )
            last_interaction = idle_clock_before_utterance
            # This "speech" cut a bot line and then proved to be junk: the
            # caller heard half a question and would otherwise get silence.
            # Re-speak the cut line (bounded; see LIVE_BARGE_RESUME_MAX).
            if (
                interrupted_line is not None
                and LIVE_BARGE_RESUME_MAX > 0
                and barge_resumes < LIVE_BARGE_RESUME_MAX
                and time.perf_counter() - interrupted_line["at"]
                < LIVE_BARGE_RESUME_FRESH_SECONDS
            ):
                barge_resumes += 1
                logger.info(
                    "BARGE_FALSE_RESUME call_id=%s resume=%s "
                    "trigger=noise_text cut_text=%r",
                    call_id,
                    barge_resumes,
                    str(
                        interrupted_line["result"].get("bot_text") or ""
                    )[:60],
                )
                await cancel_active_tts()
                tts_cancel_event = threading.Event()
                bot_audio_started_at = time.perf_counter()
                active_tts_result = interrupted_line["result"]
                tts_task = asyncio.create_task(
                    stream_live_tts(
                        websocket,
                        send_lock,
                        call_id,
                        active_tts_result,
                        tts_cancel_event,
                    )
                )
            interrupted_line = None
            return

        greeting_ms = float(
            noise_session.answers.get("_greeting_audio_ms") or 0.0
        )
        since_connect_ms = (time.perf_counter() - connected_at) * 1000.0
        if greeting_absorbs_hello(
            transcript,
            stage=noise_session.stage,
            first_turn=first_turn,
            cut_greeting=utterance_cut_bot,
            since_connect_ms=since_connect_ms,
            greeting_audio_ms=greeting_ms,
        ):
            logger.info(
                "GREETING_HELLO_ABSORBED call_id=%s since_connect_ms=%.0f "
                "greeting_ms=%.0f transcript=%r",
                call_id,
                since_connect_ms,
                greeting_ms,
                transcript[:40],
            )
            # Still the greeting's turn: its barge protection stays on.
            any_turn_finished = False
            if LIVE_GREETING_ABSORB_REASK_SECONDS > 0:
                greeting_reask_at = (
                    connected_at
                    + greeting_ms / 1000.0
                    + LIVE_GREETING_ABSORB_REASK_SECONDS
                )
            return

        if held_turn is not None:
            transcript = take_held_turn(transcript, "merge")

        greeting_reask_at = 0.0
        noise_text_streak = 0
        wordless_streak = 0
        empty_stt_retries = 0
        # Real caller speech: whatever line it cut, the engine now answers
        # it, so there is nothing to resume.
        interrupted_line = None
        # A recognized transcript is the ONLY caller-side signal that resets
        # the idle strike counter; VAD noise no longer does (see the
        # utterance-start snapshot above).
        idle_reprompts = 0
        caller_ever_spoke = True

        stt_language_code = str(
            getattr(active_recognizer, "detected_language_code", "")
            if active_recognizer is not None
            else ""
        )
        if VOXA_AUTO_LANG_MIRROR:
            language_decision = decide_language_mirror(
                transcript,
                current_language,
                stt_language_code=stt_language_code,
            )
        else:
            legacy_language = determine_reply_language(
                transcript,
                current_language,
            )
            language_decision = {
                "language": legacy_language,
                "switch_signal": legacy_language != current_language,
                "high_confidence": False,
                "reason": "legacy",
            }

        detected_language = str(language_decision["language"])
        should_switch_language = bool(
            language_decision["switch_signal"]
        )
        effective_min_turns = (
            1
            if language_decision["high_confidence"]
            else LIVE_LANGUAGE_SWITCH_MIN_TURNS
        )

        live_session = store.get_session(call_id)

        # A language the caller ASKED for outranks every automatic signal for
        # the rest of the call. On LOCAL-ffa4786802cd (2026-09-07) he asked
        # for English, then said "Theek hai." one turn later -- the hinglish
        # rule read that as a Hindi preference and flipped the call back, and
        # he spent the next 70 seconds asking again ("कंटिन्यू इन इंग्लिश।",
        # "इंग्लिश, आई डोंट अंडरस्टैंड") while the bot answered in Hindi.
        # Code-switching mid-sentence is normal for these callers and must
        # never be read as revoking a request they made out loud.
        mirror_reason = str(language_decision.get("reason") or "")
        if mirror_reason == "explicit":
            live_session.caller_locked_language = detected_language
        else:
            locked = str(
                getattr(live_session, "caller_locked_language", "") or ""
            )
            if (
                locked
                and should_switch_language
                and detected_language != locked
            ):
                logger.info(
                    "LANG_MIRROR_LOCKED call_id=%s keeping=%s refused=%s "
                    "reason=%s stt_code=%s transcript=%r",
                    call_id,
                    locked,
                    detected_language,
                    mirror_reason,
                    stt_language_code or "unknown",
                    transcript[:80],
                )
                should_switch_language = False
                detected_language = locked

        # The mirror decides from the transcript's SCRIPT, which makes a single
        # mis-transcription enough to change the language of the whole call. On
        # the 2026-08-31 ECI call a Telugu-pinned recognizer returned the
        # Devanagari string 'आप मतलब अच्छा सारे।', and the session flipped
        # te-IN -> hi-IN on that one turn, so the bot answered a Telugu voter in
        # Hindi. Mirroring is only allowed into a language the campaign can
        # actually speak; on a Telugu campaign, Devanagari is far likelier to be
        # a recognizer artefact than a genuine Hindi caller.
        if should_switch_language:
            try:
                mirror_config = store.get_campaign(
                    live_session.campaign_id
                ).config
            except Exception:
                mirror_config = {}
            if mirror_config and not campaign_allows_language(
                mirror_config, detected_language
            ):
                logger.info(
                    "LANG_MIRROR_REFUSED call_id=%s campaign=%s from=%s "
                    "to=%s supported=%s stt_code=%s transcript=%r",
                    call_id,
                    live_session.campaign_id,
                    current_language,
                    detected_language,
                    mirror_config.get("supported_languages"),
                    stt_language_code,
                    transcript[:80],
                )
                should_switch_language = False
                detected_language = current_language

        hysteresis = apply_language_hysteresis(
            current_language=current_language,
            detected_language=detected_language,
            switch_signal=should_switch_language,
            pending_language=live_session.pending_language,
            pending_turns=live_session.pending_language_turns,
            min_turns=effective_min_turns,
        )

        live_session.pending_language = str(
            hysteresis["pending_language"]
        )
        live_session.pending_language_turns = int(
            hysteresis["pending_turns"]
        )

        if hysteresis["switched"]:
            live_session.preferred_language = detected_language

            logger.info(
                "LANG_MIRROR call_id=%s from=%s to=%s reason=%s "
                "stt_code=%s transcript=%r",
                call_id,
                current_language,
                detected_language,
                language_decision["reason"],
                stt_language_code or "unknown",
                transcript[:120],
            )
        elif should_switch_language:
            logger.info(
                "LANG_MIRROR call_id=%s from=%s to=%s reason=hold_%s "
                "turns=%d/%d stt_code=%s",
                call_id,
                current_language,
                detected_language,
                language_decision["reason"],
                live_session.pending_language_turns,
                effective_min_turns,
                stt_language_code or "unknown",
            )

        try:
            phonetic_stage = (
                store.get_campaign(live_session.campaign_id)
                .config.get("stages", {})
                .get(live_session.stage)
                or {}
            )
        except Exception:
            phonetic_stage = {}
        transcript_before_phonetic_repair = transcript
        transcript = await maybe_repair_phonetic_transcript(
            call_id,
            transcript,
            audio_bytes,
            phonetic_stage,
        )
        if transcript != transcript_before_phonetic_repair:
            turn_diagnostics.append((
                "GEMINI AUDIO",
                "recovered",
                "Gemini audio verification corrected a known STT phonetic "
                f"ambiguity: {transcript_before_phonetic_repair!r} → "
                f"{transcript!r}.",
            ))

        backend_started = time.perf_counter()
        # Audio-health hint for the engine's unusable-audio ladder: a turn
        # with substantial voiced audio that still arrives shredded is OUR
        # transcription failing, and the ladder must apologize instead of
        # asking the caller whether they can hear (LOCAL-1abc7e664dd2,
        # 2026-09-16: three "आवाज़ साफ़ नहीं" check-ins to a loud, clear,
        # promptly-answering caller).
        try:
            store.get_session(call_id).answers["_last_turn_voiced_ms"] = (
                float(voiced_ms_snapshot or 0.0)
            )
        except Exception:
            pass
        # Speech that opened inside the first moments of a question line
        # WITHOUT cutting it is the caller still answering the previous
        # question: on LOCAL-5988963136a1 (2026-10-16) "संतोषजनक है", "हाँ
        # अच्छी है" and "बीजेपी को" each opened 2-3s into the next question
        # (barge rejected in grace, line played on) and were stored as that
        # question's answer -- three of nine answers belonged to the question
        # before. The cut case already arms the engine's delivery gate (see
        # LIVE_QUESTION_DELIVERY_MIN_MS); this arms it for the uncut case and
        # tells the gate the line was heard in full, so a non-verbatim
        # capture is dropped silently instead of re-asked.
        if (
            LIVE_QUESTION_DELIVERY_MIN_MS > 0
            and not utterance_cut_bot
            and lagging_into_line_ms is not None
            and lagging_into_line_ms
            < lagging_speech_window_ms(lagging_options_ms)
            and active_tts_result is not None
            and str(active_tts_result.get("intent") or "")
            not in ("idle_check", "idle_timeout", "faint_speech")
        ):
            try:
                _lag_session = store.get_session(call_id)
                _lag_session.answers["_question_undelivered_stage"] = (
                    _lag_session.stage
                )
                # Ended while the line was still playing: the caller hears
                # the rest, so a stray capture is dropped without a word.
                # Talked through and past the whole line: the existing
                # one-time re-ask applies.
                _lag_session.answers["_question_line_heard"] = bool(
                    heard_over_bot_line
                )
                logger.info(
                    "LAGGING_SPEECH call_id=%s stage=%s into_line_ms=%.0f "
                    "options_at_ms=%.0f over_line=%s transcript=%r",
                    call_id,
                    _lag_session.stage,
                    lagging_into_line_ms,
                    lagging_options_ms,
                    heard_over_bot_line,
                    transcript[:80],
                )
            except Exception:
                pass
        async def resolve_turn() -> Dict[str, Any]:
            engine_result = await asyncio.to_thread(
                process_live_transcript,
                call_id,
                transcript,
            )
            # Audio fallback for turns whose TEXT path failed (clarification,
            # noise checkin, short-voiced hello at a menu): the raw utterance
            # goes to Gemini with the stage's closed answer set. No-op for
            # every locally-matched turn. See maybe_audio_arbitrate for the
            # RCA. Inside the covered wait so its model call earns a holding
            # line like any other.
            engine_result = await maybe_audio_arbitrate(
                call_id,
                engine_result,
                transcript,
                audio_bytes,
                voiced_ms_snapshot,
            )
            # Second reading of an answer the text path stored (see
            # maybe_verify_stored_answer). Skipped for a merged held turn,
            # whose audio the reading only partly covers.
            return await maybe_verify_stored_answer(
                state,
                engine_result,
                transcript,
                pre_turn_state,
                None if held_merged else verification,
                voiced_ms_snapshot,
            )

        pre_turn_state = snapshot_turn_state(store.get_session(call_id))
        engine_task = asyncio.create_task(resolve_turn())

        # Local routes resolve in milliseconds and must never hear a filler.
        # Only a turn still unresolved after the delay gets covered. A turn
        # arriving on the heels of a previous holding line waits longer
        # before earning one: constant "एक पल दीजिए" is exactly what a
        # human interviewer never sounds like.
        if LIVE_THINKING_FILLER and thinking_filler_allowed(fillers_played):
            result = None
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(engine_task),
                    timeout=thinking_filler_delay_seconds(
                        last_filler_at, time.perf_counter()
                    ),
                )
            except asyncio.TimeoutError:
                pass
            # Never over a line still playing (it lands mid-sentence) or a
            # caller who is talking.
            if result is None and LIVE_TURN_SUPERSEDE and bot_line_playing():
                result = await engine_task
            while result is None and LIVE_TURN_SUPERSEDE and caller_talking():
                done, _ = await asyncio.wait({engine_task}, timeout=0.1)
                if done:
                    result = engine_task.result()
            if result is None:
                filler_variant += 1
                fillers_played += 1
                last_filler_at = time.perf_counter()
                # The line has to fit what the bot is actually doing. A
                # caller who asked a question is about to be answered; a
                # caller who just gave their name is only being made to
                # wait, and telling them the bot is "checking" invites the
                # obvious question of what (client, 2026-09-08).
                filler_session = store.get_session(call_id)
                situation = filler_situation(
                    # A reply that OPENS with no is a softened refusal even
                    # when it ends in a question mark ("नहीं बात करना है
                    # क्या?"); promising information right before a polite
                    # goodbye reads as a broken promise.
                    looks_like_customer_question(transcript)
                    and not opens_with_negation(transcript),
                    on_opening_turn=(
                        filler_session is not None
                        and filler_session.turn_no <= 1
                    ),
                )
                record_system_turn(
                    filler_session,
                    filler_line(
                        current_language, situation, filler_variant
                    ),
                    "thinking_filler",
                    "thinking_filler",
                )
                filler_cancel_event = threading.Event()
                bot_audio_started_at = time.perf_counter()
                filler_task = asyncio.create_task(
                    stream_thinking_filler(
                        websocket,
                        send_lock,
                        call_id,
                        current_language,
                        situation,
                        filler_variant,
                        filler_cancel_event,
                    )
                )
                hold_again = False
                if (
                    LIVE_THINKING_HOLD_AGAIN_SECONDS > 0
                    and thinking_filler_allowed(fillers_played)
                ):
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(engine_task),
                            timeout=LIVE_THINKING_HOLD_AGAIN_SECONDS,
                        )
                    except asyncio.TimeoutError:
                        hold_again = True
                    while (
                        hold_again
                        and LIVE_TURN_SUPERSEDE
                        and caller_talking()
                    ):
                        done, _ = await asyncio.wait(
                            {engine_task}, timeout=0.1
                        )
                        hold_again = not done
                if hold_again:
                    fillers_played += 1
                    await settle_thinking_filler()
                    record_system_turn(
                        store.get_session(call_id),
                        filler_line(
                            current_language,
                            STILL_HOLDING,
                            filler_variant,
                        ),
                        "thinking_filler",
                        "thinking_filler",
                    )
                    filler_cancel_event = threading.Event()
                    bot_audio_started_at = time.perf_counter()
                    filler_task = asyncio.create_task(
                        stream_thinking_filler(
                            websocket,
                            send_lock,
                            call_id,
                            current_language,
                            STILL_HOLDING,
                            filler_variant,
                            filler_cancel_event,
                        )
                    )
                result = await engine_task
        else:
            result = await engine_task

        answer_verify_outcome = str(result.pop("_answer_verify", "") or "")
        if answer_verify_outcome == "nothing_heard":
            # STT put words to a burst the audio model heard nothing in.
            # The answer is already rolled back; keep listening, exactly
            # as a noise-text discard does, and give the idle clock its
            # credit back.
            state.stats["answer_verify_discards"] = (
                state.stats.get("answer_verify_discards", 0) + 1
            )
            annotate_transcript_turn(
                store.get_session(call_id),
                "GEMINI AUDIO",
                "discarded",
                "The audio model heard no speech in this short burst; the "
                "words STT returned were not answered.",
                speaker="CUSTOMER",
            )
            last_interaction = idle_clock_before_utterance
            return
        if answer_verify_outcome:
            turn_diagnostics.append((
                "GEMINI AUDIO",
                "confirm",
                "The audio model heard a different answer; asking the "
                "caller once more.",
            ))

        audio_fallback = dict(result.pop("_audio_fallback", {}) or {})
        fallback_status = str(audio_fallback.get("status") or "unknown")
        # Switched off by LIVE_AUDIO_ARBITRATION=false, not failing: the
        # client read the red "error" on every turn as a broken bot
        # (LOCAL-5d95728d77cb, 2026-10-14).
        if audio_fallback and fallback_status != "disabled":
            turn_diagnostics.append((
                "GEMINI AUDIO",
                (
                    "error"
                    if fallback_status in {"error", "not_available"}
                    else fallback_status
                ),
                str(audio_fallback.get("message") or fallback_status),
            ))

        supersede_reason = turn_supersede_reason(
            result,
            caller_resumed=caller_resumed(),
            heard_over_bot_line=heard_over_bot_line,
            # A merged turn is already the caller's whole answer.
            answer_stored=not held_merged and stage_answer_stored(
                pre_turn_state["answers"],
                store.get_session(call_id).answers,
            ),
            voiced_ms=voiced_ms_snapshot,
            already_held=held_merged,
        )
        if supersede_reason:
            _post_answers = dict(store.get_session(call_id).answers)
            rollback_unspoken_reply(store.get_session(call_id), pre_turn_state)
            # The rollback restores the pre-turn answers wholesale, which
            # would also restore the delivery-gate markers consumed this
            # turn and undo the side-talk count; keep those as the engine
            # left them, or the next turn is gated again / the ladder never
            # advances.
            _kept = store.get_session(call_id).answers
            if supersede_reason == "lagging_speech":
                _kept.pop("_question_undelivered_stage", None)
                _kept.pop("_question_line_heard", None)
                if LIVE_LAGGING_REASK_SECONDS > 0 and lagging_reasks < 3:
                    lagging_reask_at = (
                        max(bot_line_until, time.perf_counter())
                        + LIVE_LAGGING_REASK_SECONDS
                    )
            elif supersede_reason == "side_talk":
                for _key in ("_noise_event_stage", "_noise_event_count"):
                    if _key in _post_answers:
                        _kept[_key] = _post_answers[_key]
            logger.info(
                "TURN_SUPERSEDED call_id=%s reason=%s intent=%s stage=%s "
                "voiced_ms=%.0f transcript=%r",
                call_id,
                supersede_reason,
                result.get("intent"),
                result.get("stage"),
                voiced_ms_snapshot,
                transcript[:120],
            )
            if supersede_reason in HELD_TURN_REASONS:
                held_turn = {
                    "text": transcript,
                    "voiced_ms": voiced_ms_snapshot,
                    "audio": audio_bytes,
                    "transcript_len": pre_turn_state["transcript_len"],
                    "at": time.perf_counter(),
                }
                state.stats["turns_held"] = (
                    state.stats.get("turns_held", 0) + 1
                )
            else:
                state.stats["turns_superseded"] = (
                    state.stats.get("turns_superseded", 0) + 1
                )
            turn_diagnostics.append((
                "TURN",
                "held" if supersede_reason in HELD_TURN_REASONS
                else "superseded",
                (
                    "Answer held: the caller was still talking; it is "
                    "answered together with what they say next."
                    if supersede_reason == "answer_held"
                    else "Fragment held: too short to answer on its own; "
                    "it is answered together with what they say next."
                    if supersede_reason == "fragment_held"
                    else "Request to repeat not spoken: the caller was "
                    "already talking again."
                    if supersede_reason == "caller_resumed"
                    else "Spoken over the start of this question, before "
                    "its options played: taken as the tail of the previous "
                    "answer, not stored."
                    if supersede_reason == "lagging_speech"
                    else "Side talk: the caller was speaking to someone "
                    "else; the bot waited instead of replying."
                    if supersede_reason == "side_talk"
                    else "Request to repeat not spoken: heard over a bot "
                    "line that was still playing."
                ),
            ))

        diagnostic_session = store.get_session(call_id)
        for component, status, message in turn_diagnostics:
            annotate_transcript_turn(
                diagnostic_session,
                component,
                status,
                message,
                speaker="CUSTOMER",
            )

        backend_total_ms = round(
            (time.perf_counter() - backend_started) * 1000,
            2,
        )

        logger.info(
            "LATENCY component=campaign_engine "
            "call_id=%s backend_total_ms=%.2f "
            "transcript=%r stage=%s",
            call_id,
            backend_total_ms,
            transcript[:120],
            str(result.get("stage") or ""),
        )
        route_source = str(result.get("source") or "")
        logger.info(
            "TURN_LATENCY call_id=%s outcome=%s "
            "utterance_ms=%.2f voiced_ms=%.0f unheard_ms=%.0f "
            "stt_ms=%.2f engine_ms=%.2f "
            "speech_end_to_result_ms=%.2f intent=%s action=%s "
            "tts_streaming=%s stage=%s source=%s local_hit=%s "
            "gemini_used=%s transcript=%r",
            call_id,
            (
                "held" if supersede_reason in HELD_TURN_REASONS
                else "superseded" if supersede_reason else "ok"
            ),
            utterance_ms_snapshot,
            voiced_ms_snapshot,
            unheard_ms,
            stt_ms,
            backend_total_ms,
            round((time.perf_counter() - turn_t0) * 1000, 2),
            result.get("intent"),
            result.get("action"),
            bool(result.get("tts_streaming")),
            result.get("stage"),
            route_source or "unknown",
            is_local_route(route_source),
            "gemini" in route_source,
            transcript[:120],
        )
        state.stats["turns_ok"] = state.stats.get("turns_ok", 0) + 1
        if is_local_route(route_source):
            state.stats["local_routes"] = (
                state.stats.get("local_routes", 0) + 1
            )
        if supersede_reason:
            if filler_cancel_event is not None and caller_resumed():
                filler_cancel_event.set()
            await settle_thinking_filler()
            mirror_live_call(call_id, "turn_superseded")
            return
        mirror_live_call(call_id, "turn_ok")

        await send_live_json(
            websocket,
            send_lock,
            result,
        )

        if not result.get("tts_streaming"):
            # Prerecorded lines play from a file on the FreeSWITCH box, so
            # this loop sees no tts_task and the idle clock -- which resets
            # when STREAMED audio finishes -- was blind to their playback.
            # On LOCAL-e7ef76406371 (2026-09-10) the caller's 18s idle
            # budget started at her own previous utterance, the bot's ~7s
            # question replay silently consumed it, and "क्या आप लाइन पर
            # हैं?" fired ~7s after the question ended -- three bot lines
            # back to back at a caller who was answering. Credit the
            # estimated playback so the budget starts when the caller can
            # actually begin to answer.
            last_interaction = (
                time.perf_counter()
                + estimated_playback_seconds(result.get("bot_text"))
            )
            bot_line_until = last_interaction
            await settle_thinking_filler()
            return

        # The holding line is queued ahead of the answer, so it has to finish
        # before the reply is streamed or the caller hears it cut mid-word.
        await settle_thinking_filler()
        await cancel_active_tts()

        tts_cancel_event = threading.Event()
        bot_audio_started_at = time.perf_counter()
        bot_line_until = 0.0
        tts_task = asyncio.create_task(
            stream_live_tts(
                websocket,
                send_lock,
                call_id,
                result,
                tts_cancel_event,
            )
        )
        track_line_playout(tts_task, tts_cancel_event)
        # A new line supersedes anything a barge-in cut earlier.
        active_tts_result = result
        interrupted_line = None

    pump_task = asyncio.create_task(inbound_pump())
    try:
        while True:
            chunk_arrived_at, message = await inbound.get()

            if message.get("type") == "websocket.disconnect":
                break

            text_message = message.get("text")
            if text_message:
                try:
                    metadata = json.loads(text_message)
                    logger.info(
                        "FreeSWITCH media metadata: "
                        "call_id=%s metadata=%s",
                        call_id,
                        metadata,
                    )
                except json.JSONDecodeError:
                    logger.debug(
                        "Ignoring non-JSON WebSocket text for %s",
                        call_id,
                    )
                continue

            audio_chunk = message.get("bytes") or b""
            if not audio_chunk:
                continue

            if len(audio_chunk) % LIVE_SAMPLE_WIDTH_BYTES:
                audio_chunk = audio_chunk[:-1]
            if not audio_chunk:
                continue

            chunk_ms = (
                len(audio_chunk)
                / LIVE_SAMPLE_WIDTH_BYTES
                / LIVE_SAMPLE_RATE_HZ
                * 1000.0
            )
            # Listen harder only while the bot is idle waiting for an answer:
            # no utterance open, no TTS in flight, and enough silence that a
            # normal-volume caller would already have been heard. Before the
            # first recognized word the wait shrinks (see the config comment
            # at LIVE_LISTEN_HARDER_FIRST_TURN_SECONDS): a quiet opening
            # "हाँ जी" must not need 6 silent seconds to become audible.
            listen_harder_after = LIVE_LISTEN_HARDER_AFTER_SECONDS
            if (
                not caller_ever_spoke
                and 0
                < LIVE_LISTEN_HARDER_FIRST_TURN_SECONDS
                < listen_harder_after
            ):
                listen_harder_after = LIVE_LISTEN_HARDER_FIRST_TURN_SECONDS
            speech_detector.listen_harder = (
                LIVE_LISTEN_HARDER_AFTER_SECONDS > 0
                and not speaking
                and (tts_task is None or tts_task.done())
                and (
                    time.perf_counter() - last_interaction
                    > listen_harder_after
                )
            )
            voiced, rms = speech_detector.process(audio_chunk)

            if idle_gave_up_at and (
                time.perf_counter() - idle_gave_up_at
                > IDLE_GIVE_UP_GRACE_SECONDS
            ):
                # The goodbye had its grace period; end the call server-side
                # instead of waiting on the controller's playout chain. The
                # controller sees the socket close and its own terminal
                # watchdog (armed by the single give_up turn_result) hangs up.
                logger.warning(
                    "IDLE_FORCE_CLOSE call_id=%s age_s=%.1f",
                    call_id,
                    time.time() - state.created_at,
                )
                with live_calls_lock:
                    state.ended = True
                    state.ended_at = time.time()
                    state.last_event = "idle_force_close"
                mirror_live_call(call_id, "idle_force_close")
                await websocket.close(code=1000)
                break

            # Terminal backstop. Once the campaign session reached an end
            # stage (goodbye already sent to the controller), the call must
            # not outlive a short playout grace: on the 2026-09-03 batch the
            # controller regularly failed to hang up / report /end after
            # wrong_person goodbyes, leaving sessions "live" for 450+ extra
            # seconds. tts_task.done() is not required -- the grace is sized
            # to cover the goodbye's playout.
            if not terminal_stage_at:
                _sess = store.sessions.get(call_id)
                if _sess is not None and _sess.ended:
                    terminal_stage_at = time.perf_counter()
            elif (
                TERMINAL_CLOSE_GRACE_SECONDS > 0
                and time.perf_counter() - terminal_stage_at
                > TERMINAL_CLOSE_GRACE_SECONDS
            ):
                logger.warning(
                    "TERMINAL_FORCE_CLOSE call_id=%s age_s=%.1f",
                    call_id,
                    time.time() - state.created_at,
                )
                with live_calls_lock:
                    state.ended = True
                    state.ended_at = time.time()
                    state.last_event = "terminal_force_close"
                mirror_live_call(call_id, "terminal_force_close")
                await websocket.close(code=1000)
                break

            if not speaking:
                prebuffer.extend(audio_chunk)
                if len(prebuffer) > prebuffer_limit:
                    del prebuffer[:-prebuffer_limit]

                if not voiced:
                    utterance_start_run = 0

                    now_pc = time.perf_counter()
                    if (
                        held_turn is not None
                        and inbound.empty()
                        and now_pc
                        - max(resume_tracker.last_voice_at, held_turn["at"])
                        > LIVE_TURN_HOLD_COMMIT_SECONDS
                    ):
                        # Quiet with nothing usable said since: an empty
                        # turn answers the held words alone.
                        await finish_utterance()
                        continue
                    tts_busy = tts_task is not None and not tts_task.done()
                    if (
                        tts_task is not None
                        and tts_task.done()
                        and tts_task is not last_done_tts_task
                    ):
                        # Bot audio finished SENDING, but chunks are pushed
                        # faster than real time and the caller is still
                        # listening to FreeSWITCH's queue. Restarting the
                        # clock at bare now_pc is what fired "क्या आप लाइन
                        # पर हैं?" 16.2s after an ~11s question started on
                        # Lalit's test call (LOCAL-d37a01c8285c 2026-09-12,
                        # ~5s of real thinking time against a 12s setting)
                        # and nudged him five times on LOCAL-76da54ce0e8b.
                        # stream_live_tts reports the milliseconds still
                        # queued at send-complete; credit them so the idle
                        # budget starts when the caller has actually heard
                        # the question. Capped defensively: a wild figure
                        # must never disable the idle guard outright.
                        last_done_tts_task = tts_task
                        pending_playout_s = 0.0
                        # CancelledError is a BaseException: a barged-in
                        # line's task raises it from .result() and a bare
                        # `except Exception` would let it kill this loop.
                        try:
                            pending_playout_s = (
                                float(tts_task.result() or 0.0) / 1000.0
                            )
                        except (Exception, asyncio.CancelledError):
                            pending_playout_s = 0.0
                        last_interaction = now_pc + min(
                            max(pending_playout_s, 0.0), 30.0
                        )

                    hold_session = store.get_session(call_id)
                    hold_until = float(
                        hold_session.answers.get(
                            "_hold_until_epoch", 0.0
                        )
                        or 0.0
                    )
                    hold_remaining = caller_hold_remaining_seconds(
                        hold_session
                    )
                    hold_active = hold_until > 0 and hold_remaining > 0
                    if hold_until > 0 and not hold_active and not tts_busy:
                        hold_text = consume_hold_resume_text(hold_session)
                        if hold_text:
                            hold_language = normalize_language(
                                hold_session.preferred_language or "en-IN"
                            )
                            idle_reprompts = 0
                            last_interaction = now_pc
                            logger.info(
                                "CALLER_HOLD_RESUME call_id=%s stage=%s",
                                call_id,
                                hold_session.stage,
                            )
                            record_system_turn(
                                hold_session,
                                hold_text,
                                "hold_resume",
                                "hold_resume",
                            )
                            mirror_live_call(call_id, "hold_resume")
                            result = {
                                "type": "turn_result",
                                "call_id": call_id,
                                "turn_id": live_turn_id(hold_session),
                                "stage": hold_session.stage,
                                "transcript": "",
                                "customer_text": "",
                                "intent": "hold_resume",
                                "action": "listen",
                                "end_call": False,
                                "bot_text": hold_text,
                                "audio_url": "",
                                "audio_base64": "",
                                "audio_transport": "stream",
                                "tts_streaming": True,
                                "reply_language": hold_language,
                                "detected_language": hold_language,
                            }
                            await send_live_json(
                                websocket, send_lock, result
                            )
                            await cancel_active_tts()
                            tts_cancel_event = threading.Event()
                            tts_task = asyncio.create_task(
                                stream_live_tts(
                                    websocket,
                                    send_lock,
                                    call_id,
                                    result,
                                    tts_cancel_event,
                                )
                            )
                            active_tts_result = result
                            interrupted_line = None
                            continue

                    if (
                        greeting_reask_at
                        and now_pc >= greeting_reask_at
                        and not tts_busy
                        and not hold_active
                        and not idle_gave_up_at
                        and not resume_tracker.talking(now_pc)
                    ):
                        greeting_reask_at = 0.0
                        reask_session = store.get_session(call_id)
                        reask_language = normalize_language(
                            reask_session.preferred_language or "en-IN"
                        )
                        reask_text = (
                            greeting_reask_text(
                                reask_session.last_bot_text, reask_language
                            )
                            if reask_session.stage == "greeting"
                            else ""
                        )
                        if reask_text:
                            last_interaction = now_pc
                            logger.info(
                                "GREETING_REASK call_id=%s text=%r",
                                call_id,
                                reask_text[:80],
                            )
                            record_system_turn(
                                reask_session,
                                reask_text,
                                "greeting_reask",
                                "greeting_reask",
                            )
                            mirror_live_call(call_id, "greeting_reask")
                            result = {
                                "type": "turn_result",
                                "call_id": call_id,
                                "turn_id": live_turn_id(reask_session),
                                "stage": reask_session.stage,
                                "transcript": "",
                                "customer_text": "",
                                "intent": "greeting_reask",
                                "action": "listen",
                                "end_call": False,
                                "bot_text": reask_text,
                                "audio_url": "",
                                "audio_base64": "",
                                "audio_transport": "stream",
                                "tts_streaming": True,
                                "reply_language": reask_language,
                                "detected_language": reask_language,
                            }
                            await send_live_json(
                                websocket, send_lock, result
                            )
                            await cancel_active_tts()
                            tts_cancel_event = threading.Event()
                            bot_audio_started_at = now_pc
                            tts_task = asyncio.create_task(
                                stream_live_tts(
                                    websocket,
                                    send_lock,
                                    call_id,
                                    result,
                                    tts_cancel_event,
                                )
                            )
                            track_line_playout(tts_task, tts_cancel_event)
                            active_tts_result = result
                            interrupted_line = None
                            continue

                    if (
                        lagging_reask_at
                        and now_pc >= lagging_reask_at
                        and not tts_busy
                        and not hold_active
                        and not idle_gave_up_at
                        and not resume_tracker.talking(now_pc)
                    ):
                        lagging_reask_at = 0.0
                        lagging_reasks += 1
                        lag_session = store.get_session(call_id)
                        lag_language = normalize_language(
                            lag_session.preferred_language or "en-IN"
                        )
                        lag_text = (
                            options_reask(lag_session.last_bot_text)
                            or stage_question_reask(lag_session.last_bot_text)
                            or ""
                        )
                        if lag_text:
                            last_interaction = now_pc
                            logger.info(
                                "LAGGING_REASK call_id=%s stage=%s text=%r",
                                call_id,
                                lag_session.stage,
                                lag_text[:80],
                            )
                            record_system_turn(
                                lag_session,
                                lag_text,
                                "lagging_reask",
                                "lagging_reask",
                            )
                            mirror_live_call(call_id, "lagging_reask")
                            result = {
                                "type": "turn_result",
                                "call_id": call_id,
                                "turn_id": live_turn_id(lag_session),
                                "stage": lag_session.stage,
                                "transcript": "",
                                "customer_text": "",
                                "intent": "lagging_reask",
                                "action": "listen",
                                "end_call": False,
                                "bot_text": lag_text,
                                "audio_url": "",
                                "audio_base64": "",
                                "audio_transport": "stream",
                                "tts_streaming": True,
                                "reply_language": lag_language,
                                "detected_language": lag_language,
                            }
                            await send_live_json(
                                websocket, send_lock, result
                            )
                            await cancel_active_tts()
                            tts_cancel_event = threading.Event()
                            bot_audio_started_at = now_pc
                            tts_task = asyncio.create_task(
                                stream_live_tts(
                                    websocket,
                                    send_lock,
                                    call_id,
                                    result,
                                    tts_cancel_event,
                                )
                            )
                            track_line_playout(tts_task, tts_cancel_event)
                            active_tts_result = result
                            interrupted_line = None
                            continue

                    # First exchange gets extra grace: on LOCAL-8fba13818cac
                    # "क्या आप लाइन पर हैं?" was the call's second-ever line,
                    # 12s in, at a caller still bringing the phone to his ear.
                    idle_grace_seconds = LIVE_IDLE_REPROMPT_SECONDS
                    if (
                        not caller_ever_spoke
                        and LIVE_IDLE_FIRST_GRACE_SECONDS
                        > idle_grace_seconds
                    ):
                        idle_grace_seconds = LIVE_IDLE_FIRST_GRACE_SECONDS
                    if (
                        LIVE_IDLE_REPROMPT_SECONDS > 0
                        and not idle_gave_up_at
                        and not hold_active
                        and not tts_busy
                        and now_pc - last_interaction
                        > idle_grace_seconds
                    ):
                        idle_reprompts += 1
                        last_interaction = now_pc
                        reprompt_budget = (
                            LIVE_IDLE_MAX_REPROMPTS
                            if caller_ever_spoke
                            else LIVE_NEVER_SPOKE_MAX_REPROMPTS
                        )
                        give_up = idle_reprompts > reprompt_budget
                        session = store.get_session(call_id)
                        # Out of re-prompts on a survey question, but the
                        # caller is demonstrably still on the line: put the
                        # next question instead of hanging up, which loses
                        # every answer after this one. Never for a caller
                        # who has not spoken once -- that is a voicemail.
                        no_answer_move = None
                        if (
                            give_up
                            and caller_ever_spoke
                            and no_answer_advances < NO_ANSWER_MAX_ADVANCES
                        ):
                            try:
                                no_answer_move = advance_on_no_answer(
                                    session,
                                    store.get_campaign(
                                        session.campaign_id
                                    ).config,
                                )
                            except Exception:
                                logger.exception(
                                    "NO_ANSWER_ADVANCE_FAILED call_id=%s",
                                    call_id,
                                )
                        if no_answer_move:
                            no_answer_advances += 1
                            idle_reprompts = 0
                            give_up = False
                            # get_session hands back the live object, so the
                            # stage move and the recorded "no_answer" are
                            # already persisted; there is no save step.
                            logger.info(
                                "NO_ANSWER_ADVANCE call_id=%s -> %s "
                                "advances=%s/%s",
                                call_id,
                                no_answer_move[0],
                                no_answer_advances,
                                NO_ANSWER_MAX_ADVANCES,
                            )
                        if give_up:
                            # One shot: never re-fire, never cancel the
                            # goodbye. The grace check above takes over.
                            idle_gave_up_at = now_pc
                        idle_language = normalize_language(
                            session.preferred_language or "en-IN"
                        )
                        logger.info(
                            "%s call_id=%s reprompts=%s stage=%s",
                            "IDLE_GIVE_UP" if give_up else "IDLE_REPROMPT",
                            call_id,
                            idle_reprompts,
                            session.stage,
                        )
                        if no_answer_move:
                            idle_kind = "no_answer_advance"
                        elif give_up:
                            idle_kind = "idle_give_up"
                        else:
                            idle_kind = "idle_reprompt"
                            # The nudge asks "क्या आप लाइन पर हैं?", so the
                            # next bare "हां जी" answers the NUDGE. Without
                            # this marker it was captured as the pending
                            # survey answer instead (Lalit,
                            # LOCAL-0be6452165ba, 2026-09-18). Same marker
                            # the noise check-in sets, so it inherits the
                            # re-ask ladder already built for it.
                            session.answers["_audio_checkin_stage"] = (
                                session.stage
                            )
                        # Shared bank keeps this text byte-identical to the
                        # prewarmed audio (cache keyed on exact text) and
                        # localizes beyond en/hi.
                        idle_text = system_line(
                            idle_kind,
                            idle_language,
                        )
                        if no_answer_move:
                            # The hand-off line plus the question it hands
                            # off to, so the caller is not left waiting on
                            # another silence after being told we are
                            # moving on.
                            idle_text = " ".join(
                                part
                                for part in (idle_text, no_answer_move[1])
                                if str(part or "").strip()
                            )
                        record_system_turn(
                            session,
                            idle_text,
                            "idle_timeout" if give_up else "idle_check",
                            idle_kind,
                        )
                        mirror_live_call(
                            call_id,
                            idle_kind,
                        )
                        result = {
                            "type": "turn_result",
                            "call_id": call_id,
                            "turn_id": live_turn_id(session),
                            "stage": session.stage,
                            "transcript": "",
                            "customer_text": "",
                            "intent": (
                                "idle_timeout" if give_up else "idle_check"
                            ),
                            # "listen": see the empty-STT result above for
                            # why listen_again must not go over the wire.
                            "action": (
                                "end_call" if give_up else "listen"
                            ),
                            "end_call": bool(give_up),
                            "bot_text": idle_text,
                            "audio_url": "",
                            "audio_base64": "",
                            "audio_transport": "stream",
                            "tts_streaming": True,
                            "reply_language": idle_language,
                            "detected_language": idle_language,
                        }
                        await send_live_json(websocket, send_lock, result)
                        await cancel_active_tts()
                        tts_cancel_event = threading.Event()
                        tts_task = asyncio.create_task(
                            stream_live_tts(
                                websocket,
                                send_lock,
                                call_id,
                                result,
                                tts_cancel_event,
                            )
                        )
                        # The idle line is now the current line; nothing
                        # older may be resumed after it.
                        active_tts_result = result
                        interrupted_line = None
                    continue

                utterance_start_run += 1
                if utterance_start_run < max(1, LIVE_VAD_START_FRAMES):
                    continue
                utterance_start_run = 0

                speaking = True
                lagging_reask_at = 0.0
                # Not over a holding line: the question it covers was
                # already heard in full, so speech there is a real answer.
                utterance_into_line_ms = (
                    (time.perf_counter() - bot_audio_started_at) * 1000.0
                    if bot_audio_started_at > 0.0
                    and bot_line_playing()
                    and (filler_task is None or filler_task.done())
                    else None
                )
                utterance_line_options_ms = question_options_start_ms(
                    active_tts_result,
                    (bot_line_until - bot_audio_started_at) * 1000.0
                    if bot_line_until > bot_audio_started_at > 0.0
                    else 0.0,
                )
                # Snapshot the idle clock before crediting this utterance:
                # if it turns out to be a wordless noise blip the credit is
                # rolled back below. Traffic/voicemail noise every <75s used
                # to reset both the clock AND the reprompt counter here, so
                # noisy dead lines never idled out and ran to the 480s hard
                # cap (2026-09-03 batch: zombies at 481-507s). The reprompt
                # counter now only resets on a recognized transcript.
                idle_clock_before_utterance = last_interaction
                last_interaction = time.perf_counter()
                initial_audio = bytes(prebuffer)
                utterance.extend(initial_audio)
                prebuffer.clear()
                voiced_ms = chunk_ms
                total_ms = chunk_ms
                silence_ms = 0.0
                speech_start_sent = False
                barge_run_ms = chunk_ms
                barge_rejects_logged.clear()

                current_language = normalize_language(
                    store.get_session(call_id).preferred_language
                    or "en-IN"
                )
                recognizer = LiveStreamingRecognizer(
                    current_language,
                    call_id,
                )
                recognizer.start()
                recognizer.feed(initial_audio)
                continue

            utterance.extend(audio_chunk)
            total_ms += chunk_ms

            if recognizer is not None:
                recognizer.feed(audio_chunk)

            streaming_text = ""
            if recognizer is not None:
                streaming_text = str(
                    recognizer.final_transcript
                    or recognizer.interim_transcript
                    or ""
                ).strip()

            if voiced:
                voiced_ms += chunk_ms
                silence_ms = 0.0
                barge_run_ms += chunk_ms

                if not speech_start_sent:
                    fire = False
                    reject_reason = ""
                    interrupts_bot = False
                    # "Sending finished" is not "line finished": chunks go
                    # out faster than real time, and a prerecorded WAV clip
                    # is handed to FreeSWITCH in ~4ms and then plays for
                    # 5s. Judging only by the task, every caller sound past
                    # 200ms during such a clip read as speech at an idle
                    # bot: speech_start went out (the controller cut the
                    # question mid-sentence) with cut=False, so the grace
                    # window, the word gate and both delivery gates were
                    # all bypassed and the caller's trailing words were
                    # stored as the answer to a question he never heard
                    # (LOCAL-5d4ad7dd9930, 2026-10-16, after PLAYBACK_MODE=
                    # wav). bot_line_until is the playout estimate.
                    line_audio_active = (
                        tts_task is not None and not tts_task.done()
                    ) or time.perf_counter() < bot_line_until
                    bot_speaking = line_audio_active or (
                        filler_task is not None
                        and not filler_task.done()
                    )

                    if not barge_in_enabled and bot_speaking:
                        # Campaign has barge-in off: never interrupt bot
                        # audio. Speech after playback still fires below.
                        reject_reason = "campaign_disabled"
                    elif not LIVE_BARGE_V2:
                        fire = voiced_ms >= LIVE_BARGE_IN_CONFIRM_MS
                        interrupts_bot = fire
                    else:
                        now = time.perf_counter()
                        barge_text = streaming_text
                        # On an echoing line the first interim words are
                        # usually the bot's own sentence coming back.
                        if (
                            echo_latched
                            and barge_text
                            and words_all_from(
                                barge_text,
                                store.get_session(call_id).last_bot_text,
                            )
                        ):
                            barge_text = ""
                        fire, reject_reason, interrupts_bot = (
                            evaluate_barge_in_v2(
                                barge_run_ms=barge_run_ms,
                                since_connect_ms=(
                                    (now - connected_at) * 1000.0
                                ),
                                since_bot_audio_ms=(
                                    (now - bot_audio_started_at)
                                    * 1000.0
                                    if bot_audio_started_at > 0.0
                                    else None
                                ),
                                tts_active=line_audio_active,
                                filler_active=(
                                    filler_task is not None
                                    and not filler_task.done()
                                ),
                                greeting_active=not any_turn_finished,
                                streaming_text=barge_text,
                                voiced_ms=voiced_ms,
                                echo_latched=echo_latched,
                            )
                        )

                    if fire:
                        speech_start_sent = True
                        if interrupts_bot:
                            bot_line_until = 0.0
                            state.stats["barge_confirmed"] = (
                                state.stats.get("barge_confirmed", 0)
                                + 1
                            )

                        # Remember the line this cut: if the "speech" later
                        # dissolves as noise, the line is re-spoken instead
                        # of leaving half a sentence (BJ/BJP, 2026-09-09).
                        if (
                            interrupts_bot
                            and active_tts_result is not None
                            and line_audio_active
                        ):
                            interrupted_line = {
                                "result": active_tts_result,
                                "at": time.perf_counter(),
                            }
                            # Question cut before it could be heard: mark
                            # the session so the engine's delivery gate
                            # refuses loose captures from this utterance.
                            played_ms = (
                                (now - bot_audio_started_at) * 1000.0
                                if bot_audio_started_at > 0.0
                                else 0.0
                            )
                            # Only question-bearing lines set the marker.
                            # Barging an idle check or the faint-speech
                            # line means answering a question that already
                            # played in full earlier; forcing an exact
                            # echo there would re-ask at a caller who just
                            # answered (final review, 2026-09-10).
                            _cut_intent = str(
                                active_tts_result.get("intent") or ""
                            )
                            if (
                                LIVE_QUESTION_DELIVERY_MIN_MS > 0
                                and played_ms
                                < LIVE_QUESTION_DELIVERY_MIN_MS
                                and _cut_intent
                                not in (
                                    "idle_check",
                                    "idle_timeout",
                                    "faint_speech",
                                )
                            ):
                                try:
                                    _gate_session = store.get_session(
                                        call_id
                                    )
                                    _gate_session.answers[
                                        "_question_undelivered_stage"
                                    ] = _gate_session.stage
                                except Exception:
                                    pass
                                if early_silence_ms < LIVE_VAD_SILENCE_MS:
                                    early_silence_ms = LIVE_VAD_SILENCE_MS
                                    logger.info(
                                        "EARLY_SILENCE_EXTENDED call_id=%s "
                                        "ms=%s",
                                        call_id,
                                        early_silence_ms,
                                    )

                        if tts_cancel_event is not None:
                            tts_cancel_event.set()

                        if filler_cancel_event is not None:
                            filler_cancel_event.set()

                        # Distinct labels: BARGE_IN_CONFIRMED only when bot
                        # audio was actually cut. A plain speech-start while
                        # the bot is idle used to share the label, so every
                        # normal caller turn was counted as a "barge-in" in
                        # log analyses (283 of 287 events on 2026-09-02).
                        logger.info(
                            "%s "
                            "call_id=%s voiced_ms=%.2f run_ms=%.2f "
                            "rms=%s noise_floor=%s webrtcvad=%s "
                            "v2=%s cut=%s word=%r",
                            "BARGE_IN_CONFIRMED"
                            if interrupts_bot
                            else "SPEECH_START",
                            call_id,
                            voiced_ms,
                            barge_run_ms,
                            rms,
                            speech_detector.noise_floor,
                            speech_detector.using_webrtc,
                            LIVE_BARGE_V2,
                            interrupts_bot,
                            streaming_text[:60],
                        )

                        await send_live_json(
                            websocket,
                            send_lock,
                            {
                                "type": "speech_start",
                                "call_id": call_id,
                                "timestamp_ms": int(
                                    time.time() * 1000
                                ),
                                "confirmed_ms": round(voiced_ms, 2),
                                "rms": rms,
                                "noise_floor": (
                                    speech_detector.noise_floor
                                ),
                            },
                        )
                    elif (
                        reject_reason
                        and reject_reason != "short_run"
                        and reject_reason not in barge_rejects_logged
                    ):
                        # Once per utterance per reason; frames arrive
                        # every 20ms and would otherwise flood the log.
                        barge_rejects_logged.add(reject_reason)
                        reject_key = f"barge_rejected_{reject_reason}"
                        state.stats[reject_key] = (
                            state.stats.get(reject_key, 0) + 1
                        )
                        logger.info(
                            "BARGE_IN_REJECTED "
                            "call_id=%s reason=%s run_ms=%.2f "
                            "voiced_ms=%.2f rms=%s",
                            call_id,
                            reject_reason,
                            barge_run_ms,
                            voiced_ms,
                            rms,
                        )
            else:
                silence_ms += chunk_ms
                # Natural speech carries 20-100ms micro-gaps between words;
                # zeroing the run on every silent frame meant the run could
                # never reach the 1200ms word-timeout valve, making that
                # valve unreachable in practice (LOCAL-2ce0a5d50661). The
                # run survives a gap shorter than the noise-reset window
                # and still resets on any real pause.
                if silence_ms >= LIVE_BARGE_IN_NOISE_RESET_MS:
                    barge_run_ms = 0.0

                if LIVE_BARGE_V2:
                    # Retention is about real speech, not the barge
                    # gate: V1 compared against LIVE_BARGE_IN_CONFIRM_MS
                    # (deployed: 700ms), silently discarding short real
                    # answers like "हाँ" on a 180ms pause.
                    discard_as_noise = (
                        not speech_start_sent
                        and silence_ms >= LIVE_BARGE_IN_NOISE_RESET_MS
                        and voiced_ms < LIVE_VAD_MIN_SPEECH_MS
                        and not streaming_text
                    )
                else:
                    discard_as_noise = (
                        not speech_start_sent
                        and voiced_ms < LIVE_BARGE_IN_CONFIRM_MS
                        and silence_ms >= LIVE_BARGE_IN_NOISE_RESET_MS
                    )

                if discard_as_noise:
                    if recognizer is not None:
                        recognizer.finish()

                    speaking = False
                    utterance = bytearray()
                    recognizer = None
                    voiced_ms = 0.0
                    silence_ms = 0.0
                    total_ms = 0.0
                    speech_start_sent = False
                    speech_detector.reset()
                    barge_rejects_logged.clear()
                    continue

            enough_speech = (
                voiced_ms >= LIVE_VAD_MIN_SPEECH_MS
            )

            early_budget_ms = float(early_silence_ms)
            hard_budget_ms = float(LIVE_VAD_SILENCE_MS)
            if silence_ms >= min(early_budget_ms, hard_budget_ms):
                # Only at a decision point: the budgets never shrink, so
                # nothing can end before the base pause anyway. The answer
                # depends only on the stage and the interim text, so it is
                # worked out once per change, not per 20ms frame (the phrase
                # matchers on every frame of 30 calls showed up as event-loop
                # lag on the 2026-10-15 12:08 batch).
                stage_def_now = current_stage_def()
                budget_key = (id(stage_def_now), early_silence_ms, streaming_text)
                if budget_key != silence_budget_key:
                    silence_budget_key = budget_key
                    silence_budget = turn_silence_budget_ms(
                        stage_def_now, early_silence_ms, streaming_text
                    )
                early_budget_ms, hard_budget_ms = silence_budget
            early_end_of_speech = bool(
                streaming_text
                and silence_ms >= early_budget_ms
            )

            hard_end_of_speech = (
                silence_ms >= hard_budget_ms
            )

            maximum_reached = (
                total_ms
                >= LIVE_MAX_UTTERANCE_SECONDS * 1000
            )

            if enough_speech and (
                early_end_of_speech
                or hard_end_of_speech
                or maximum_reached
            ):
                discard_streak_exhausted = (
                    LIVE_WORDLESS_DISCARD_MAX_STREAK > 0
                    # Shared with the noise-text gate: both are silent
                    # ignores, and the caller's patience is one budget.
                    and wordless_streak + noise_text_streak
                    >= LIVE_WORDLESS_DISCARD_MAX_STREAK
                )
                if discard_streak_exhausted:
                    # Let this one through so the caller hears something.
                    logger.info(
                        "WORDLESS_DISCARD_STREAK_BROKEN call_id=%s "
                        "streak=%s voiced_ms=%.2f rms=%s",
                        call_id,
                        wordless_streak,
                        voiced_ms,
                        rms,
                    )

                wordless_candidate = (
                    LIVE_WORDLESS_DISCARD_MS > 0
                    and not streaming_text
                    and voiced_ms < LIVE_WORDLESS_DISCARD_MS
                    and not maximum_reached
                    and not discard_streak_exhausted
                )
                # Features BEFORE the discard decision: the 2026-09-11
                # morning calls (LOCAL-148a711b6e5a: six discards;
                # LOCAL-2fc861160366, LOCAL-5032a9bfc02d, LOCAL-71cd37f19075)
                # show quick short answers ("हाँ", "नहीं", "बताइए") landing
                # at voiced_ms 120-280 with LOUD speech-shaped envelopes
                # (faint_rms 186-1620, faint_mod 1.78-3.1) and being thrown
                # away as noise blips, after which the idle guard talked
                # over the caller. Audible + syllable-modulated audio is a
                # person; it skips the discard shortcut and takes the
                # normal turn path, whose batch-STT fallback demonstrably
                # recovers these ("53?", "हाँ जी" via EMPTY_STT_RECOVERED).
                # Rollback: LIVE_SPEECHLIKE_RMS_MIN=0 disables the rescue.
                faint_rms, faint_mod = 0.0, 0.0
                is_faint = False
                speechlike_rescue = False
                if wordless_candidate and LIVE_FAINT_SPEECH_MODE in (
                    "advisory", "active",
                ):
                    faint_rms, faint_mod = faint_speech_features(
                        bytes(utterance)
                    )
                    is_faint = (
                        0.0 < faint_rms <= LIVE_FAINT_RMS_MAX
                        and faint_mod >= LIVE_FAINT_MOD_MIN
                        and voiced_ms >= 100.0
                    )
                    speechlike_rescue = (
                        LIVE_FAINT_SPEECH_MODE == "active"
                        and LIVE_SPEECHLIKE_RMS_MIN > 0
                        and faint_rms >= LIVE_SPEECHLIKE_RMS_MIN
                        and faint_mod >= LIVE_SPEECHLIKE_MOD_MIN
                        and voiced_ms >= 100.0
                    )
                    if speechlike_rescue:
                        logger.info(
                            "WORDLESS_RESCUED_SPEECHLIKE call_id=%s "
                            "voiced_ms=%.2f faint_rms=%.1f faint_mod=%.2f",
                            call_id,
                            voiced_ms,
                            faint_rms,
                            faint_mod,
                        )

                if wordless_candidate and not speechlike_rescue:
                    # Fetched here, NOT reused from the loop: `session` is
                    # only ever assigned inside the idle-check branch, so
                    # reading it here crashed the media loop with
                    # UnboundLocalError the moment faint speech fired
                    # before any idle check (final review, 2026-09-10).
                    faint_session = store.get_session(call_id)
                    if is_faint:
                        logger.info(
                            "FAINT_SPEECH_DETECTED call_id=%s rms=%.1f "
                            "mod=%.2f voiced_ms=%.2f mode=%s stage=%s",
                            call_id,
                            faint_rms,
                            faint_mod,
                            voiced_ms,
                            LIVE_FAINT_SPEECH_MODE,
                            faint_session.stage,
                        )
                        state.stats["faint_speech_events"] = (
                            state.stats.get("faint_speech_events", 0) + 1
                        )
                    treat_as_faint = (
                        is_faint and LIVE_FAINT_SPEECH_MODE == "active"
                    )
                    if not treat_as_faint:
                        wordless_streak += 1
                        # faint_rms/faint_mod on every discard: the faint
                        # classifier has yet to fire in prod, and these
                        # two numbers against real calls are how its
                        # thresholds get tuned (final review, 2026-09-10).
                        logger.info(
                            "WORDLESS_DISCARD call_id=%s voiced_ms=%.2f "
                            "utterance_ms=%.2f rms=%s streak=%s "
                            "faint_rms=%.1f faint_mod=%.2f",
                            call_id,
                            voiced_ms,
                            total_ms,
                            rms,
                            wordless_streak,
                            faint_rms,
                            faint_mod,
                        )
                        state.stats["wordless_discards"] = (
                            state.stats.get("wordless_discards", 0) + 1
                        )
                        # Noise must not feed the idle clock: give back the
                        # credit taken at utterance start so the idle guard
                        # still fires on a line producing only noise blips.
                        # Faint speech keeps the credit: a talking caller
                        # is not idle.
                        last_interaction = idle_clock_before_utterance
                    if recognizer is not None:
                        recognizer.finish()
                    speaking = False
                    utterance = bytearray()
                    recognizer = None
                    voiced_ms = 0.0
                    silence_ms = 0.0
                    total_ms = 0.0
                    speech_start_sent = False
                    speech_detector.reset()
                    barge_run_ms = 0.0
                    barge_rejects_logged.clear()
                    # Faint speech gets the honest line, once per stage:
                    # the caller IS talking, so "are you on the line?"
                    # reads as an insult (LOCAL-249ddb0c972a: "क्या मैं
                    # इतना ज़ोर से बोला है?"). Say what we observed and
                    # ask them to come closer.
                    if (
                        treat_as_faint
                        and faint_line_stage != str(faint_session.stage)
                    ):
                        faint_line_stage = str(faint_session.stage)
                        faint_language = normalize_language(
                            faint_session.preferred_language or "en-IN"
                        )
                        faint_text = system_line(
                            "faint_speech",
                            faint_language,
                        )
                        if faint_text:
                            record_system_turn(
                                faint_session,
                                faint_text,
                                "faint_speech",
                                "faint_speech",
                            )
                            mirror_live_call(
                                call_id,
                                "faint_speech",
                            )
                            result = {
                                "type": "turn_result",
                                "call_id": call_id,
                                "turn_id": live_turn_id(faint_session),
                                "stage": faint_session.stage,
                                "transcript": "",
                                "customer_text": "",
                                "intent": "faint_speech",
                                "action": "listen",
                                "end_call": False,
                                "bot_text": faint_text,
                                "audio_url": "",
                                "audio_base64": "",
                                "audio_transport": "stream",
                                "tts_streaming": True,
                                "reply_language": faint_language,
                                "detected_language": faint_language,
                            }
                            await send_live_json(
                                websocket,
                                send_lock,
                                result,
                            )
                            await cancel_active_tts()
                            tts_cancel_event = threading.Event()
                            bot_audio_started_at = time.perf_counter()
                            active_tts_result = result
                            tts_task = asyncio.create_task(
                                stream_live_tts(
                                    websocket,
                                    send_lock,
                                    call_id,
                                    result,
                                    tts_cancel_event,
                                )
                            )
                            interrupted_line = None
                            continue
                    # The noise that cut a bot line has dissolved wordless:
                    # re-speak the cut line instead of leaving silence.
                    if (
                        interrupted_line is not None
                        and LIVE_BARGE_RESUME_MAX > 0
                        and barge_resumes < LIVE_BARGE_RESUME_MAX
                        and time.perf_counter() - interrupted_line["at"]
                        < LIVE_BARGE_RESUME_FRESH_SECONDS
                    ):
                        barge_resumes += 1
                        logger.info(
                            "BARGE_FALSE_RESUME call_id=%s resume=%s "
                            "trigger=wordless cut_text=%r",
                            call_id,
                            barge_resumes,
                            str(
                                interrupted_line["result"].get("bot_text")
                                or ""
                            )[:60],
                        )
                        await cancel_active_tts()
                        tts_cancel_event = threading.Event()
                        bot_audio_started_at = time.perf_counter()
                        active_tts_result = interrupted_line["result"]
                        tts_task = asyncio.create_task(
                            stream_live_tts(
                                websocket,
                                send_lock,
                                call_id,
                                active_tts_result,
                                tts_cancel_event,
                            )
                        )
                    interrupted_line = None
                    continue

                logger.info(
                    "LATENCY component=vad "
                    "call_id=%s voiced_ms=%.2f "
                    "silence_ms=%.2f utterance_ms=%.2f "
                    "early_end=%s hard_end=%s "
                    "streaming_text=%r maximum_reached=%s",
                    call_id,
                    voiced_ms,
                    silence_ms,
                    total_ms,
                    early_end_of_speech,
                    hard_end_of_speech,
                    streaming_text[:120],
                    maximum_reached,
                )
                # NOT reset here: an utterance with text can still be a
                # noise-text discard inside finish_utterance, and the two
                # gates share one consecutive-silence budget. Both reset
                # where a reply is actually produced.
                await finish_utterance()

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception(
            "FreeSWITCH media WebSocket failed for %s",
            call_id,
        )
    finally:
        pump_task.cancel()

        if recognizer is not None:
            recognizer.finish()

        if tts_cancel_event is not None:
            tts_cancel_event.set()

        if tts_task is not None and not tts_task.done():
            tts_task.cancel()

        if filler_cancel_event is not None:
            filler_cancel_event.set()

        if filler_task is not None and not filler_task.done():
            filler_task.cancel()

        state.websocket_connected = False
        state.last_event = "stream_disconnected"
        if not state.ended and not state.stream_closed_at:
            # Start the stream-closed clock; sweep_overrun_live_calls ends
            # the call if the controller's /end never arrives.
            state.stream_closed_at = time.time()
            mirror_live_call(call_id, "stream_disconnected")


@app.get("/api/v1/calls/{call_id}/audio/{turn_id}")
def get_live_call_audio(
    call_id: str,
    turn_id: str,
    token: str = "",
):
    validate_live_token(call_id, token)
    path = (
        LIVE_AUDIO_DIR
        / safe_filename(call_id, "call")
        / f"{safe_filename(turn_id, 'turn')}.wav"
    )
    if path.is_file():
        return FileResponse(
            path,
            media_type="audio/wav",
            filename=path.name,
        )
    # The WAV was synthesized on another instance; serve the shared copy.
    # Without this, cross-instance fetches 404ed and the VM controller
    # hung up answered calls (2026-09-03).
    content = campaign_storage.download_bytes(
        _live_audio_object_name(call_id, turn_id)
    )
    if content:
        return Response(content=content, media_type="audio/wav")
    raise HTTPException(status_code=404, detail="Live-call audio was not found")


@app.get(
    "/api/v1/learned-intents",
    dependencies=[Depends(verify_client_api_key)],
)
def list_learned_intents(
    campaign_id: str = "",
    limit: int = 500,
):
    """Audit view of the relearning store, ranked by hit count."""

    entries = intent_memory.list_entries(
        campaign_id=campaign_id,
        limit=max(1, min(int(limit), 2000)),
    )
    return {
        "count": len(entries),
        "learning_enabled": intent_memory.LEARN_ENABLED,
        "entries": entries,
    }


@app.delete(
    "/api/v1/learned-intents/{doc_id}",
    dependencies=[Depends(verify_client_api_key)],
)
def delete_learned_intent(doc_id: str):
    """Revert one learned entry (both tiers must be deleted separately;
    the GET view lists each tier's doc_id)."""

    if not intent_memory.delete_entry(doc_id):
        raise HTTPException(
            status_code=404,
            detail="Learned intent was not found",
        )
    return {"status": "deleted", "doc_id": doc_id}


@app.post(
    "/api/v1/calls/{call_id}/event",
    dependencies=[Depends(verify_client_api_key)],
)
def record_live_call_event(
    call_id: str,
    req: LiveCallEventRequest,
):
    with live_calls_lock:
        state = live_calls.get(call_id)
        if state is not None:
            event_record = req.model_dump()
            state.last_event = req.event
            state.event_history.append(event_record)
            if len(state.event_history) > 100:
                state.event_history = state.event_history[-100:]
            return {
                "status": "accepted",
                "call_id": call_id,
                "event": req.event,
            }

    # Multi-instance: controller event posts round-robin across instances,
    # so most land where the call is NOT held in memory; before 2026-09-03
    # every one of those 404ed (1,100+ warnings per 2h in the controller
    # journal). The owning instance tracks its own stats from the media
    # loop, so this telemetry is duplicative -- acknowledge it if the call
    # exists anywhere, rather than adopting state (a second in-memory copy
    # would just become sweeper bait).
    known = call_id in store.sessions
    if not known:
        shared = state_store.get_state_store()
        known = bool(shared and shared.get("live_calls", call_id))
    if not known:
        raise HTTPException(
            status_code=404, detail="Live call was not found"
        )
    return {
        "status": "accepted-remote",
        "call_id": call_id,
        "event": req.event,
    }


@app.post(
    "/api/v1/calls/{call_id}/end",
    dependencies=[Depends(verify_client_api_key)],
)
def end_live_call(
    call_id: str,
    req: LiveCallEndRequest,
):
    with live_calls_lock:
        state = live_calls.get(call_id)

    if state is None:
        # The call may have been served by another instance. Adopt it from
        # the persisted session so the transcript upload and COST_SUMMARY
        # still happen exactly once, on whichever instance got the /end.
        if call_id not in store.sessions and not restore_live_session(
            call_id
        ):
            raise HTTPException(
                status_code=404, detail="Live call was not found"
            )
        adopted_session = store.sessions[call_id]
        state = LiveCallState(
            call_id=call_id,
            freeswitch_uuid=req.freeswitch_uuid or "",
            campaign_id=adopted_session.campaign_id,
            stream_token="",
        )
        if req.duration_seconds:
            # Backfill start time so the dashboard duration stays accurate.
            state.created_at = time.time() - float(req.duration_seconds)
        with live_calls_lock:
            state = live_calls.setdefault(call_id, state)

    with live_calls_lock:
        state.ended = True
        state.ended_at = time.time()
        state.websocket_connected = False
        state.last_event = "call_ended"
        state.event_history.append({
            "event": "call_ended",
            **req.model_dump(),
            "timestamp": time.time(),
        })

    session = store.sessions.get(call_id)
    if session is not None:
        session.ended = True
        try:
            transcript_object = (
                f"{campaign_storage.prefix}/"
                f"{campaign_storage.campaign_key(session.campaign_id)}/"
                f"calls/transcripts/{safe_filename(call_id, 'call')}.json"
            )
            campaign_storage.upload_text(
                transcript_object,
                json.dumps(
                    {
                        "call_id": call_id,
                        "campaign_id": session.campaign_id,
                        "ended_at": time.time(),
                        "reason": req.reason,
                        "duration_seconds": req.duration_seconds,
                        "transcript": session.transcript,
                    },
                    ensure_ascii=False,
                ),
                content_type="application/json; charset=utf-8",
            )
        except Exception:
            logger.exception(
                "Call transcript persistence failed: call_id=%s campaign_id=%s",
                call_id,
                session.campaign_id,
            )

    logger.info(
        "Live call ended: call_id=%s fs_uuid=%s reason=%s duration=%s",
        call_id,
        req.freeswitch_uuid,
        req.reason,
        req.duration_seconds,
    )
    try:
        cost = cost_meter.snapshot(
            call_id,
            duration_s=float(req.duration_seconds or 0.0),
        )
        logger.info(
            "COST_SUMMARY call_id=%s duration_s=%s total_usd=%s "
            "usd_per_min=%s stt_usd=%s tts_usd=%s llm_usd=%s units=%s",
            call_id,
            req.duration_seconds,
            cost.get("total_usd"),
            cost.get("usd_per_min"),
            cost.get("stt_usd"),
            cost.get("tts_usd"),
            cost.get("llm_usd"),
            json.dumps(cost.get("units") or {}),
        )
    except Exception:
        logger.debug("COST_SUMMARY failed for %s", call_id, exc_info=True)
    mirror_live_call(call_id, f"ended:{req.reason or 'unknown'}")
    reap_finished_live_calls()
    return {"status": "completed", "call_id": call_id}


@app.get("/sample-campaign")
def sample_campaign():
    possible_files = (
        "demo_support_feedback.yaml",
        "bfsi_flexipay_sample.yaml",
        "bfsi_flexi_pay_collection.yaml",
    )

    for filename in possible_files:
        path = (
            CAMPAIGN_DIR
            / filename
        )

        if path.exists():
            return {
                "script": path.read_text(
                    encoding="utf-8"
                )
            }

    raise HTTPException(
        status_code=404,
        detail=(
            "Sample campaign file was not found."
        ),
    )


# -------------------------------------------------------------------------
# Client campaign onboarding API (compile once and save as YAML)
# -------------------------------------------------------------------------

def compile_client_campaign(
    req: ClientCampaignCompileRequest,
) -> Tuple[Campaign, bool, Dict[str, Any]]:
    campaign_id = str(
        req.campaign_id or ""
    ).strip()

    campaign_name = str(
        req.campaign_name or ""
    ).strip()

    campaign_script = str(
        req.campaign_script or ""
    ).strip()

    if not campaign_id:
        raise ValueError(
            "campaign_id is required"
        )

    if not campaign_name:
        raise ValueError(
            "campaign_name is required"
        )

    if not campaign_script:
        raise ValueError(
            "campaign_script is required"
        )

    checksum = campaign_checksum(
        campaign_script
    )

    existing = store.campaigns.get(
        campaign_id
    )

    previous_version = int(
        (
            existing.config.get(
                "version",
                1,
            )
            if existing
            else 0
        )
        or 0
    )

    reused = bool(
        existing
        and not req.force_recompile
        and (
            existing.config.get(
                "source_checksum"
            )
            or campaign_checksum(
                existing.raw_script
            )
        )
        == checksum
    )

    # The requested languages must be known BEFORE compiling: the Gemini
    # prompt asks for dialogue in exactly these languages (the first Telugu
    # campaign compiled with zero Telugu lines because the prompt was fixed
    # to en/hi and languages were only applied after the fact).
    requested_default = normalize_language(
        req.default_language
        or (
            existing.config.get("default_language")
            if existing
            else ""
        )
        or "en-IN"
    )
    requested_supported: List[str] = []
    for language in [
        requested_default,
        *req.supported_languages,
        *(
            (existing.config.get("supported_languages") or [])
            if existing
            else []
        ),
    ]:
        normalized = normalize_language(language)
        if normalized and normalized not in requested_supported:
            requested_supported.append(normalized)

    requested_gender = (
        "male"
        if str(req.voice_gender or "").strip().lower() == "male"
        else "female"
    )
    requested_bot_name = str(req.bot_name or "").strip()[:60]

    if reused:
        campaign = existing
    else:
        campaign = store.upsert_campaign(
            campaign_id=campaign_id,
            campaign_name=campaign_name,
            campaign_script=campaign_script,
            status="DRAFT",
            source_filename="client_api",
            default_language=requested_default,
            supported_languages=requested_supported,
            voice_gender=requested_gender,
            bot_name=requested_bot_name,
        )

    selected_language = normalize_language(
        requested_default
        or campaign.config.get(
            "default_language",
            "en-IN",
        )
    )

    supported_languages: List[str] = []

    for language in [
        selected_language,
        *requested_supported,
        *(
            campaign.config.get(
                "supported_languages"
            )
            or []
        ),
    ]:
        normalized = normalize_language(
            language
        )

        if (
            normalized
            and normalized
            not in supported_languages
        ):
            supported_languages.append(
                normalized
            )

    customer_variables = dict(
        campaign.config.get(
            "customer_variables"
        )
        or {}
    )

    # Runtime customer identity is intentionally not accepted from this API.
    # customer_name/customer_id/language arrive through the SIP headers and
    # are added by /api/v1/calls/start. Fixed campaign facts belong in the
    # campaign script and compiled YAML.

    customer_variables.setdefault(
        "customer_name",
        "",
    )

    customer_variables[
        "campaign_name"
    ] = campaign_name

    # bot_name is usable as a {bot_name} placeholder in stage text, and the
    # runtime identity answer reads bot_identity.name.
    bot_identity = dict(
        campaign.config.get("bot_identity") or {}
    )
    if requested_bot_name:
        bot_identity["name"] = requested_bot_name
    elif not str(bot_identity.get("name") or "").strip():
        bot_identity["name"] = (
            "Arjun" if requested_gender == "male" else "Avni"
        )
    customer_variables["bot_name"] = str(
        bot_identity.get("name") or ""
    )

    version = (
        previous_version
        if reused
        else previous_version + 1
    )

    campaign.campaign_name = campaign_name
    campaign.status = "DRAFT"
    campaign.source_filename = "client_api"

    campaign.config.update({
        "campaign_id": campaign_id,
        "campaign_name": campaign_name,
        "status": "DRAFT",
        "campaign_source": "client_api",
        "source_type": "client_api",
        "client_id": str(
            req.client_id
            or "default-client"
        ).strip(),
        "default_language": selected_language,
        "supported_languages": supported_languages,
        "customer_variables": customer_variables,
        "bot_identity": bot_identity,
        "voice_options": {
            "barge_in": bool(req.barge_in),
            "gender": requested_gender,
        },
        "source_checksum": checksum,
        "version": max(
            version,
            1,
        ),
        "reused_existing_flow": reused,
    })

    if hasattr(
        campaign,
        "source_type",
    ):
        campaign.source_type = (
            "client_api"
        )

    if hasattr(
        campaign,
        "client_id",
    ):
        campaign.client_id = (
            campaign.config[
                "client_id"
            ]
        )

    validation = validate_and_simulate_campaign(
        campaign.config,
        campaign_id,
    )

    if (
        not validation["validation_passed"]
        and not reused
        and campaign.config.get("compiled_by") == "gemini"
        and MAX_GEMINI_COMPILE_REPAIR_ATTEMPTS > 0
    ):
        preserved_metadata = {
            key: campaign.config.get(key)
            for key in _REPAIR_PRESERVED_KEYS
        }

        # Repair is not monotonic: a later attempt can fix the error it was
        # given and break something that was already right. On the client's
        # INDO_GYSER_INSTALLATION compile (2026-09-08) attempt 1 was left
        # with one error and attempt 2 with three, having wrecked a greeting
        # that had been correct, and the client was shown the worse list
        # because the loop simply kept whatever came last. Keep the closest
        # candidate instead, so a repair can never hand back something worse
        # than it received.
        best_config = campaign.config
        best_validation = validation
        best_errors = len(validation["errors"])

        for repair_attempt in range(
            1,
            MAX_GEMINI_COMPILE_REPAIR_ATTEMPTS + 1,
        ):
            repaired_config = repair_compiled_campaign(
                campaign_id=campaign_id,
                campaign_name=campaign_name,
                source_text=campaign_script,
                current_config=campaign.config,
                validation_errors=validation["errors"],
                repair_attempt=repair_attempt,
                validation_warnings=validation.get("warnings"),
            )

            if repaired_config is None:
                continue

            campaign.config = repaired_config

            campaign.config.update({
                key: value
                for key, value
                in preserved_metadata.items()
                if value is not None
            })

            campaign.config["status"] = "DRAFT"
            campaign.config["compiled_by"] = "gemini"
            campaign.config["compile_repaired"] = True
            campaign.config[
                "compile_repair_attempts"
            ] = repair_attempt

            validation = validate_and_simulate_campaign(
                campaign.config,
                campaign_id,
            )

            logger.info(
                "Campaign repair result: campaign_id=%s "
                "attempt=%s validation_passed=%s errors=%s",
                campaign_id,
                repair_attempt,
                validation["validation_passed"],
                validation["errors"],
            )

            if validation["validation_passed"]:
                best_config = campaign.config
                best_validation = validation
                break

            if len(validation["errors"]) < best_errors:
                best_config = campaign.config
                best_validation = validation
                best_errors = len(validation["errors"])

        if not validation["validation_passed"]:
            if best_config is not campaign.config:
                logger.info(
                    "Campaign repair kept best attempt: campaign_id=%s "
                    "errors=%s discarded=%s",
                    campaign_id,
                    best_errors,
                    len(validation["errors"]),
                )
            campaign.config = best_config
            validation = best_validation

    # A campaign that passes but carries advice never improved, because
    # warnings were only ever rendered for a human reviewer. One advisory pass
    # is attempted, and its result is kept ONLY if it still passes validation
    # and carries strictly fewer warnings. A correct campaign is never traded
    # for a tidier one: on any doubt the original stands (2026-09-07).
    if (
        validation["validation_passed"]
        and validation.get("warnings")
        and not reused
        and campaign.config.get("compiled_by") == "gemini"
        and MAX_GEMINI_COMPILE_REPAIR_ATTEMPTS > 0
    ):
        improved, improved_validation = _advisory_repair_pass(
            campaign_id=campaign_id,
            campaign_name=campaign_name,
            source_text=campaign_script,
            config=campaign.config,
            validation=validation,
        )
        if improved is not None:
            campaign.config = improved
            validation = improved_validation

    if not validation[
        "validation_passed"
    ]:
        # Do not leave a newly generated invalid campaign in the in-memory
        # store. Existing callable state is restored when recompilation fails.
        if existing is None:
            store.campaigns.pop(
                campaign_id,
                None,
            )
        else:
            store.campaigns[
                campaign_id
            ] = existing

        raise CampaignValidationError(validation)

    if AUTO_APPROVE_VALID_CAMPAIGNS:
        campaign.status = "APPROVED"
        campaign.config[
            "status"
        ] = "APPROVED"
        campaign.config[
            "auto_approved"
        ] = True
        campaign.config[
            "approved_at"
        ] = time.time()
        campaign.config[
            "approval_method"
        ] = "strict_automatic_validation"
    else:
        campaign.status = "DRAFT"
        campaign.config[
            "status"
        ] = "DRAFT"
        campaign.config[
            "auto_approved"
        ] = False

    try:
        record_path = persist_campaign(
            campaign
        )
    except Exception:
        # An automatically approved campaign is callable only after durable
        # persistence succeeds. Never leave a failed write active in memory.
        if existing is None:
            store.campaigns.pop(
                campaign_id,
                None,
            )
        else:
            store.campaigns[
                campaign_id
            ] = existing
        raise

    if campaign.status == "APPROVED" and not reused:
        enqueue_campaign_audio_build(campaign)

    logger.info(
        "Client campaign compiled: client_id=%s "
        "campaign_id=%s version=%s reused=%s status=%s "
        "stages=%s local_intents=%s yaml=%s",
        campaign.config.get("client_id"),
        campaign_id,
        campaign.config.get("version"),
        reused,
        campaign.status,
        validation.get("stage_count"),
        validation.get(
            "local_intent_count"
        ),
        record_path,
    )

    return campaign, reused, validation


@app.post(
    "/api/v1/campaigns/compile",
    dependencies=[
        Depends(
            verify_client_api_key
        )
    ],
)
def compile_campaign_api(
    req: ClientCampaignCompileRequest,
):
    """
    Client-facing endpoint.

    The client sends the campaign ID, campaign name and complete
    campaign script once. The service compiles the local intents and
    stage flow, validates it and saves the compiled YAML.
    """

    try:
        campaign, reused, validation = (
            compile_client_campaign(
                req
            )
        )

        return {
            "result": (
                "reused"
                if reused
                else "compiled"
            ),
            "compiled": True,
            "campaign_id": (
                campaign.campaign_id
            ),
            "campaign_name": (
                campaign.campaign_name
            ),
            "client_id": campaign.config.get(
                "client_id"
            ),
            "version": campaign.config.get(
                "version",
                1,
            ),
            "status": campaign.status,
            "auto_approved": bool(
                campaign.config.get(
                    "auto_approved"
                )
            ),
            "audio_status": campaign.config.get(
                "audio_status",
                "disabled",
            ),
            "compile_depth_score": validation.get(
                "compile_depth_score",
                0,
            ),
            "fact_coverage": validation.get(
                "fact_coverage",
                {},
            ),
            "fact_questionnaire": validation.get(
                "fact_questionnaire",
                [],
            ),
            "source_checksum": (
                campaign.config.get(
                    "source_checksum"
                )
            ),
            "stage_count": validation.get(
                "stage_count",
                0,
            ),
            "local_intent_count": (
                validation.get(
                    "local_intent_count",
                    0,
                )
            ),
            "validation_passed": (
                validation.get(
                    "validation_passed",
                    False,
                )
            ),
            "validation_warnings": (
                validation.get(
                    "warnings",
                    [],
                )
            ),
            "yaml_endpoint": (
                "/api/v1/campaigns/"
                f"{campaign.campaign_id}"
                "/yaml"
            ),
            "message": (
                "Campaign YAML passed strict validation, was "
                "automatically approved, and is ready for calls."
                if campaign.status == "APPROVED"
                else (
                    "Campaign YAML passed validation and was saved "
                    "as DRAFT because automatic approval is disabled."
                )
            ),
        }

    except CampaignValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(exc),
                "validation_errors": exc.validation.get("errors", []),
                "compile_depth_score": exc.validation.get(
                    "compile_depth_score",
                    0,
                ),
                "fact_gaps": exc.validation.get("fact_gaps", []),
                "fact_questionnaire": exc.validation.get(
                    "fact_questionnaire",
                    [],
                ),
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc


@app.post(
    "/api/v1/campaigns/{campaign_id}/approved-facts",
    dependencies=[Depends(verify_client_api_key)],
)
def append_approved_facts_api(
    campaign_id: str,
    req: ApprovedFactsRequest,
):
    """Append client-approved facts as a versioned source and recompile."""

    try:
        existing = store.get_campaign(campaign_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    facts = [
        re.sub(r"\s+", " ", str(fact or "")).strip()
        for fact in req.facts
        if str(fact or "").strip()
    ]
    if not facts:
        raise HTTPException(
            status_code=422,
            detail="At least one non-empty approved fact is required.",
        )
    source_id = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        req.source_id,
    ).strip("._-")
    if not source_id:
        raise HTTPException(status_code=422, detail="Invalid source_id.")
    appended_source = (
        str(existing.raw_script or "").rstrip()
        + f"\n\n[SOURCE: {source_id}]\n"
        + "\n".join(f"- {fact}" for fact in facts)
    )
    compile_request = ClientCampaignCompileRequest(
        client_id=str(
            existing.config.get("client_id") or "default-client"
        ),
        campaign_id=campaign_id,
        campaign_name=existing.campaign_name,
        campaign_script=appended_source,
        default_language=str(
            existing.config.get("default_language") or "en-IN"
        ),
        supported_languages=list(
            existing.config.get("supported_languages") or []
        ),
        customer_variables=dict(
            existing.config.get("customer_variables") or {}
        ),
        force_recompile=True,
    )
    try:
        campaign, _, validation = compile_client_campaign(compile_request)
    except CampaignValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(exc),
                "fact_gaps": exc.validation.get("fact_gaps", []),
                "fact_questionnaire": exc.validation.get(
                    "fact_questionnaire",
                    [],
                ),
            },
        ) from exc
    approvals = list(campaign.config.get("approved_fact_sources") or [])
    approvals.append(
        {
            "source_id": source_id,
            "approved_by": req.approved_by,
            "approved_at": time.time(),
            "fact_count": len(facts),
        }
    )
    campaign.config["approved_fact_sources"] = approvals
    persist_campaign(campaign)
    return {
        "campaign_id": campaign_id,
        "status": campaign.status,
        "audio_status": campaign.config.get("audio_status", "disabled"),
        "version": campaign.config.get("version", 1),
        "compile_depth_score": validation.get("compile_depth_score", 0),
        "fact_coverage": validation.get("fact_coverage", {}),
        "fact_questionnaire": validation.get("fact_questionnaire", []),
    }


@app.post(
    "/api/v1/campaigns/{campaign_id}/build-audio-cache",
    dependencies=[Depends(verify_client_api_key)],
)
def request_campaign_audio_cache(
    campaign_id: str,
):
    """Queue prerecorded audio for a campaign approved before prewarm existed."""

    try:
        campaign = store.get_campaign(campaign_id)
    except KeyError as exc:
        # Same read-through as /calls/start: a freshly compiled campaign
        # lives on one instance until the others reload. On 2026-09-03 this
        # 404 cost an uploaded campaign its audio prewarm entirely.
        if not load_campaign_read_through(campaign_id):
            raise HTTPException(
                status_code=404, detail=str(exc)
            ) from exc
        campaign = store.get_campaign(campaign_id)

    if campaign.status != "APPROVED":
        raise HTTPException(
            status_code=409,
            detail=(
                f"Campaign {campaign_id} is {campaign.status}. "
                "Only APPROVED campaigns get a prerecorded cache."
            ),
        )

    validation = validate_compiled_campaign(campaign.config)
    if validation["live_blocking_errors"]:
        raise HTTPException(
            status_code=409,
            detail={
                "message": (
                    "Campaign cannot take live calls, so caching its "
                    "audio would waste synthesis spend."
                ),
                "campaign_id": campaign_id,
                "validation_errors": validation["live_blocking_errors"],
            },
        )

    status = enqueue_campaign_audio_build(campaign)
    return {
        "campaign_id": campaign_id,
        "audio_status": status,
        "audio_task_name": campaign.config.get("audio_task_name", ""),
    }


@app.get(
    "/api/v1/campaigns/{campaign_id}/answer-rate",
    dependencies=[Depends(verify_client_api_key)],
)
def campaign_answer_rate_api(
    campaign_id: str,
    limit: int = 500,
):
    try:
        store.get_campaign(campaign_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    prefix = (
        f"{campaign_storage.prefix}/"
        f"{campaign_storage.campaign_key(campaign_id)}/"
        "calls/transcripts/"
    )
    documents = []
    for object_name in campaign_storage.list_objects(prefix, limit=limit):
        text = campaign_storage.download_text(object_name)
        if not text:
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(
                "Ignoring invalid call transcript object: %s",
                object_name,
            )
            continue
        if isinstance(value, dict):
            documents.append(value)
    return {
        "campaign_id": campaign_id,
        "transcript_count": len(documents),
        **mine_call_transcripts(documents),
    }


@app.post(
    "/api/v1/campaigns/{campaign_id}/draft-unanswered",
    dependencies=[Depends(verify_client_api_key)],
)
def draft_unanswered_api(
    campaign_id: str,
    limit: int = 500,
):
    """Draft grounded intent additions; every proposal remains unapproved."""

    metrics = campaign_answer_rate_api(campaign_id, limit=limit)
    clusters = metrics.get("unanswered_clusters") or []
    if not clusters:
        return {
            "campaign_id": campaign_id,
            "status": "nothing_to_draft",
            "proposals": [],
        }
    if not gemini_backend_ready() or types is None:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured for grounded proposal drafting.",
        )
    campaign = store.get_campaign(campaign_id)
    approved_context = {
        "fact_skeleton": campaign.config.get("fact_skeleton") or [],
        "business_rules": campaign.config.get("business_rules") or [],
        "local_intents": campaign.config.get("local_intents") or {},
    }
    prompt = f"""
You are drafting pending-review local intent improvements from real call gaps.
Use only APPROVED_CONTEXT. Never invent a fact.
For each cluster, return answerable=false if the approved context cannot answer.
If answerable, include exact source_refs from APPROVED_CONTEXT, an intent key,
at least 8 English/Hinglish/Devanagari phrases, and en-IN + hi-IN answers.
All output is pending approval; do not claim it is approved.

APPROVED_CONTEXT:
{json.dumps(approved_context, ensure_ascii=False)[:50000]}

UNANSWERED_CLUSTERS:
{json.dumps(clusters[:30], ensure_ascii=False)}

Return JSON only:
{{"proposals":[{{"cluster_id":"1","answerable":false,
"intent":"","phrases":[],"answer_by_language":{{}},
"source_refs":[],"reason":""}}]}}
"""
    try:
        client = make_gemini_client()
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.7-flash"),
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.05,
                response_mime_type="application/json",
            ),
        )
        data = json.loads(response.text or "{}")
    except Exception as exc:
        logger.exception(
            "Unanswered proposal drafting failed: campaign_id=%s",
            campaign_id,
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    known_refs = {
        str(fact.get("source_ref") or "")
        for seed in approved_context["fact_skeleton"]
        if isinstance(seed, dict)
        for fact in seed.get("facts") or []
        if isinstance(fact, dict)
    }
    proposals = []
    for raw in data.get("proposals") or []:
        if not isinstance(raw, dict):
            continue
        source_refs = [
            str(ref)
            for ref in raw.get("source_refs") or []
            if str(ref) in known_refs
        ]
        answerable = bool(raw.get("answerable")) and bool(source_refs)
        proposals.append(
            {
                **raw,
                "answerable": answerable,
                "source_refs": source_refs,
                "status": "pending_approval",
            }
        )
    return {
        "campaign_id": campaign_id,
        "status": "pending_approval",
        "proposals": proposals,
    }


@app.post(
    "/api/v1/campaigns/compile-file",
    dependencies=[
        Depends(
            verify_client_api_key
        )
    ],
)
async def compile_campaign_file_api(
    campaign_id: str = Form(...),
    campaign_name: str = Form(...),
    client_id: str = Form(
        "default-client"
    ),
    default_language: str = Form(
        "en-IN"
    ),
    customer_variables_json: str = Form(
        "{}"
    ),
    file: UploadFile = File(...),
):
    """
    Client-facing multipart alternative for DOCX, XLSX, CSV, PDF,
    TXT, YAML and JSON campaign documents.
    """

    filename = Path(
        file.filename
        or "campaign.txt"
    ).name

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded campaign file is empty."
            ),
        )

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=(
                "The uploaded campaign file is too large."
            ),
        )

    try:
        customer_variables = json.loads(
            customer_variables_json
            or "{}"
        )

        if not isinstance(
            customer_variables,
            dict,
        ):
            raise ValueError(
                "customer_variables_json must "
                "contain a JSON object."
            )

        extracted_text = extract_campaign_text(
            filename,
            content,
        )

        save_uploaded_source(
            campaign_id=campaign_id,
            filename=filename,
            content=content,
        )

        req = ClientCampaignCompileRequest(
            client_id=client_id,
            campaign_id=campaign_id,
            campaign_name=campaign_name,
            campaign_script=extracted_text,
            default_language=default_language,
            customer_variables=customer_variables,
        )

        campaign, reused, validation = (
            compile_client_campaign(
                req
            )
        )

        campaign.source_filename = filename
        campaign.config[
            "source_filename"
        ] = filename

        persist_campaign(
            campaign
        )
        enqueue_campaign_audio_build(campaign)

        return {
            "result": (
                "reused"
                if reused
                else "compiled"
            ),
            "compiled": True,
            "campaign_id": (
                campaign.campaign_id
            ),
            "campaign_name": (
                campaign.campaign_name
            ),
            "client_id": campaign.config.get(
                "client_id"
            ),
            "version": campaign.config.get(
                "version",
                1,
            ),
            "status": campaign.status,
            "audio_status": campaign.config.get(
                "audio_status",
                "disabled",
            ),
            "auto_approved": bool(
                campaign.config.get(
                    "auto_approved"
                )
            ),
            "source_filename": filename,
            "extracted_character_count": len(
                extracted_text
            ),
            "stage_count": validation.get(
                "stage_count",
                0,
            ),
            "local_intent_count": (
                validation.get(
                    "local_intent_count",
                    0,
                )
            ),
            "validation_passed": (
                validation.get(
                    "validation_passed",
                    False,
                )
            ),
            "validation_warnings": (
                validation.get(
                    "warnings",
                    [],
                )
            ),
            "yaml_endpoint": (
                "/api/v1/campaigns/"
                f"{campaign.campaign_id}"
                "/yaml"
            ),
            "message": (
                "Campaign file was compiled, strictly validated, "
                "automatically approved, and saved as YAML."
                if campaign.status == "APPROVED"
                else (
                    "Campaign file was compiled and validated, but "
                    "automatic approval is disabled."
                )
            ),
        }

    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "customer_variables_json must "
                "be valid JSON."
            ),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@app.get(
    "/api/v1/campaigns",
    dependencies=[
        Depends(
            verify_client_api_key
        )
    ],
)
def list_client_campaigns_api():
    return {
        "count": len(
            store.campaigns
        ),
        "campaigns": (
            store.list_campaigns()
        ),
    }


@app.get(
    "/api/v1/campaigns/{campaign_id}",
    dependencies=[
        Depends(
            verify_client_api_key
        )
    ],
)
def get_client_campaign_api(
    campaign_id: str,
):
    try:
        campaign = store.get_campaign(
            campaign_id
        )

        return campaign_response(
            campaign,
            include_raw_script=False,
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.get(
    "/api/v1/campaigns/{campaign_id}/yaml",
    response_class=PlainTextResponse,
    dependencies=[
        Depends(
            verify_client_api_key
        )
    ],
)
def get_client_campaign_yaml_api(
    campaign_id: str,
):
    try:
        store.get_campaign(
            campaign_id
        )

        path = campaign_record_path(
            campaign_id
        )

        yaml_text = ""
        if path.exists():
            yaml_text = path.read_text(
                encoding="utf-8"
            )

        if not yaml_text:
            try:
                yaml_text = (
                    campaign_storage.get_latest_yaml(
                        campaign_id
                    )
                    or ""
                )
            except Exception as exc:
                logger.warning(
                    "Could not read campaign YAML from Cloud Storage: %r",
                    exc,
                )

        if not yaml_text:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Compiled campaign YAML "
                    "was not found."
                ),
            )

        return PlainTextResponse(
            yaml_text,
            media_type=(
                "application/yaml; "
                "charset=utf-8"
            ),
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.post(
    "/api/v1/campaigns/{campaign_id}/approve",
    dependencies=[
        Depends(
            verify_client_api_key
        )
    ],
)
def approve_client_campaign_api(
    campaign_id: str,
):
    try:
        campaign = store.get_campaign(
            campaign_id
        )

        # Approval is the moment a campaign becomes callable, so the
        # simulated calls run here too -- not only on the compile path a
        # campaign may have taken days earlier under older gates.
        validation = validate_and_simulate_campaign(
            campaign.config,
            campaign_id,
        )

        if not validation["validation_passed"]:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": (
                        "Campaign cannot be approved because "
                        "its compiled YAML failed validation."
                    ),
                    "campaign_id": campaign_id,
                    "validation_errors": validation["errors"],
                },
            )

        campaign = store.approve_campaign(
            campaign_id
        )

        persist_campaign(
            campaign
        )

        # Approval is the moment a campaign becomes callable, so its static
        # audio must be built now; previously only the compile path enqueued
        # a build and campaigns approved here went live with cold TTS.
        audio_build = "skipped"
        try:
            audio_build = enqueue_campaign_audio_build(campaign)
        except Exception:
            logger.exception(
                "Audio build enqueue failed on approve: %s", campaign_id
            )

        return {
            "campaign_id": campaign_id,
            "status": campaign.status,
            "audio_build": audio_build,
            "version": campaign.config.get(
                "version",
                1,
            ),
            "message": (
                "Campaign approved successfully."
            ),
        }

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


# -------------------------------------------------------------------------
# Campaign APIs
# -------------------------------------------------------------------------

@app.get("/campaigns")
def list_campaigns():
    return {
        "count": len(
            store.campaigns
        ),
        "campaigns": store.list_campaigns(),
    }


@app.post("/campaigns")
def create_campaign(
    req: CampaignCreateRequest,
):
    """
    Handles campaign text pasted from the UI.

    Structured YAML/JSON:
        Uses the supplied local conversation flow.

    Plain client script:
        The campaign compiler generates the conversation flow and local intents.

    Existing unchanged campaign:
        Reuses the previously generated flow.
    """

    try:
        campaign, reused = (
            upsert_or_reuse_campaign(
                campaign_id=req.campaign_id,
                campaign_name=req.campaign_name,
                campaign_script=req.campaign_script,
                status="DRAFT",
                source_filename="ui_text",
            )
        )

        campaign.config[
            "campaign_source"
        ] = "ui_text"

        record_path = persist_campaign(
            campaign
        )
        enqueue_campaign_audio_build(campaign)

        return {
            "result": (
                "reused"
                if reused
                else "compiled"
            ),
            "status": "saved",
            "message": (
                "Existing campaign flow reused."
                if reused
                else (
                    "Campaign compiled and saved "
                    "as a draft."
                )
            ),
            "record_path": str(
                record_path
            ),
            **campaign_response(
                campaign,
                reused=reused,
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


@app.post("/campaigns/upload")
async def upload_campaign(
    campaign_name: str = Form(...),
    file: UploadFile = File(...),
    campaign_id: str = Form(""),
    default_language: str = Form(""),
):
    """
    Handles a client-provided campaign document uploaded from the UI.
    """

    filename = Path(
        file.filename
        or "campaign.txt"
    ).name

    content = await file.read(MAX_UPLOAD_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail=(
                "The uploaded campaign file is empty."
            ),
        )

    if len(content) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=(
                "The uploaded campaign file is too large."
            ),
        )

    final_campaign_id = (
        campaign_id.strip()
        or safe_filename(
            campaign_name
        ).upper()
    )

    try:
        extracted_text = extract_campaign_text(
            filename,
            content,
        )

        existing_same_name = find_campaign_by_name(
            campaign_name
        )

        # If the UI did not provide an ID and a same-name campaign exists,
        # use that campaign's ID for unchanged/revised campaign handling.
        if (
            not campaign_id.strip()
            and existing_same_name is not None
        ):
            final_campaign_id = (
                existing_same_name
                .campaign_id
            )

        source_path = save_uploaded_source(
            campaign_id=final_campaign_id,
            filename=filename,
            content=content,
        )

        campaign, reused = (
            upsert_or_reuse_campaign(
                campaign_id=final_campaign_id,
                campaign_name=campaign_name,
                campaign_script=extracted_text,
                status="DRAFT",
                source_filename=filename,
                default_language=normalize_language(default_language) if default_language.strip() else None,
            )
        )

        campaign.config[
            "campaign_source"
        ] = "ui_file_upload"

        if default_language.strip():
            selected_language = (
                normalize_language(
                    default_language
                )
            )

            campaign.config[
                "default_language"
            ] = selected_language

            supported_languages = list(
                campaign.config.get(
                    "supported_languages"
                )
                or []
            )

            campaign.config[
                "supported_languages"
            ] = [
                selected_language
            ] + [
                language
                for language
                in supported_languages
                if language
                != selected_language
            ]

        record_path = persist_campaign(
            campaign
        )

        return {
            "result": (
                "reused"
                if reused
                else "compiled"
            ),
            "status": "saved",
            "message": (
                "Existing campaign flow reused."
                if reused
                else (
                    "The uploaded client script was "
                    "compiled into a new campaign flow."
                )
            ),
            "source_path": str(
                source_path
            ),
            "record_path": str(
                record_path
            ),
            "extracted_character_count": len(
                extracted_text
            ),
            **campaign_response(
                campaign,
                reused=reused,
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


@app.get("/campaigns/{campaign_id}")
def get_campaign(
    campaign_id: str,
):
    try:
        campaign = store.get_campaign(
            campaign_id
        )

        return campaign_response(
            campaign,
            include_raw_script=True,
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.post(
    "/campaigns/{campaign_id}/approve"
)
def approve_campaign(
    campaign_id: str,
):
    try:
        campaign = store.get_campaign(
            campaign_id
        )

        validation = validate_and_simulate_campaign(
            campaign.config,
            campaign_id,
        )

        if not validation["validation_passed"]:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": (
                        "Campaign cannot be approved because "
                        "its compiled YAML failed validation."
                    ),
                    "campaign_id": campaign_id,
                    "validation_errors": validation["errors"],
                },
            )

        campaign = store.approve_campaign(
            campaign_id
        )

        record_path = persist_campaign(
            campaign
        )

        return {
            "result": "approved",
            "status": "approved",
            "audio_status": campaign.config.get(
                "audio_status",
                "disabled",
            ),
            "message": (
                "Campaign approved and ready for calls."
            ),
            "record_path": str(
                record_path
            ),
            **campaign_response(
                campaign
            ),
        }

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


# -------------------------------------------------------------------------
# Local conversation APIs
# -------------------------------------------------------------------------

@app.post("/start-local-call")
def start_local_call(
    req: StartCallRequest,
    include_audio: bool = True,
):
    try:
        campaign = store.get_campaign(
            req.campaign_id
        )

        if campaign.status in {
            "PAUSED",
            "ARCHIVED",
        }:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Campaign is "
                    f"{campaign.status.lower()}."
                ),
            )

        if (
            campaign.status != "APPROVED"
            and not ALLOW_DRAFT_LOCAL_CALLS
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    "Approve this campaign before "
                    "starting the call."
                ),
            )

        reply_language = normalize_language(
            req.preferred_language
            or campaign.config.get(
                "default_language",
                "en-IN",
            )
        )

        session = store.start_session(
            campaign_id=req.campaign_id,
            customer_id=req.customer_id,
            customer_name=req.customer_name,
            variables=req.variables,
            preferred_language=reply_language,
        )

        cost_meter.set_current_call(session.call_id)
        bind_call_voice(session.campaign_id)

        response = engine.start_call(
            session
        )

        response[
            "campaign_status"
        ] = campaign.status

        response[
            "draft_test_call"
        ] = (
            campaign.status
            != "APPROVED"
        )

        return localize_response(
            response,
            reply_language,
            include_audio=include_audio,
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

@app.post("/voice-turn")
async def voice_turn(
    call_id: str = Form(...),
    language: str = Form("en-IN"),
    audio: UploadFile = File(...),
):
    """
    Local STT -> campaign engine -> TTS test endpoint.

    Gemini Live audio is intentionally not used.
    """

    try:
        session = store.get_session(
            call_id
        )

        audio_bytes = await audio.read()

        logger.info(
            "Voice audio received: call_id=%s bytes=%s "
            "content_type=%s language=%s",
            call_id,
            len(audio_bytes),
            audio.content_type,
            session.preferred_language
            or language,
        )

        customer_text = transcribe_google_stt(
            audio_bytes=audio_bytes,
            language=(
                session.preferred_language
                or language
            ),
        )

        customer_text = str(
            customer_text or ""
        ).strip()

        logger.info(
            "Google STT result: call_id=%s transcript=%r",
            call_id,
            customer_text,
        )

        if not customer_text:
            return {
                "call_id": call_id,
                "campaign_id": (
                    session.campaign_id
                ),
                "stage": session.stage,
                "intent": "silence",
                # "listen": deployed VM controller does not know
                # listen_again (client audit finding #6).
                "action": "listen",
                "bot_text": "",
                "customer_text": "",
                "end_call": False,
                "transfer_required": False,
                "reply_language": (
                    session.preferred_language
                ),
                "detected_language": (
                    session.preferred_language
                ),
                "audio_url": "",
                "tts_provider": "none",
                "voice": "",
                "debug": {
                    "reason": (
                        "empty_stt_transcript"
                    ),
                    "audio_size_bytes": len(
                        audio_bytes
                    ),
                    "audio_content_type": (
                        audio.content_type
                    ),
                },
            }

        detected_language = (
            determine_reply_language(
                customer_text=customer_text,
                current_language=(
                    session.preferred_language
                    or language
                ),
            )
        )

        session.preferred_language = (
            detected_language
        )

        response = engine.handle_turn(
            call_id,
            customer_text,
        )

        response[
            "customer_text"
        ] = customer_text

        return localize_response(
            response,
            detected_language,
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Voice-turn processing failed"
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Speech recognition failed."
            ),
        ) from exc


@app.post("/chat-turn")
def chat_turn(
    req: ChatTurnRequest,
    include_audio: bool = True,
):
    try:
        session = store.get_session(
            req.call_id
        )

        detected_language = (
            determine_reply_language(
                customer_text=req.text,
                current_language=(
                    session.preferred_language
                    or req.language
                ),
            )
        )

        session.preferred_language = (
            detected_language
        )

        cost_meter.set_current_call(req.call_id)
        bind_call_voice(session.campaign_id)

        response = engine.handle_turn(
            req.call_id,
            req.text,
        )

        return localize_response(
            response,
            detected_language,
            include_audio=include_audio,
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


@app.get("/sessions/{call_id}")
def get_session(
    call_id: str,
):
    try:
        session = store.get_session(
            call_id
        )

        return dict(
            session.__dict__
        )

    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


# VOXA frontend: connected to the original VOXA campaign APIs.
# Exotel adapter is opt-in; dry-run default; live calls require server-side safeguards.
from fastapi.responses import RedirectResponse as _VOXARedirectResponse
@app.get("/studio", include_in_schema=False)
def voxa_studio():
    return _VOXARedirectResponse(url="/static/studio.html")

@app.get("/", include_in_schema=False)
def voxa_root():
    return _VOXARedirectResponse(url="/studio")

# VOXA Exotel adapter, independent of legacy FreeSWITCH media routes.
from .exotel.routes import router as _voxa_exotel_router
app.include_router(_voxa_exotel_router)

# VOXA green dashboard state storage; localhost only, no runtime side effects.
from .voxa_ui_persistence import router as _voxa_ui_router
app.include_router(_voxa_ui_router)

from .outbound_calls import router as outbound_router
from .outbound_speech import router as server_speech_router
app.include_router(outbound_router)
app.include_router(server_speech_router)

from .voice_samples import router as voice_sample_router
app.include_router(voice_sample_router)
