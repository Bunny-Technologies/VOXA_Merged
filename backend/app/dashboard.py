"""Realtime operations dashboard: GET /dashboard (HTML) + /dashboard/stream (SSE).

One openable link, no build step. The page is fed by a server-sent events
stream; the server reads the shared state store (see app/state_store.py)
so metrics aggregate across every Cloud Run instance. Credentials never
reach the browser -- the browser only ever talks to this service with the
dashboard token.

Access: every endpoint requires ?key=<VOXA_DASHBOARD_TOKEN>. If the env var
is unset the dashboard is disabled (503), because the service URL is public.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from . import state_store
from .cost_meter import rates as _cost_rates

logger = logging.getLogger("voxa.dashboard")

router = APIRouter()

DASHBOARD_WINDOW_SECONDS = float(
    os.getenv("VOXA_DASHBOARD_WINDOW_SECONDS", str(6 * 3600))
)
DASHBOARD_TICK_SECONDS = float(os.getenv("VOXA_DASHBOARD_TICK_SECONDS", "3"))
# A call with no mirror update for this long is no longer "live now".
LIVE_STALENESS_SECONDS = float(
    os.getenv("VOXA_DASHBOARD_LIVE_STALENESS_SECONDS", "300")
)

# Injected by app.main at startup: () -> {campaign_id: display name}.
# A direct import of app.main here would be circular (main imports this
# module's router), so the store lookup arrives as a callable.
campaign_name_provider = None

def _campaign_meta() -> Dict[str, Dict[str, str]]:
    if campaign_name_provider is None:
        return {}
    try:
        return campaign_name_provider() or {}
    except Exception:
        return {}


def _campaign_names_for(campaign_ids: List[str]) -> Dict[str, str]:
    """Display names for the window's campaign IDs; empty on any failure."""

    meta = _campaign_meta()
    return {
        cid: str((meta.get(cid) or {}).get("name") or "")
        for cid in campaign_ids
    }


def _campaigns_ready() -> List[Dict[str, str]]:
    """Approved campaigns (callable now), even ones with no calls yet.

    The filter dropdown only knows campaigns that already produced call
    docs; a client who just compiled a campaign needs its exact ID from
    somewhere to configure the dialer, so the catalog reads the campaign
    store instead of the call window.
    """

    ready = [
        {
            "id": cid,
            "name": str(entry.get("name") or ""),
            "audio": str(entry.get("audio") or ""),
        }
        for cid, entry in _campaign_meta().items()
        if str(entry.get("status") or "").upper() == "APPROVED"
    ]
    return sorted(ready, key=lambda e: e["id"])


EXIT_STAGES = {"wrong_person", "precondition_not_met", "not_interested"}
COMPLETE_STAGES = {"closing"}

# Two call starts more than this far apart belong to different trigger
# batches. Chunked triggers space chunks 1-3 minutes apart, and separate
# batches have historically been >=10 minutes apart, so 8 minutes splits
# batches without splitting chunks of one batch.
BATCH_GAP_SECONDS = float(os.getenv("VOXA_DASHBOARD_BATCH_GAP_SECONDS", "480"))
# This instance's own Cloud Run revision: docs mirrored by an older revision
# carry the old name, so filtering on this shows "since the last deployment".
CURRENT_REVISION = os.getenv("K_REVISION", "")


def score_batches(
    docs: List[Dict[str, Any]], batches: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Quality scorecard per batch, over the ANSWERED calls in each.

    Score out of 100: 45 points for the share of answered calls where the
    person actually spoke, 35 for the share of engaged calls that finished
    the survey, 20 for the share of calls with no issue tags. Silence is
    weighted hardest because it is the strongest signal of a broken audio
    path or of dialing dead numbers.
    """

    cards = []
    for batch in batches:
        members = [
            d
            for d in docs
            if batch["start"] - 1.0
            <= float(d.get("started_at") or 0.0)
            <= batch["end"] + BATCH_GAP_SECONDS
        ]
        answered = len(members)
        if not answered:
            continue
        engaged = 0
        completed = 0
        clean = 0
        silent = 0
        durations: List[float] = []
        cost_usd = 0.0
        issue_counts: Counter = Counter()
        for doc in members:
            turns = _customer_turn_count(doc)
            # An answering machine's announcement is a transcript turn but
            # not a person (LOCAL-915266fa5455, 2026-10-16).
            if turns >= 1 and not _is_voicemail(doc):
                engaged += 1
            if str(doc.get("stage") or "") in COMPLETE_STAGES:
                completed += 1
            tags = classify_call_issues(doc)
            if not tags:
                # No BOT issue = clean, even if the customer hung up or
                # never picked up; customer choices don't dent the score.
                clean += 1
            if "no_answer_or_voicemail" in classify_call_outcomes(doc):
                silent += 1
            for tag in tags:
                issue_counts[tag] += 1
            durations.append(float(doc.get("duration_s") or 0.0))
            cost_usd += float(
                (doc.get("cost") or {}).get("total_usd", 0.0) or 0.0
            )
        engaged_rate = engaged / answered
        completion_rate = (completed / engaged) if engaged else 0.0
        clean_rate = clean / answered
        score = round(
            45 * engaged_rate + 35 * completion_rate + 20 * clean_rate
        )
        cards.append({
            "start": batch["start"],
            "answered": answered,
            "engaged": engaged,
            "engaged_pct": round(100 * engaged_rate, 1),
            "completed": completed,
            "completed_pct_of_engaged": round(100 * completion_rate, 1),
            "silent": silent,
            "silent_pct": round(100 * silent / answered, 1),
            "avg_duration_s": (
                round(sum(durations) / len(durations), 1)
                if durations
                else 0
            ),
            "cost_usd": round(cost_usd, 4),
            "top_issues": dict(issue_counts.most_common(3)),
            "score": score,
        })
    return cards


def detect_batches(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Trigger batches, newest first, clustered by call start time."""

    starts = sorted(
        float(d.get("started_at") or 0.0)
        for d in docs
        if d.get("started_at")
    )
    batches: List[Dict[str, Any]] = []
    for ts in starts:
        if batches and ts - batches[-1]["end"] <= BATCH_GAP_SECONDS:
            batches[-1]["end"] = ts
            batches[-1]["calls"] += 1
        else:
            batches.append({"start": ts, "end": ts, "calls": 1})
    batches.reverse()
    return batches[:12]


def _is_voicemail(doc: Dict[str, Any]) -> bool:
    answers = doc.get("answers") or {}
    return str(answers.get("_ended_reason") or "") == "voicemail"


_PUNCT = "।?,.!…\"'"


def _echoes_previous_bot_line(text: str, bot_words: Optional[set]) -> bool:
    """A customer line of 3+ words that is almost entirely the bot's own
    preceding line is the line coming back on the wire, not the caller.

    Runs for every turn of every call in the window on each dashboard
    tick, so it is plain splits only: a regex version of this cost ~1s of
    event-loop time per tick over 2,100 calls and stalled live audio
    (2026-10-17, 15:55 IST)."""
    if not bot_words:
        return False
    words = [w.strip(_PUNCT) for w in text.lower().split()]
    if len(words) < 3:
        return False
    return sum(w in bot_words for w in words) >= 0.8 * len(words)


def _customer_turn_count(doc: Dict[str, Any]) -> int:
    """Spoken customer turns. Lines that are echo of the bot's previous
    line do not count: a caller who said one word while our own greeting
    came back three times did not "engage" three times (2026-10-17)."""
    count = 0
    bot_words: Optional[set] = None
    for turn in doc.get("transcript") or []:
        speaker = str(turn.get("speaker") or "").lower()
        text = str(turn.get("text") or "").strip()
        if speaker == "bot":
            bot_words = {w.strip(_PUNCT) for w in text.lower().split()}
        elif speaker in {"customer", "caller", "user"} and text:
            if not _echoes_previous_bot_line(text, bot_words):
                count += 1
    return count


def classify_call_issues(doc: Dict[str, Any]) -> List[str]:
    """BOT/SYSTEM problem tags only. Empty means the bot did its job.

    Customer behavior (didn't pick up, voicemail, hung up early or
    mid-survey, went quiet) is NOT an issue -- those calls are green and
    live in classify_call_outcomes instead. An issue is something we can
    fix in the engine: the bot failing to advance an engaged caller, or
    failing to hear someone who is clearly speaking.
    """

    issues: List[str] = []
    stage = str(doc.get("stage") or "")
    stats = dict(doc.get("stats") or {})
    empty_stt = int(stats.get("empty_stt") or 0)
    turns_ok = int(stats.get("turns_ok") or 0)
    caller_turns = _customer_turn_count(doc)

    # The caller engaged (3+ spoken turns) and the bot still never got them
    # past the greeting: a routing/comprehension defect, not their fault.
    if stage == "greeting" and caller_turns >= 3:
        issues.append("stuck_in_greeting")

    # Recognizer produced nothing for most turns of a caller who WAS
    # speaking. Gated on caller_turns >= 1: heavy empty-STT with zero
    # caller turns is a noisy dead line or voicemail, not a bot failure.
    if (
        caller_turns >= 1
        and empty_stt >= 3
        and empty_stt >= max(turns_ok, 1)
    ):
        issues.append("empty_stt_heavy")
    return issues


def classify_call_outcomes(doc: Dict[str, Any]) -> List[str]:
    """Customer-side outcome tags. Informational, rendered green.

    Per the operator's rule (2026-09-02): a customer who does not lift,
    lands on voicemail, or disconnects is not a defect -- the call stays
    green. These tags exist so the operator can still see WHY a call ended
    without them polluting the issue counts or batch scores.
    """

    outcomes: List[str] = []
    stage = str(doc.get("stage") or "")
    last_event = str(doc.get("last_event") or "")
    caller_turns = _customer_turn_count(doc)
    duration_s = float(doc.get("duration_s") or 0.0)

    if _is_voicemail(doc):
        return ["no_answer_or_voicemail"]

    if stage == "greeting":
        if caller_turns == 0:
            outcomes.append("no_answer_or_voicemail")
        elif caller_turns <= 2:
            outcomes.append("early_disconnect")
    elif (
        stage
        and stage not in COMPLETE_STAGES
        and stage not in EXIT_STAGES
        and caller_turns >= 3
        and duration_s >= 40
    ):
        outcomes.append("left_mid_survey")

    if "idle" in last_event.lower():
        outcomes.append("went_quiet")
    if (
        duration_s
        and duration_s < 8
        and stage == "greeting"
        and "no_answer_or_voicemail" not in outcomes
    ):
        outcomes.append("early_disconnect")
    return sorted(set(outcomes))


def _require_key(key: str) -> str:
    """Validate the dashboard key; returns "internal" or "client".

    The client-view CSS toggle is presentation only -- anyone holding the
    internal link could flip it back (raised 2026-09-03). A separate client
    token gives clients their own URL on which the SERVER strips cost and
    issue data from every payload, so nothing sensitive ever reaches their
    browser regardless of what they click or inspect.
    """
    expected = os.getenv("VOXA_DASHBOARD_TOKEN", "")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="Dashboard disabled: VOXA_DASHBOARD_TOKEN is not set",
        )
    if secrets.compare_digest(str(key or ""), expected):
        return "internal"
    client_expected = os.getenv("VOXA_DASHBOARD_CLIENT_TOKEN", "")
    if client_expected and secrets.compare_digest(
        str(key or ""), client_expected
    ):
        return "client"
    raise HTTPException(status_code=401, detail="Bad dashboard key")


# Snapshot keys that must never reach a client-token browser. Everything
# cost- or defect-related; the client sees reach, engagement, completions.
_INTERNAL_SNAPSHOT_KEYS = (
    "cost",
    "issues",
    "calls_with_issues",
    "empty_stt",
    "empty_stt_rate",
    "turns_ok",
    "local_route_pct",
    "barge_confirmed",
    "barge_rejected",
)
_INTERNAL_ROW_KEYS = ("cost_usd", "cost_per_min", "issues", "empty", "barges")
_INTERNAL_BATCH_KEYS = ("score", "cost_usd", "top_issues")


def sanitize_snapshot_for_client(
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    out = {
        k: v for k, v in snapshot.items()
        if k not in _INTERNAL_SNAPSHOT_KEYS
    }
    out["calls"] = [
        {k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS}
        for row in snapshot.get("calls") or []
    ]
    out["batch_scores"] = [
        {k: v for k, v in card.items() if k not in _INTERNAL_BATCH_KEYS}
        for card in snapshot.get("batch_scores") or []
    ]
    out["access"] = "client"
    return out


# 500 saturated on 2026-09-01 when a single day crossed 2000 calls, freezing
# CONNECTED/ENDED at 500; 2500 saturates on a 10,000-dial hour (~2600 sessions
# at the observed 26% session rate). The per-generation doc cache in the GCS
# store makes a larger window cheap: unchanged docs are never re-downloaded.
DASHBOARD_DOC_LIMIT = int(os.getenv("VOXA_DASHBOARD_DOC_LIMIT", "6000"))
DASHBOARD_ROW_LIMIT = int(os.getenv("VOXA_DASHBOARD_ROW_LIMIT", "300"))


# Other services' call state to show alongside ours, read-only. Comma list
# of "bucket" or "bucket/prefix". The Go port (voxa-go-test) writes the same
# live_calls documents to its own bucket; listing it here puts its calls on
# this dashboard, each carrying its own Cloud Run revision (2026-10-19).
DASHBOARD_EXTRA_STATE_SOURCES = [
    s.strip() for s in os.getenv(
        "VOXA_DASHBOARD_EXTRA_STATE_SOURCES", ""
    ).split(",") if s.strip()
]
_extra_stores: Optional[List[Any]] = None
_extra_stores_lock = threading.Lock()


def _extra_state_stores() -> List[Any]:
    global _extra_stores
    if _extra_stores is not None:
        return _extra_stores
    with _extra_stores_lock:
        if _extra_stores is not None:
            return _extra_stores
        stores: List[Any] = []
        for source in DASHBOARD_EXTRA_STATE_SOURCES:
            bucket, _, prefix = source.partition("/")
            try:
                stores.append(
                    state_store.GCSStateStore(bucket, prefix or "state")
                )
            except Exception:
                logger.exception(
                    "Extra dashboard state source unavailable: %s", source
                )
        _extra_stores = stores
    return _extra_stores


def _fetch_window_docs() -> List[Dict[str, Any]]:
    store = state_store.get_state_store()
    docs: List[Dict[str, Any]] = []
    if store is not None:
        docs = list(store.list_docs(
            "live_calls",
            updated_within_seconds=DASHBOARD_WINDOW_SECONDS,
            limit=DASHBOARD_DOC_LIMIT,
        ))
    extras = _extra_state_stores()
    if not extras:
        return docs
    seen = {str(d.get("call_id") or "") for d in docs}
    for extra in extras:
        try:
            more = extra.list_docs(
                "live_calls",
                updated_within_seconds=DASHBOARD_WINDOW_SECONDS,
                limit=DASHBOARD_DOC_LIMIT,
            )
        except Exception:
            logger.exception("Extra dashboard state source failed")
            continue
        for doc in more:
            call_id = str(doc.get("call_id") or "")
            if call_id and call_id in seen:
                continue
            seen.add(call_id)
            docs.append(doc)
    return docs


def _get_call_doc(call_id: str) -> Optional[Dict[str, Any]]:
    """One call's document from our store, else from an extra source."""
    store = state_store.get_state_store()
    if store is not None:
        doc = store.get("live_calls", call_id)
        if doc is not None:
            return doc
    for extra in _extra_state_stores():
        try:
            doc = extra.get("live_calls", call_id)
        except Exception:
            continue
        if doc is not None:
            return doc
    return None


# Every open dashboard tab used to run its own full document listing every
# tick. During the 2026-09-02 10k run that meant thousands of docs pulled
# per tab per 2s, on the same instances serving live audio, and Cloud Run
# started answering 429 "Rate exceeded" -- including on /calls/start, so
# real calls were rejected. One shared, time-boxed snapshot of the raw docs
# now serves all tabs and all filter combinations.
DOC_CACHE_TTL_SECONDS = float(
    os.getenv("VOXA_DASHBOARD_DOC_CACHE_SECONDS", "5")
)

# Hard lifetime for one /dashboard/stream connection; see the comment at
# the endpoint. Ten minutes keeps even a dozen abandoned tabs to a dozen
# slots, while live tabs reconnect without a visible gap.
DASHBOARD_STREAM_MAX_SECONDS = float(
    os.getenv("VOXA_DASHBOARD_STREAM_MAX_SECONDS", "600")
)
_doc_cache: Dict[str, Any] = {"at": 0.0, "docs": []}
_doc_cache_lock = threading.Lock()


def fetch_window_docs_cached() -> List[Dict[str, Any]]:
    now = time.time()
    if now - float(_doc_cache["at"]) < DOC_CACHE_TTL_SECONDS:
        return _doc_cache["docs"]
    # Only one caller refreshes; the rest serve the previous snapshot
    # rather than queue up behind the store.
    if not _doc_cache_lock.acquire(blocking=False):
        return _doc_cache["docs"]
    try:
        if time.time() - float(_doc_cache["at"]) >= DOC_CACHE_TTL_SECONDS:
            _doc_cache["docs"] = _fetch_window_docs()
            _doc_cache["at"] = time.time()
    finally:
        _doc_cache_lock.release()
    return _doc_cache["docs"]


def filter_docs(
    docs: List[Dict[str, Any]],
    *,
    window_s: float = 0.0,
    batch_start: float = 0.0,
    batch_end: float = 0.0,
    campaign: str = "",
    revision: str = "",
    now: float = 0.0,
) -> List[Dict[str, Any]]:
    """Docs matching every active filter; filters compose (AND)."""

    now = now or time.time()
    selected = []
    for doc in docs:
        started = float(doc.get("started_at") or 0.0)
        if window_s and started < now - window_s:
            continue
        # Half-open tail: a batch that is still dialing has no end yet, so
        # anything started after its first call belongs to it.
        if batch_start and started < batch_start - 1.0:
            continue
        if batch_end and started > batch_end + BATCH_GAP_SECONDS:
            continue
        if campaign and str(doc.get("campaign_id") or "") != campaign:
            continue
        if revision and str(doc.get("revision") or "") != revision:
            continue
        selected.append(doc)
    return selected


def build_snapshot(
    docs: List[Dict[str, Any]],
    *,
    filters: Dict[str, Any] | None = None,
    batches: List[Dict[str, Any]] | None = None,
    batch_scores: List[Dict[str, Any]] | None = None,
    campaigns: List[str] | None = None,
) -> Dict[str, Any]:
    now = time.time()
    live: List[Dict[str, Any]] = []
    ended: List[Dict[str, Any]] = []
    stages: Counter = Counter()
    languages: Counter = Counter()
    exits: Counter = Counter()
    turns_ok = 0
    empty_stt = 0
    local_routes = 0
    barge_confirmed = 0
    barge_rejected: Counter = Counter()
    durations: List[float] = []
    cost_stt = 0.0
    cost_tts = 0.0
    cost_llm = 0.0
    cost_total = 0.0
    cost_inr = 0.0
    billed_duration_s = 0.0
    issue_counts: Counter = Counter()
    outcome_counts: Counter = Counter()
    completed_ok = 0
    calls_with_issues = 0

    for doc in docs:
        is_ended = bool(doc.get("ended"))
        updated_at = float(doc.get("updated_at") or 0.0)
        if is_ended:
            ended.append(doc)
        elif now - updated_at <= LIVE_STALENESS_SECONDS:
            live.append(doc)
        else:
            # Never marked ended but silent for too long: count it as
            # ended so a lost end-callback cannot inflate "live now".
            ended.append(doc)

        stage = str(doc.get("stage") or "")
        if stage:
            stages[stage] += 1
        if stage in EXIT_STAGES:
            exits[stage] += 1
        language = str(doc.get("language") or "")
        if language:
            languages[language] += 1

        stats = dict(doc.get("stats") or {})
        turns_ok += int(stats.get("turns_ok", 0) or 0)
        empty_stt += int(stats.get("empty_stt", 0) or 0)
        local_routes += int(stats.get("local_routes", 0) or 0)
        barge_confirmed += int(stats.get("barge_confirmed", 0) or 0)
        for key, value in stats.items():
            if key.startswith("barge_rejected_"):
                barge_rejected[key[len("barge_rejected_"):]] += int(
                    value or 0
                )

        if doc.get("duration_s") is not None:
            durations.append(float(doc.get("duration_s") or 0.0))

        tags = classify_call_issues(doc)
        for tag in tags:
            issue_counts[tag] += 1
        if tags:
            calls_with_issues += 1
        for tag in classify_call_outcomes(doc):
            outcome_counts[tag] += 1
        if str(doc.get("stage") or "") in COMPLETE_STAGES:
            completed_ok += 1

        cost = dict(doc.get("cost") or {})
        if cost:
            cost_stt += float(cost.get("stt_usd", 0.0) or 0.0)
            cost_tts += float(cost.get("tts_usd", 0.0) or 0.0)
            cost_llm += float(cost.get("llm_usd", 0.0) or 0.0)
            cost_total += float(cost.get("total_usd", 0.0) or 0.0)
            cost_inr += float(cost.get("total_inr", 0.0) or 0.0)
            billed_duration_s += float(doc.get("duration_s") or 0.0)

    total_turns = turns_ok + empty_stt

    def call_row(doc: Dict[str, Any]) -> Dict[str, Any]:
        stats = dict(doc.get("stats") or {})
        cost = dict(doc.get("cost") or {})
        updated_at = float(doc.get("updated_at") or 0.0)
        # "live" must mean live. A lost end-callback left rows showing a
        # green live pill with a frozen duration for hours; the summary
        # cards already counted these as ended, so the table disagreed with
        # the cards. Anything silent past the staleness window is stale.
        is_ended = bool(doc.get("ended"))
        is_stale = (
            not is_ended and now - updated_at > LIVE_STALENESS_SECONDS
        )
        return {
            "call_id": doc.get("call_id"),
            "started_at": doc.get("started_at"),
            "updated_at": updated_at,
            "stale": is_stale,
            "status": (
                "ended" if is_ended else ("stale" if is_stale else "live")
            ),
            "customer": doc.get("customer_name") or doc.get("customer_id"),
            "campaign_id": doc.get("campaign_id"),
            "stage": doc.get("stage"),
            "turns": int(stats.get("turns_ok", 0) or 0),
            "empty": int(stats.get("empty_stt", 0) or 0),
            "barges": int(stats.get("barge_confirmed", 0) or 0),
            "duration_s": doc.get("duration_s"),
            "language": doc.get("language"),
            "ended": bool(doc.get("ended")),
            "last_event": doc.get("last_event"),
            "cost_usd": cost.get("total_usd"),
            "cost_per_min": cost.get("usd_per_min"),
            "issues": classify_call_issues(doc),
            "outcomes": classify_call_outcomes(doc),
        }

    # Genuinely-live first, then newest first: during a batch the operator is
    # watching what is happening NOW, not the longest call of the window.
    rows = sorted(
        (call_row(d) for d in docs),
        key=lambda r: (
            r["status"] != "live",
            r["status"] == "ended",
            -(r["started_at"] or 0.0),
        ),
    )

    return {
        "ts": now,
        "window_hours": round(DASHBOARD_WINDOW_SECONDS / 3600, 1),
        "window_truncated": len(docs) >= DASHBOARD_DOC_LIMIT,
        "filters": filters or {},
        "live_staleness_seconds": LIVE_STALENESS_SECONDS,
        "batches": batches or [],
        "batch_scores": batch_scores or [],
        "campaign_ids": campaigns or [],
        "campaign_names": _campaign_names_for(campaigns or []),
        "campaigns_ready": _campaigns_ready(),
        "current_revision": CURRENT_REVISION,
        "live_now": len(live),
        "connected": len(docs),
        "ended": len(ended),
        "avg_duration_s": (
            round(sum(durations) / len(durations), 1) if durations else 0
        ),
        "turns_ok": turns_ok,
        "empty_stt": empty_stt,
        "empty_stt_rate": (
            round(100.0 * empty_stt / total_turns, 1) if total_turns else 0
        ),
        "local_route_pct": (
            round(100.0 * local_routes / turns_ok, 1) if turns_ok else 0
        ),
        "barge_confirmed": barge_confirmed,
        "barge_rejected": dict(barge_rejected),
        "stage_funnel": dict(stages.most_common()),
        "languages": dict(languages.most_common()),
        "exits": dict(exits),
        "issues": dict(issue_counts.most_common()),
        "outcomes": dict(outcome_counts.most_common()),
        "completed_ok": completed_ok,
        "calls_with_issues": calls_with_issues,
        "cost": {
            "total_usd": round(cost_total, 4),
            "total_inr": round(cost_inr, 2),
            # The page shows rupees only (client request, 2026-10-17); the
            # per-component figures are metered in USD and converted here.
            "usd_to_inr": _cost_rates().get("usd_to_inr", 88.0),
            "stt_usd": round(cost_stt, 4),
            "tts_usd": round(cost_tts, 4),
            "llm_usd": round(cost_llm, 4),
            "usd_per_min": (
                round(cost_total / (billed_duration_s / 60.0), 4)
                if billed_duration_s > 0
                else 0
            ),
            "avg_per_call_usd": (
                round(cost_total / len(docs), 4) if docs else 0
            ),
        },
        # The cards count every filtered call but the table is capped, which
        # read as "the numbers don't match the table". Report both so the
        # difference is explicit rather than mysterious.
        "calls": rows[:DASHBOARD_ROW_LIMIT],
        "calls_shown": min(len(rows), DASHBOARD_ROW_LIMIT),
        "calls_total": len(rows),
    }


_render_cache: Dict[Tuple[Any, ...], str] = {}
_render_cache_lock = threading.Lock()


def _render_snapshot(
    docs: List[Dict[str, Any]],
    window: float,
    batch: str,
    campaign: str,
    revision: str,
    access: str,
) -> str:
    """One stream tick: filter, score and serialise. Pure CPU (~1.8s for
    2,100 calls); runs in a worker thread (see dashboard_stream). Tabs with
    the same filters share one render per doc-cache generation."""
    key = (id(docs), window, batch, campaign, revision, access)
    with _render_cache_lock:
        cached = _render_cache.get(key)
    if cached is not None:
        return cached
    payload = _render_snapshot_uncached(
        docs, window, batch, campaign, revision, access,
    )
    with _render_cache_lock:
        if len(_render_cache) > 64 or any(
            k[0] != id(docs) for k in _render_cache
        ):
            _render_cache.clear()
        _render_cache[key] = payload
    return payload


def _render_snapshot_uncached(
    docs: List[Dict[str, Any]],
    window: float,
    batch: str,
    campaign: str,
    revision: str,
    access: str,
) -> str:
    # Batch boundaries and dropdown values come from the UNfiltered
    # set, so the selectors stay populated while a filter is on.
    batches = detect_batches(docs)
    scores = score_batches(docs, batches)
    campaigns = sorted(
        {
            str(d.get("campaign_id") or "")
            for d in docs
            if d.get("campaign_id")
        }
    )

    batch_start = batch_end = 0.0
    if batch and batches:
        chosen = None
        if batch == "last":
            chosen = batches[0]
        else:
            try:
                wanted = float(batch)
                chosen = min(
                    batches,
                    key=lambda b: abs(b["start"] - wanted),
                )
            except ValueError:
                chosen = None
        if chosen:
            batch_start = chosen["start"]
            # The newest batch may still be dialing; leave its end
            # open so calls landing now are included.
            batch_end = (
                0.0
                if chosen is batches[0]
                else chosen["end"]
            )

    revision_value = (
        CURRENT_REVISION if revision == "current" else revision
    )

    selected = filter_docs(
        docs,
        window_s=max(0.0, window),
        batch_start=batch_start,
        batch_end=batch_end,
        campaign=campaign.strip(),
        revision=revision_value.strip(),
    )
    snapshot = build_snapshot(
        selected,
        filters={
            "window": window,
            "batch": batch,
            "batch_start": batch_start or None,
            "campaign": campaign,
            "revision": revision_value,
            "matched": len(selected),
            "of": len(docs),
        },
        batches=batches,
        batch_scores=scores,
        campaigns=campaigns,
    )
    if access == "client":
        snapshot = sanitize_snapshot_for_client(snapshot)
    return json.dumps(snapshot, ensure_ascii=False)


@router.get("/dashboard/stream")
async def dashboard_stream(
    key: str = "",
    window: float = 0.0,
    batch: str = "",
    campaign: str = "",
    revision: str = "",
):
    """Filtered live snapshot stream.

    window   seconds; only calls STARTED within it (0 = whole store window).
    batch    "last", or the batch's start epoch from the snapshot's batch list.
    campaign exact campaign_id.
    revision exact Cloud Run revision, or "current" for this deployment.
    """

    access = _require_key(key)

    # A stream must not outlive this many seconds. Cloud Run cannot always
    # see that an SSE client went away (proxy half-close), so an abandoned
    # stream held a request slot for the full 3600s request timeout. On
    # 2026-09-09 two dialer scripts polling this endpoint every 15s leaked
    # ~250 such slots in an hour; the pinned single instance hit its
    # concurrency cap and Cloud Run answered 429 to everything -- including
    # /api/v1/calls/start, so real citizens heard ringing with no bot.
    # Browsers reconnect EventSource automatically, so a periodic clean end
    # is invisible on the dashboard.
    stream_deadline = time.time() + DASHBOARD_STREAM_MAX_SECONDS

    async def event_source():
        first_tick = True
        while time.time() < stream_deadline:
            try:
                # First paint from whatever snapshot exists, even a stale
                # one: a cold fetch lists thousands of state objects and
                # made new dashboard tabs stare at a blank page for 30s+.
                if first_tick and _doc_cache["docs"]:
                    docs = _doc_cache["docs"]
                else:
                    docs = await asyncio.to_thread(
                        fetch_window_docs_cached
                    )
                first_tick = False

                # Scoring thousands of docs is CPU work; off the event loop
                # so it cannot stall the live-audio WebSockets sharing it.
                payload = await asyncio.to_thread(
                    _render_snapshot,
                    docs, window, batch, campaign, revision, access,
                )
                yield "data: " + payload + "\n\n"
            except Exception:
                logger.exception("dashboard snapshot failed")
                yield 'data: {"error": "snapshot failed"}\n\n'
            await asyncio.sleep(DASHBOARD_TICK_SECONDS)

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/dashboard/call/{call_id}")
async def dashboard_call(call_id: str, key: str = ""):
    access = _require_key(key)
    if state_store.get_state_store() is None and not _extra_state_stores():
        raise HTTPException(status_code=503, detail="State store unavailable")
    doc = await asyncio.to_thread(_get_call_doc, call_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Call not found")
    payload = dict(doc)
    payload["issues"] = classify_call_issues(doc)
    payload["outcomes"] = classify_call_outcomes(doc)
    if access == "client":
        for k in ("cost", "issues", "stats", "debug"):
            payload.pop(k, None)
        payload["access"] = "client"
    return payload


RECORDING_BUCKET = os.getenv(
    "VOXA_RECORDING_BUCKET", "proj-go2market-dev-voxa-recordings"
)
_recording_client: Any = None


def _find_recording_blob(call_id: str, campaign_id: str) -> Any:
    """Locate one call's recording in the recordings bucket.

    The campaign folder is written by the VM controller's
    safe_file_component, which does not always round-trip the campaign id --
    the same survey has both PM_KISAN_GRIEVANCE_SURVEY_UAT_005 and
    ..._UAT_005_ folders. So the campaign path is only a fast guess and the
    unique call id is the authority.
    """

    global _recording_client
    from google.cloud import storage as _storage

    if _recording_client is None:
        _recording_client = _storage.Client()
    bucket = _recording_client.bucket(RECORDING_BUCKET)

    safe_call = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(call_id or ""))
    if not safe_call:
        return None

    if campaign_id:
        safe_campaign = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(campaign_id))
        for folder in (safe_campaign, f"{safe_campaign}_"):
            blob = bucket.blob(f"{folder}/recordings/{safe_call}.wav")
            if blob.exists():
                return blob

    for blob in _recording_client.list_blobs(
        RECORDING_BUCKET, match_glob=f"**/{safe_call}.wav"
    ):
        return blob
    return None


@router.get("/dashboard/call/{call_id}/audio")
async def dashboard_call_audio(
    request: Request,
    call_id: str,
    key: str = "",
):
    """Stream a call recording so the dashboard can offer the audio.

    Proxied rather than handed out as a signed URL: signing needs an
    explicit key or the SignBlob IAM permission, and a signed URL would also
    be a bearer token for the recording that outlives the dashboard session.
    """

    _require_key(key)
    campaign_id = ""
    doc = await asyncio.to_thread(_get_call_doc, call_id)
    if doc:
        campaign_id = str(doc.get("campaign_id") or "")

    try:
        blob = await asyncio.to_thread(
            _find_recording_blob, call_id, campaign_id
        )
    except Exception as exc:
        logger.warning("RECORDING_LOOKUP_FAILED call_id=%s: %s", call_id, exc)
        raise HTTPException(
            status_code=502, detail="Recording store unavailable"
        ) from exc

    if blob is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "Recording not available yet. The VM mirrors audio to "
                "storage shortly after the call ends."
            ),
        )

    audio = await asyncio.to_thread(blob.download_as_bytes)

    # The VM can mirror a recording while it is still being written:
    # LOCAL-28b7c1fdfffe (2026-09-09) was uploaded as exactly 1 MiB of a
    # 158s call -- 65 seconds of audio -- and the full file only replaced
    # it four minutes after hangup. A player that loads a partial never
    # retries, so a 3-minute call "plays for one minute". Refusing the
    # partial keeps the player's retry loop polling until the real file
    # lands.
    ended = bool(doc and doc.get("ended"))
    duration_s = float((doc or {}).get("duration_s") or 0.0)
    if ended and not _recording_is_complete(audio, duration_s):
        raise HTTPException(
            status_code=404,
            detail=(
                "Recording is still mirroring from the VM -- only part "
                "of the call has arrived so far."
            ),
        )

    safe_call = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(call_id))
    return _seekable_wav(audio, f"{safe_call}.wav", request)


def _recording_is_complete(audio: bytes, duration_s: float) -> bool:
    """Whether a stored WAV plausibly covers the whole ended call.

    A mid-mirror partial fails to parse as a WAV (the header is not
    finalized), or parses but covers far less than the call. Complete
    recordings run within ~1.5s of the logged duration, so a 20% / 15s
    shortfall is comfortably beyond mirroring jitter while never rejecting
    a genuine full recording.
    """

    import io
    import wave

    try:
        with wave.open(io.BytesIO(audio)) as w:
            rate = w.getframerate() or 1
            width = w.getsampwidth() or 2
            channels = w.getnchannels() or 1
            header_s = w.getnframes() / rate
    except Exception:
        return False
    if duration_s <= 0:
        return True
    # A truncated copy of a finalized WAV keeps the original header, which
    # still promises the full length; the bytes actually present are the
    # truth, so take whichever is smaller.
    payload_s = max(0, len(audio) - 44) / float(rate * width * channels)
    recorded_s = min(header_s, payload_s)
    shortfall = duration_s - recorded_s
    return shortfall <= max(15.0, duration_s * 0.2)


def _seekable_wav(audio: bytes, filename: str, request: Request) -> Response:
    """Serve a recording a browser can scrub through.

    A player seeks by asking for a byte range. Answering every request with
    the whole file and a 200 leaves the player unable to jump: dragging the
    scrubber does nothing, or playback stops where the buffer ends, which is
    why a complete recording was reported as only half there (client,
    2026-09-09 -- the stored audio was 140.7s of a 142.0s call). Serving it
    inline rather than as an attachment lets the page play it in place
    instead of downloading a file.
    """

    total = len(audio)
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'inline; filename="{filename}"',
    }

    start, end = _requested_range(request.headers.get("range"), total)
    if start is None:
        headers["Content-Length"] = str(total)
        return Response(content=audio, media_type="audio/wav",
                        headers=headers)

    headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    headers["Content-Length"] = str(end - start + 1)
    return Response(
        content=audio[start:end + 1],
        status_code=206,
        media_type="audio/wav",
        headers=headers,
    )


def _requested_range(
    header: Optional[str],
    total: int,
) -> Tuple[Optional[int], int]:
    """The byte range asked for, clamped to the file, or (None, ...)."""

    match = re.fullmatch(
        r"bytes=(\d*)-(\d*)", str(header or "").strip(), flags=re.IGNORECASE
    )
    if not match or total <= 0:
        return None, 0

    first, last = match.group(1), match.group(2)
    if first:
        start = min(int(first), total - 1)
        end = min(int(last), total - 1) if last else total - 1
    elif last:
        # "bytes=-500" means the final 500 bytes.
        start = max(0, total - int(last))
        end = total - 1
    else:
        return None, 0

    if start > end:
        return None, 0
    return start, end


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VOXA Voicebot — Live</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #30363d;
    --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
    --good: #3fb950; --warn: #d29922; --bad: #f85149;
  }
  * { box-sizing: border-box; margin: 0; }
  body {
    background: var(--bg); color: var(--text);
    font: 14px/1.5 "Segoe UI", system-ui, sans-serif; padding: 20px;
  }
  h1 { font-size: 18px; font-weight: 600; margin-bottom: 4px; }
  .sub { color: var(--muted); font-size: 12px; margin-bottom: 18px; }
  .cards {
    display: grid; gap: 12px; margin-bottom: 18px;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 14px;
  }
  .card .v { font-size: 26px; font-weight: 700; }
  .card .l { color: var(--muted); font-size: 11px; text-transform: uppercase;
             letter-spacing: .05em; }
  .card.good .v { color: var(--good); }
  .card.warn .v { color: var(--warn); }
  .card.bad  .v { color: var(--bad); }
  .cols { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px;
          margin-bottom: 18px; }
  @media (max-width: 900px) { .cols { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border: 1px solid var(--border);
           border-radius: 8px; padding: 14px; }
  .panel h2 { font-size: 13px; color: var(--muted); margin-bottom: 10px;
              text-transform: uppercase; letter-spacing: .05em; }
  .bar { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
  .bar .name { width: 46%; font-size: 12px; overflow: hidden;
               text-overflow: ellipsis; white-space: nowrap; }
  .bar .track { flex: 1; background: #21262d; border-radius: 4px;
                height: 14px; overflow: hidden; }
  .bar .fill { height: 100%; background: var(--accent); }
  .bar .n { width: 34px; text-align: right; font-size: 12px;
            color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; color: var(--muted); font-weight: 500;
       font-size: 11px; text-transform: uppercase; letter-spacing: .05em;
       padding: 6px 8px; border-bottom: 1px solid var(--border); }
  td { padding: 6px 8px; border-bottom: 1px solid #21262d; }
  tr.call { cursor: pointer; }
  tr.call:hover { background: #1c2129; }
  .pill { display: inline-block; border-radius: 10px; padding: 1px 8px;
          font-size: 11px; }
  .pill.live { background: #12261e; color: var(--good);
               border: 1px solid #1f5138; }
  .pill.done { background: #21262d; color: var(--muted);
               border: 1px solid var(--border); }
  .pill.stale { background: #3a2d12; color: var(--warn);
                border: 1px solid #6b501a; }
  .pill.issue { background: #3d1e1e; color: var(--bad);
               border: 1px solid #6e2a2a; margin-left: 4px; }
  .pill.outcome { background: #12261e; color: var(--good);
               border: 1px solid #1f5138; margin-left: 4px; }
  #drill { position: fixed; top: 0; right: -520px; width: 520px;
           height: 100vh; background: var(--panel);
           border-left: 1px solid var(--border); padding: 18px;
           overflow-y: auto; transition: right .2s ease; z-index: 10; }
  #drill.open { right: 0; }
  #drill .close { float: right; cursor: pointer; color: var(--muted);
                  font-size: 20px; }
  .turn { margin: 8px 0; padding: 8px 10px; border-radius: 8px;
          font-size: 13px; }
  .turn.bot { background: #16202e; border: 1px solid #1f3251; }
  .turn.caller { background: #1c2620; border: 1px solid #29483a; }
  .turn .who { font-size: 10px; color: var(--muted);
               text-transform: uppercase; letter-spacing: .05em;
               display: flex; justify-content: space-between; gap: 8px; }
  .turn .who .ts { flex: none; text-transform: none; }
  .diag { margin-top: 6px; padding: 5px 7px; border-radius: 5px;
          font-size: 11px; background: #202938; color: #a9b7ca;
          border-left: 3px solid #64748b; }
  .diag.error { background: #351d24; color: #fecaca;
                border-left-color: #ef4444; }
  .diag.recovered, .diag.applied {
    background: #172e27; color: #bbf7d0; border-left-color: #22c55e;
  }
  .diag.unclear, .diag.skipped {
    background: #342a17; color: #fde68a; border-left-color: #f59e0b;
  }
  .diag.not_triggered { opacity: .78; }
  .dl-row { display: flex; gap: 8px; margin-bottom: 8px; }
  .dl-row button {
    background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 12px; font-size: 12px; cursor: pointer;
  }
  .dl-row button:hover { border-color: var(--accent); }
  #call-audio { width: 100%; height: 32px; margin-bottom: 6px; }
  .kv { font-size: 12px; color: var(--muted); margin: 2px 0; }
  .kv b { color: var(--text); font-weight: 600; }
  #status { position: fixed; bottom: 12px; right: 16px; font-size: 11px;
            color: var(--muted); }
  .filters { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
             margin-bottom: 16px; }
  .filters .fl { color: var(--muted); font-size: 11px;
                 text-transform: uppercase; letter-spacing: .05em; }
  .filters button {
    background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 12px; font-size: 12px; cursor: pointer;
  }
  .filters button:hover { border-color: var(--accent); }
  .filters button.active { background: #1c3252; border-color: var(--accent);
                           color: var(--accent); font-weight: 600; }
  .filters select {
    background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 8px; font-size: 12px; max-width: 260px;
  }
  /* Client view: hide internal cost and diagnostic columns/panels so the
     page can be shared with a client as-is. */
  body.client .internal { display: none !important; }
</style>
</head>
<body>
<h1>VOXA Voicebot — Live Operations</h1>
<div class="sub" id="meta">connecting…</div>

<div class="filters">
  <span class="fl">Started in</span>
  <button data-window="900">15m</button>
  <button data-window="1800">30m</button>
  <button data-window="3600">1h</button>
  <button data-window="10800">3h</button>
  <button data-window="0" class="active">All (store window)</button>
  <span class="fl">·</span>
  <button id="f-lastbatch">Last batch</button>
  <select id="f-batch"><option value="">any batch</option></select>
  <span class="fl">·</span>
  <button id="f-rev">This deployment only</button>
  <span class="fl">·</span>
  <select id="f-campaign"><option value="">all campaigns</option></select>
  <span class="fl">·</span>
  <button id="f-client">Client view</button>
</div>

<details style="margin-bottom:14px">
  <summary style="cursor:pointer">Campaigns ready to call
    (<span id="cat-count">0</span>) — name and campaign ID</summary>
  <div id="cat-list" style="margin-top:8px;line-height:1.9"></div>
</details>

<div class="cards">
  <div class="card good"><div class="v" id="c-live">–</div>
    <div class="l">Live now</div></div>
  <div class="card"><div class="v" id="c-conn">–</div>
    <div class="l">Connected (window)</div></div>
  <div class="card"><div class="v" id="c-ended">–</div>
    <div class="l">Ended</div></div>
  <div class="card"><div class="v" id="c-dur">–</div>
    <div class="l">Avg duration (s)</div></div>
  <div class="card warn internal"><div class="v" id="c-empty">–</div>
    <div class="l">Empty-STT rate</div></div>
  <div class="card internal"><div class="v" id="c-local">–</div>
    <div class="l">Local routes</div></div>
  <div class="card bad internal"><div class="v" id="c-barge">–</div>
    <div class="l">Barge-ins fired</div></div>
  <div class="card good internal"><div class="v" id="c-rej">–</div>
    <div class="l">Barge-ins rejected</div></div>
  <div class="card internal"><div class="v" id="c-cost">–</div>
    <div class="l">Cost (window)</div></div>
  <div class="card internal"><div class="v" id="c-costmin">–</div>
    <div class="l">Cost / minute</div></div>
  <div class="card good"><div class="v" id="c-ok">–</div>
    <div class="l">Surveys completed</div></div>
  <div class="card bad internal"><div class="v" id="c-issues">–</div>
    <div class="l">Calls with issues</div></div>
</div>

<div class="panel" style="margin-bottom:18px">
  <h2>Batch summary — answered calls per batch<span class="internal">
      (score: 45% spoke + 35% finished + 20% clean)</span></h2>
  <table>
    <thead><tr>
      <th>Batch</th><th class="internal">Score</th><th>Answered</th>
      <th>Spoke</th><th>Completed</th><th>Silent</th><th>Avg dur</th>
      <th class="internal">Cost ₹</th><th class="internal">Top issues</th>
    </tr></thead>
    <tbody id="scorecard"></tbody>
  </table>
</div>

<div class="cols">
  <div class="panel"><h2>Stage funnel</h2><div id="funnel"></div></div>
  <div class="panel internal"><h2>Call issues</h2><div id="issues"></div>
    <h2 style="margin-top:14px">Customer outcomes (not issues)</h2>
    <div id="outcomes"></div>
    <h2 style="margin-top:14px">Barge-in rejections</h2><div id="rejects"></div>
    <h2 style="margin-top:14px">Early exits</h2><div id="exits"></div></div>
  <div class="panel"><h2>Language spread</h2><div id="langs"></div>
    <div class="internal">
      <h2 style="margin-top:14px">Cost breakdown (₹)</h2><div id="costs"></div>
      <div class="kv" id="cost-detail"></div></div>
    <div class="internal" style="display:none"></div></div>
</div>

<div class="panel">
  <h2>Calls (click a row for the transcript)</h2>
  <div class="kv" id="rowmeta" style="margin-bottom:8px"></div>
  <table>
    <thead><tr>
      <th>Started</th><th>Call</th><th>Customer</th><th>Campaign</th>
      <th>Stage</th>
      <th class="internal">Issues</th><th>Turns</th>
      <th class="internal">Empty</th><th class="internal">Barges</th>
      <th>Duration</th><th>Lang</th>
      <th class="internal">Cost ₹</th><th class="internal">₹/min</th>
      <th>Status</th>
    </tr></thead>
    <tbody id="rows"></tbody>
  </table>
</div>

<div id="drill">
  <span class="close" onclick="drill.classList.remove('open')">×</span>
  <div id="drill-body"></div>
</div>
<div id="status">–</div>

<script>
const KEY = new URLSearchParams(location.search).get("key") || "";
const drill = document.getElementById("drill");
const $ = id => document.getElementById(id);

// ---- filters -------------------------------------------------------------
const FILTERS = { window: 0, batch: "", campaign: "", revision: "" };
let es = null;

function connect() {
  if (es) es.close();
  const q = new URLSearchParams({ key: KEY });
  if (FILTERS.window) q.set("window", FILTERS.window);
  if (FILTERS.batch) q.set("batch", FILTERS.batch);
  if (FILTERS.campaign) q.set("campaign", FILTERS.campaign);
  if (FILTERS.revision) q.set("revision", FILTERS.revision);
  es = new EventSource(`dashboard/stream?${q}`);
  es.onmessage = e => { try { render(JSON.parse(e.data)); } catch {} };
  es.onopen = () => $("status").textContent = "stream connected";
  es.onerror = () => $("status").textContent = "stream reconnecting…";
}

document.querySelectorAll(".filters button[data-window]").forEach(b => {
  b.onclick = () => {
    FILTERS.window = +b.dataset.window;
    document.querySelectorAll(".filters button[data-window]")
      .forEach(x => x.classList.toggle("active", x === b));
    connect();
  };
});
$("f-lastbatch").onclick = () => {
  FILTERS.batch = FILTERS.batch === "last" ? "" : "last";
  $("f-lastbatch").classList.toggle("active", FILTERS.batch === "last");
  $("f-batch").value = "";
  connect();
};
$("f-batch").onchange = () => {
  FILTERS.batch = $("f-batch").value;
  $("f-lastbatch").classList.remove("active");
  connect();
};
$("f-rev").onclick = () => {
  FILTERS.revision = FILTERS.revision === "current" ? "" : "current";
  $("f-rev").classList.toggle("active", FILTERS.revision === "current");
  connect();
};
$("f-campaign").onchange = () => {
  FILTERS.campaign = $("f-campaign").value;
  connect();
};

// Client view hides cost and internal diagnostics.
// LOCKED=true means the page was served on the client token: the server
// strips internal data from every payload and the toggle is removed, so
// the view cannot be switched back (the CSS class is belt-and-braces).
const LOCKED = document.body.dataset.locked === "1";
function setClientView(on) {
  document.body.classList.toggle("client", on);
  $("f-client").classList.toggle("active", on);
  const url = new URL(location.href);
  if (on) url.searchParams.set("client", "1");
  else url.searchParams.delete("client");
  history.replaceState(null, "", url);
}
if (LOCKED) {
  document.body.classList.add("client");
  $("f-client").remove();
} else {
  $("f-client").onclick =
    () => setClientView(!document.body.classList.contains("client"));
  if (new URLSearchParams(location.search).get("client") === "1") {
    setClientView(true);
  }
}

const fmtT = ts =>
  new Date(ts * 1000).toLocaleTimeString([], {hour: "2-digit",
                                              minute: "2-digit"});

function syncSelectors(s) {
  // Rebuild dropdowns only when the option set changes, so an open
  // dropdown is not yanked shut by the 2s stream tick.
  const bs = s.batches || [];
  const bKey = bs.map(b => b.start).join(",");
  if ($("f-batch").dataset.key !== bKey) {
    $("f-batch").dataset.key = bKey;
    $("f-batch").innerHTML = '<option value="">any batch</option>' +
      bs.map(b =>
        `<option value="${b.start}">batch ${fmtT(b.start)} (${b.calls} calls)</option>`
      ).join("");
    $("f-batch").value = FILTERS.batch === "last" ? "" : FILTERS.batch;
  }
  const cat = s.campaigns_ready || [];
  $("cat-count").textContent = cat.length;
  $("cat-list").innerHTML = cat.map(c =>
    `<div>${c.name ? c.name + " — " : ""}<code style="user-select:all;` +
    `background:rgba(127,127,127,.15);padding:1px 6px;border-radius:4px">` +
    `${c.id}</code>${c.audio && c.audio !== "ready"
      ? ` <span class="pill stale">audio ${c.audio}</span>` : ""}</div>`
  ).join("") || "<div>none approved yet</div>";

  const cs = s.campaign_ids || [];
  const cNames = s.campaign_names || {};
  const cKey = cs.map(c => c + (cNames[c] || "")).join(",");
  if ($("f-campaign").dataset.key !== cKey) {
    $("f-campaign").dataset.key = cKey;
    $("f-campaign").innerHTML = '<option value="">all campaigns</option>' +
      cs.map(c => `<option value="${c}">${
        cNames[c] ? cNames[c] + " — " : ""}${c}</option>`).join("");
    $("f-campaign").value = FILTERS.campaign;
  }
}

function bars(el, data, color) {
  const entries = Object.entries(data || {});
  const max = Math.max(1, ...entries.map(e => e[1]));
  el.innerHTML = entries.map(([name, n]) => `
    <div class="bar"><div class="name" title="${name}">${name}</div>
      <div class="track"><div class="fill"
        style="width:${(100*n/max).toFixed(0)}%${color ? `;background:${color}` : ""}"></div></div>
      <div class="n">${n}</div></div>`).join("")
    || '<div class="kv">none</div>';
}

function render(s) {
  syncSelectors(s);
  const f = s.filters || {};
  const staleMins = Math.round((s.live_staleness_seconds || 300) / 60);
  const parts = [`store window: last ${s.window_hours}h`];
  if (f.window) parts.push(`showing calls started in last ${f.window >= 3600
    ? (f.window / 3600) + "h" : (f.window / 60) + "m"}`);
  if (f.batch_start) parts.push(`batch from ${fmtT(f.batch_start)}`);
  if (f.campaign) parts.push(f.campaign);
  if (f.revision) parts.push(`deployment ${f.revision}`);
  if (f.of != null && f.matched !== f.of)
    parts.push(`${f.matched} of ${f.of} calls match`);
  parts.push(`updated ${new Date(s.ts*1000).toLocaleTimeString()}`);
  $("meta").textContent = parts.join(" · ")
    + (s.window_truncated ? " · WINDOW TRUNCATED (raise VOXA_DASHBOARD_DOC_LIMIT)" : "");
  $("c-live").textContent = s.live_now;
  $("c-conn").textContent = s.connected;
  $("c-ended").textContent = s.ended;
  $("c-dur").textContent = s.avg_duration_s;
  $("c-empty").textContent = s.empty_stt_rate + "%";
  $("c-local").textContent = s.local_route_pct + "%";
  $("c-barge").textContent = s.barge_confirmed;
  $("c-rej").textContent =
    Object.values(s.barge_rejected || {}).reduce((a, b) => a + b, 0);
  const cost = s.cost || {};
  // Everything on the page is rupees; the meter records USD.
  const INR = cost.usd_to_inr || 88;
  const inr = (usd, digits = 2) => "₹" + ((usd ?? 0) * INR).toFixed(digits);
  $("c-cost").textContent = inr(cost.total_usd);
  $("c-costmin").textContent = inr(cost.usd_per_min, 3);
  $("c-ok").textContent = s.completed_ok ?? 0;
  $("c-issues").textContent = s.calls_with_issues ?? 0;
  $("scorecard").innerHTML = (s.batch_scores || []).map(b => {
    const col = b.score >= 60 ? "var(--good)"
              : b.score >= 35 ? "var(--warn)" : "var(--bad)";
    return `<tr>
      <td>${fmtT(b.start)}</td>
      <td class="internal" style="color:${col};font-weight:700">${b.score}</td>
      <td>${b.answered}</td>
      <td>${b.engaged} (${b.engaged_pct}%)</td>
      <td>${b.completed} (${b.completed_pct_of_engaged}% of spoke)</td>
      <td>${b.silent} (${b.silent_pct}%)</td>
      <td>${b.avg_duration_s}s</td>
      <td class="internal">${inr(b.cost_usd)}</td>
      <td class="internal">${Object.entries(b.top_issues || {})
             .map(([k, v]) => `${k}:${v}`).join(" · ") || "—"}</td>
    </tr>`;
  }).join("") || '<tr><td colspan="9" class="kv">no batches yet</td></tr>';
  bars($("funnel"), s.stage_funnel);
  bars($("issues"), s.issues, "var(--bad)");
  bars($("outcomes"), s.outcomes, "var(--good)");
  bars($("rejects"), s.barge_rejected, "var(--good)");
  bars($("exits"), s.exits, "var(--warn)");
  bars($("langs"), s.languages);
  bars($("costs"), {
    "STT": +((cost.stt_usd ?? 0) * INR).toFixed(2),
    "TTS": +((cost.tts_usd ?? 0) * INR).toFixed(2),
    "LLM": +((cost.llm_usd ?? 0) * INR).toFixed(2),
  }, "var(--warn)");
  $("cost-detail").textContent =
    `total ${inr(cost.total_usd)} · ` +
    `avg/call ${inr(cost.avg_per_call_usd)} · ` +
    `Google services only (STT, TTS, Gemini) at ₹${INR}/$; ` +
    `Cloud Run, the FreeSWITCH VM and telephony are billed separately`;
  $("rows").innerHTML = (s.calls || []).map(c => `
    <tr class="call" onclick="openCall('${c.call_id}')">
      <td>${c.started_at
        ? new Date(c.started_at * 1000).toLocaleTimeString()
        : ""}</td>
      <td>${(c.call_id || "").slice(0, 18)}</td>
      <td>${c.customer || ""}</td>
      <td title="${((s.campaign_names || {})[c.campaign_id]
          ? (s.campaign_names || {})[c.campaign_id] + " — " : "")
        + (c.campaign_id || "")}">${(cid =>
        cid.length > 20 ? "…" + cid.slice(-19) : cid
      )(c.campaign_id || "")}</td>
      <td>${c.stage || ""}</td>
      <td class="internal">${[
          ...(c.issues || []).map(i =>
            `<span class="pill issue">${i}</span>`),
          ...(c.outcomes || []).map(o =>
            `<span class="pill outcome">${o}</span>`),
        ].join("") || "—"}</td>
      <td>${c.turns}</td>
      <td class="internal">${c.empty}</td>
      <td class="internal">${c.barges}</td>
      <td>${c.duration_s ?? ""}</td><td>${c.language || ""}</td>
      <td class="internal">
        ${c.cost_usd != null ? inr(c.cost_usd) : ""}</td>
      <td class="internal">
        ${c.cost_per_min != null ? inr(c.cost_per_min, 3) : ""}</td>
      <td><span class="pill ${c.status === "ended" ? "done"
                            : c.status === "stale" ? "stale" : "live"}"
          title="${c.status === "stale"
            ? "no update for " + staleMins
              + "+ min - counted as ended in the cards above"
            : ""}">${c.status}</span></td>
    </tr>`).join("");
  $("rowmeta").textContent =
    `showing ${s.calls_shown ?? 0} of ${s.calls_total ?? 0} calls`
    + " matching the filters above"
    + ((s.calls_total ?? 0) > (s.calls_shown ?? 0)
        ? " (newest and live first)" : "");
}

let CURRENT_CALL = null;

// Wall clock plus offset from call start: the client reads the wall clock,
// we read the offset to see where a gap or a reprompt landed.
function turnClock(t, startedAt) {
  const ts = Number(t.time || 0);
  if (!ts) return "";
  const wall = new Date(ts * 1000).toLocaleTimeString();
  if (!startedAt) return wall;
  return `${wall} · +${(ts - Number(startedAt)).toFixed(1)}s`;
}

async function downloadAudio(callId) {
  const note = $("audio-note");
  note.textContent = "Fetching recording...";
  const url = `dashboard/call/${encodeURIComponent(callId)}/audio?key=${
    encodeURIComponent(KEY)}`;
  const r = await fetch(url);
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    note.textContent = detail.detail || `Recording unavailable (${r.status})`;
    return;
  }
  // Routed through a blob so the download carries the .wav filename rather
  // than the call/audio path the browser would otherwise use.
  const blob = await r.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${callId}.wav`;
  a.click();
  URL.revokeObjectURL(a.href);
  note.textContent = "";
}

function turnDiagnostics(t) {
  return (t.diagnostics || []).map(d => {
    const status = String(d.status || "info")
      .toLowerCase().replace(/[^a-z_]/g, "");
    return `<div class="diag ${status}"><b>${
      String(d.component || "SYSTEM").toUpperCase()
    } · ${status.replaceAll("_", " ")}</b> — ${d.message || ""}</div>`;
  }).join("");
}

function downloadTranscript() {
  const d = CURRENT_CALL;
  if (!d) return;
  const lines = [
    `Call ID      : ${d.call_id}`,
    `Campaign     : ${d.campaign_id || ""}`,
    `Customer     : ${d.customer_name || d.customer_id || ""}`,
    `Language     : ${d.language || ""}`,
    `Started      : ${d.started_at
      ? new Date(d.started_at * 1000).toLocaleString() : "?"}`,
    `Duration     : ${d.duration_s ?? ""}s`,
    `Last stage   : ${d.stage || ""}`,
    `Answers      : ${JSON.stringify(d.answers || {})}`,
    "",
    "TRANSCRIPT",
    "",
  ];
  for (const t of d.transcript || []) {
    const who = String(t.speaker || "?").toUpperCase();
    // Only bot lines carry a meaningful source (campaign_start, gemini,
    // idle_reprompt...). Caller turns are all logged as "system".
    const tag = who === "BOT" && t.source ? ` (${t.source})` : "";
    lines.push(`[${turnClock(t, d.started_at)}] ${who}${tag}: ${t.text || ""}`);
    for (const diagnostic of t.diagnostics || []) {
      lines.push(`  [${String(diagnostic.component || "SYSTEM").toUpperCase()
        } · ${diagnostic.status || "info"}] ${diagnostic.message || ""}`);
    }
  }
  // BOM + CRLF so Notepad and Word open the Indic text correctly.
  const blob = new Blob(["\\ufeff" + lines.join("\\r\\n")],
                        {type: "text/plain;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${d.call_id}-transcript.txt`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// The engine logs a bot line with the intent that PRODUCED it, so the age
// question carried "yogi_adityanath" -- the answer to the previous
// question -- and read as the answers being jumbled (LOCAL-7d1b4dab89a7,
// 2026-10-16). Show that intent on the caller's reply it classifies, and
// mark the bot line as the next question.
function turnLabel(t, i, all) {
  const isBot = (x) => String((x || {}).speaker || "").toLowerCase() === "bot";
  if (isBot(t)) {
    const prev = all[i - 1];
    if (prev && !isBot(prev) && prev.stage && t.stage
        && prev.stage !== t.stage && t.intent) {
      return "· next question";
    }
    return t.intent ? "· " + t.intent : "";
  }
  const next = all[i + 1];
  if (next && isBot(next) && next.stage && t.stage
      && next.stage !== t.stage && next.intent) {
    return "· answer recorded: " + next.intent;
  }
  return t.intent && t.intent !== "customer_text" ? "· " + t.intent : "";
}

async function openCall(id) {
  const r = await fetch(`dashboard/call/${id}?key=${encodeURIComponent(KEY)}`);
  if (!r.ok) return;
  const d = await r.json();
  CURRENT_CALL = d;
  $("drill-body").innerHTML = `
    <h1 style="font-size:15px">${d.call_id}</h1>
    <div class="kv"><b>${d.customer_name || d.customer_id || ""}</b>
      · ${d.campaign_id || ""}</div>
    <div class="kv">stage <b>${d.stage}</b> · turns <b>${d.turn_no}</b>
      · ${d.duration_s}s · ${d.language} ·
      ${d.ended ? "ended" : "live"} (${d.last_event || ""})</div>
    <div class="kv">started
      <b>${d.started_at
        ? new Date(d.started_at * 1000).toLocaleString()
        : "?"}</b></div>
    <div class="kv internal">issues:
      <b>${(d.issues || []).join(", ") || "none"}</b></div>
    <div class="kv internal">outcome:
      <b>${(d.outcomes || []).join(", ") || "—"}</b></div>
    <div class="kv">answers: <b>${JSON.stringify(d.answers || {})}</b></div>
    <div class="kv internal">stats: ${JSON.stringify(d.stats || {})}</div>
    ${d.cost ? (r => `<div class="kv internal">cost:
      <b>₹${((d.cost.total_usd ?? 0) * r).toFixed(2)}</b>
      · ₹${((d.cost.usd_per_min ?? 0) * r).toFixed(3)}/min
      · stt ₹${((d.cost.stt_usd ?? 0) * r).toFixed(2)}
      · tts ₹${((d.cost.tts_usd ?? 0) * r).toFixed(2)}
      · llm ₹${((d.cost.llm_usd ?? 0) * r).toFixed(2)}</div>`)(
        (d.cost.total_usd > 0 && d.cost.total_inr)
          ? d.cost.total_inr / d.cost.total_usd : 88) : ""}
    ${d.cost ? `
    <div class="kv">usage: ${JSON.stringify(d.cost.units || {})}</div>` : ""}
    <hr style="border-color:var(--border);margin:10px 0">
    <div class="dl-row">
      <button id="dl-transcript">Download transcript (.txt)</button>
      <button id="dl-audio">Download audio (.wav)</button>
    </div>
    <audio id="call-audio" controls preload="none"
           src="dashboard/call/${encodeURIComponent(d.call_id)}/audio?key=${
             encodeURIComponent(KEY)}"></audio>
    <div class="kv" id="audio-note"></div>
    ${(d.transcript || []).map((t, i, all) => `
      <div class="turn ${String(t.speaker || "").toLowerCase() === "bot"
                         ? "bot" : "caller"}">
        <div class="who"><span>${t.speaker || "?"}
          ${t.stage ? "· " + t.stage : ""}
          ${turnLabel(t, i, all)}</span>
          <span class="ts">${turnClock(t, d.started_at)}</span></div>
        ${t.text || ""}${turnDiagnostics(t)}${
          // A bot line generated in the call's final moments was cut off
          // by the hangup, or never played at all. The transcript logs
          // what was generated, the recording shows what was heard; on
          // LOCAL-874aedc22de8 (2026-09-09) the gap between the two was
          // read as a truncated recording. Say so instead.
          String(t.speaker || "").toLowerCase() === "bot"
          && d.ended_at && Number(t.time || 0)
          && Number(t.time) >= Number(d.ended_at) - 2
            ? `<div class="kv" style="opacity:.75">&#9888; call ended
               while this line was playing -- the caller may not have
               heard it</div>`
            : ""
        }</div>`).join("")}`;
  $("dl-transcript").onclick = downloadTranscript;
  $("dl-audio").onclick = () => downloadAudio(d.call_id);
  // Recordings are mirrored from the VM after the call ends, so a live or
  // just-finished call has no audio yet. The transcript above keeps
  // updating live, so a dead player next to a living transcript reads as
  // a missing recording (client report, 2026-09-09): watch for the file
  // and load it the moment it lands, instead of erroring once and giving
  // up until someone reopens the call.
  const audioEl = $("call-audio");
  const audioSrc = audioEl.getAttribute("src");
  let audioWatch = false;
  audioEl.onerror = async () => {
    if (audioWatch) return;
    audioWatch = true;
    $("audio-note").textContent =
      "Recording not available yet -- audio arrives shortly after the "
      + "call ends. Watching for it...";
    // 10 minutes: the mirror can take several minutes to replace a
    // partial upload with the full file (LOCAL-28b7c1fdfffe took 4).
    for (let tryNo = 1; tryNo <= 120; tryNo++) {
      await new Promise((resolve) => setTimeout(resolve, 5000));
      try {
        const probe = await fetch(`${audioSrc}&probe=${tryNo}`,
                                  { headers: { Range: "bytes=0-1" } });
        if (probe.ok) {
          audioEl.src = `${audioSrc}&arrived=${tryNo}`;
          $("audio-note").textContent = "";
          audioWatch = false;
          return;
        }
      } catch (e) { /* transient; keep watching */ }
    }
    $("audio-note").textContent =
      "Recording still not available after 10 minutes -- reopen the call "
      + "to retry.";
    audioWatch = false;
  };
  drill.classList.add("open");
}

connect();
</script>
</body>
</html>"""


@router.get("/dashboard")
async def dashboard_page(key: str = ""):
    access = _require_key(key)
    page = _PAGE
    if access == "client":
        page = page.replace("<body>", '<body data-locked="1">', 1)
    return HTMLResponse(page)
