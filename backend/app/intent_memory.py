"""Relearning loop: remember confident Gemini intent resolutions.

Ported concept from the Silaris bots' intent_memory (GCS learned_intents.json
read before Gemini). Differences here:

- Storage is the shared state store (app/state_store.py), one document per
  learned utterance, so concurrent Cloud Run instances never race a shared
  JSON file.
- Two keys per utterance (HDFC's two-tier trick): an exact normalized-text
  key, and a canonical key of sorted unique tokens so STT word-order
  variants collapse onto one memory.

Latency rule: lookups only ever touch a per-instance in-memory cache that a
background thread refreshes on a TTL. A cold cache returns a miss (that
turn falls through to Gemini as before) and triggers the refresh; no live
turn ever waits on storage.

Guardrails (why learning cannot corrupt routing):
- VOXA_LEARN_ENABLED=false is the kill switch.
- Only intents in a stage-INDEPENDENT whitelist are learned. affirm/negate
  and stage choice keys mean different things on different stages -- exactly
  why Silaris excludes them -- so they are never learned.
- Confidence floor (VOXA_LEARN_MIN_CONF, default 0.85) and a minimum of two
  content tokens (one-word utterances are too ambiguous to generalise).
- Per-campaign entry cap (VOXA_LEARN_MAX_PER_CAMPAIGN).
- Every write logs INTENT_LEARNED and every hit logs INTENT_MEMORY_HIT;
  GET/DELETE /api/v1/learned-intents (app/main.py) audit and revert.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

from . import state_store

logger = logging.getLogger("voxa.intent_memory")

COLLECTION = "learned_intents"

LEARN_ENABLED = (
    os.getenv("VOXA_LEARN_ENABLED", "true").strip().lower() != "false"
)
LEARN_MIN_CONF = float(os.getenv("VOXA_LEARN_MIN_CONF", "0.85"))
LEARN_MIN_TOKENS = int(os.getenv("VOXA_LEARN_MIN_TOKENS", "2"))
LEARN_MAX_PER_CAMPAIGN = int(
    os.getenv("VOXA_LEARN_MAX_PER_CAMPAIGN", "500")
)
CACHE_TTL_SECONDS = float(os.getenv("VOXA_LEARN_CACHE_TTL_SECONDS", "60"))
# How many learned docs the lookup cache may hold. The old hardcoded 5000
# was silently outgrown: on 2026-09-10 the collection held 12,528 docs, so
# a hash-ordered, effectively random 60% of everything ever learned could
# never produce a hit (4 hits against 99 learns that day). Kept just under
# VOXA_STATE_DOC_CACHE_MAX (16000) so the blob-level cache does not thrash.
# Must stay ABOVE the collection size: GCS lists by hashed name, so a
# ceiling below the collection makes the visible subset effectively
# random (12,528 docs on 2026-09-11 produced 99 learns but only 4 hits
# while this sat at 5000). Headroom for the 10k UP Election run.
CACHE_MAX_DOCS = int(os.getenv("VOXA_LEARN_CACHE_MAX_DOCS", "30000"))

# Stage-independent intents that always mean the same thing wherever the
# caller is in the flow. Everything else (affirm, negate, stage choice
# keys) is stage-dependent and must never be learned globally.
SAFE_LEARNABLE_INTENTS = {
    "callback",
    "not_interested",
    "transfer_request",
    "bot_identity",
    "wrong_person",
    "stop_dnc",
    "precondition_denied",
    "repeat",
}

_PUNCT_RE = re.compile(r"[।|,.!?;:'\"()\[\]{}\-—–_/\\]+")


def normalize_utterance(text: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", str(text or "").strip().lower())
    return " ".join(cleaned.split())


def canonical_tokens(normalized: str) -> str:
    return " ".join(sorted(set(normalized.split())))


def _doc_id(campaign_id: str, kind: str, key: str) -> str:
    raw = f"{campaign_id}|{kind}|{key}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


# --- per-instance cache, refreshed off the turn path ------------------------

_cache_lock = threading.Lock()
_cache_docs: Dict[str, Dict[str, Any]] = {}
_cache_loaded_at = 0.0
_refresh_running = False


def _refresh_cache() -> None:
    global _cache_docs, _cache_loaded_at, _refresh_running
    try:
        store = state_store.get_state_store()
        if store is None:
            return
        docs = store.list_docs(COLLECTION, limit=CACHE_MAX_DOCS)
        fresh: Dict[str, Dict[str, Any]] = {}
        for doc in docs:
            doc_id = str(doc.get("doc_id") or "")
            if doc_id:
                fresh[doc_id] = doc
        with _cache_lock:
            _cache_docs = fresh
            _cache_loaded_at = time.time()
        logger.info("INTENT_MEMORY_CACHE refreshed entries=%s", len(fresh))
    except Exception:
        logger.exception("intent memory cache refresh failed")
    finally:
        _refresh_running = False


def _ensure_cache_fresh() -> None:
    """Kick a background refresh if stale. Never blocks the caller."""

    global _refresh_running
    if time.time() - _cache_loaded_at < CACHE_TTL_SECONDS:
        return
    with _cache_lock:
        if _refresh_running:
            return
        _refresh_running = True
    threading.Thread(
        target=_refresh_cache, name="voxa-intent-memory", daemon=True
    ).start()


def lookup(campaign_id: str, text: str) -> Optional[Dict[str, Any]]:
    """Return a learned match for this utterance, or None.

    Cache-only: a stale/cold cache means a miss, and that turn simply pays
    the Gemini call it would have paid anyway.
    """

    if not LEARN_ENABLED:
        return None

    normalized = normalize_utterance(text)
    if not normalized:
        return None

    _ensure_cache_fresh()

    exact_id = _doc_id(campaign_id, "exact", normalized)
    canon_id = _doc_id(
        campaign_id, "canon", canonical_tokens(normalized)
    )

    with _cache_lock:
        doc = _cache_docs.get(exact_id) or _cache_docs.get(canon_id)

    if doc is None:
        return None

    intent = str(doc.get("intent") or "")
    if intent not in SAFE_LEARNABLE_INTENTS:
        # A stale entry from before a whitelist tightening: ignore it.
        return None

    logger.info(
        "INTENT_MEMORY_HIT campaign=%s intent=%s conf=%s hits=%s "
        "utterance=%r",
        campaign_id,
        intent,
        doc.get("confidence"),
        doc.get("hit_count"),
        normalized[:120],
    )

    # Fire-and-forget hit-count bump (lost updates are acceptable for a
    # counter that only feeds consolidation ranking).
    bumped = dict(doc)
    bumped["hit_count"] = int(doc.get("hit_count", 0) or 0) + 1
    bumped["last_seen"] = time.time()
    state_store.enqueue_put(
        COLLECTION, str(doc.get("doc_id")), bumped
    )
    with _cache_lock:
        _cache_docs[str(doc.get("doc_id"))] = bumped

    return {
        "intent": intent,
        "confidence": float(doc.get("confidence", 0.0) or 0.0),
        "source": "intent_memory",
    }


def learn(
    campaign_id: str,
    text: str,
    intent: str,
    confidence: float,
) -> bool:
    """Store a confident Gemini resolution. Returns True if stored."""

    if not LEARN_ENABLED:
        return False
    if intent not in SAFE_LEARNABLE_INTENTS:
        return False
    if confidence < LEARN_MIN_CONF:
        return False

    normalized = normalize_utterance(text)
    if len(normalized.split()) < LEARN_MIN_TOKENS:
        return False

    with _cache_lock:
        campaign_entries = sum(
            1
            for doc in _cache_docs.values()
            if doc.get("campaign_id") == campaign_id
        )
    if campaign_entries >= LEARN_MAX_PER_CAMPAIGN:
        logger.warning(
            "INTENT_LEARN_CAPPED campaign=%s cap=%s",
            campaign_id,
            LEARN_MAX_PER_CAMPAIGN,
        )
        return False

    now = time.time()
    canon = canonical_tokens(normalized)
    revision = os.getenv("K_REVISION", "")

    for kind, key in (("exact", normalized), ("canon", canon)):
        doc_id = _doc_id(campaign_id, kind, key)
        doc = {
            "doc_id": doc_id,
            "kind": kind,
            "campaign_id": campaign_id,
            "utterance": normalized,
            "canonical_key": canon,
            "intent": intent,
            "confidence": round(float(confidence), 3),
            "hit_count": 0,
            "first_seen": now,
            "last_seen": now,
            "source_revision": revision,
        }
        state_store.enqueue_put(COLLECTION, doc_id, doc)
        with _cache_lock:
            _cache_docs[doc_id] = doc

    logger.info(
        "INTENT_LEARNED campaign=%s intent=%s conf=%.3f utterance=%r",
        campaign_id,
        intent,
        confidence,
        normalized[:120],
    )
    return True


def list_entries(
    campaign_id: str = "",
    limit: int = 500,
) -> List[Dict[str, Any]]:
    """Admin/audit view; reads storage directly (not the turn path)."""

    store = state_store.get_state_store()
    if store is None:
        return []
    docs = store.list_docs(COLLECTION, limit=CACHE_MAX_DOCS)
    if campaign_id:
        docs = [d for d in docs if d.get("campaign_id") == campaign_id]
    docs.sort(key=lambda d: -int(d.get("hit_count", 0) or 0))
    return docs[:limit]


def delete_entry(doc_id: str) -> bool:
    store = state_store.get_state_store()
    if store is None:
        return False
    removed = store.delete(COLLECTION, doc_id)
    with _cache_lock:
        _cache_docs.pop(doc_id, None)
    if removed:
        logger.info("INTENT_MEMORY_DELETED doc_id=%s", doc_id)
    return removed
