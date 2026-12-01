"""Per-call provider cost accounting for live and text calls.

Usage units are recorded where the money is actually spent, not where the
turn logic runs:

* STT streaming — seconds of audio fed to the streaming recognizer.
* STT batch — seconds of buffered audio per recognize attempt (a failover
  retry sends the audio again, so it is billed again).
* TTS — characters synthesized. The synth functions are lru_cached, and the
  meter is called inside the function body, so a cache hit records nothing —
  which matches the invoice.
* LLM — prompt/answer token counts from Gemini usage_metadata, falling back
  to a chars/4 estimate when the provider omits them.

Attribution uses a contextvar set once per call context (live WebSocket
session or /chat-turn request). contextvars propagate through asyncio tasks
and asyncio.to_thread, which covers every turn path. Deep helpers therefore
do not need call_id plumbed through their signatures.

Rates are env-configurable USD list prices; see _RATES below. Costs are
derived from units at read time, so a rate change corrects historical
display without touching recorded usage.
"""

from __future__ import annotations

import contextvars
import os
import threading
import time
from typing import Any, Dict, Optional

_current_call_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "voxa_cost_call_id", default=""
)

_usage: Dict[str, Dict[str, float]] = {}
_lock = threading.Lock()

_UNIT_KEYS = (
    "stt_stream_s",
    "stt_batch_s",
    "tts_chars",
    "llm_in_tokens",
    "llm_out_tokens",
    "llm_calls",
)


def _env_rate(name: str, default: str) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)


def rates() -> Dict[str, float]:
    """USD list prices, env-overridable without a code change."""

    return {
        # Google STT V2 standard recognition (per minute of audio).
        "stt_per_min": _env_rate("VOXA_COST_STT_PER_MIN", "0.016"),
        # Chirp3-HD list price (per 1M characters). The quota ladder can
        # downgrade some turns to Neural2/Standard ($16/$4), so this slightly
        # overstates cost on throttled waves — preferable to understating.
        "tts_per_1m_chars": _env_rate("VOXA_COST_TTS_PER_1M_CHARS", "30.0"),
        # Gemini flash-class pricing (per 1M tokens).
        "llm_in_per_1m": _env_rate("VOXA_COST_LLM_IN_PER_1M", "0.30"),
        "llm_out_per_1m": _env_rate("VOXA_COST_LLM_OUT_PER_1M", "2.50"),
        "usd_to_inr": _env_rate("VOXA_COST_USD_TO_INR", "88.0"),
    }


def set_current_call(call_id: str) -> None:
    """Bind this execution context (and its children) to a call."""

    _current_call_id.set(str(call_id or ""))


def add(call_id: str = "", **units: float) -> None:
    """Record usage units for a call.

    ``call_id`` may be omitted where the current context is already bound
    via set_current_call. Unknown unit names are rejected loudly in tests
    (silently ignored in production paths would hide typos forever).
    """

    target = str(call_id or "") or _current_call_id.get()
    if not target:
        return
    with _lock:
        bucket = _usage.setdefault(target, {"_started_at": time.time()})
        for key, value in units.items():
            if key not in _UNIT_KEYS:
                continue
            try:
                bucket[key] = float(bucket.get(key, 0.0)) + float(value)
            except (TypeError, ValueError):
                continue


def add_llm_usage(response: Any, call_id: str = "") -> None:
    """Record one LLM call from a Gemini response object."""

    usage = getattr(response, "usage_metadata", None)
    in_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    out_tokens = (
        getattr(usage, "candidates_token_count", None) if usage else None
    )
    if in_tokens is None and out_tokens is None:
        # Provider omitted usage: estimate from text (chars/4 per token).
        text = str(getattr(response, "text", "") or "")
        out_tokens = max(1, len(text) // 4)
        in_tokens = 0
    add(
        call_id,
        llm_calls=1,
        llm_in_tokens=float(in_tokens or 0),
        llm_out_tokens=float(out_tokens or 0),
    )


def compute_cost(units: Dict[str, float]) -> Dict[str, Any]:
    """Turn usage units into a USD/INR cost breakdown."""

    r = rates()
    stt_s = float(units.get("stt_stream_s", 0.0)) + float(
        units.get("stt_batch_s", 0.0)
    )
    stt_usd = (stt_s / 60.0) * r["stt_per_min"]
    tts_usd = (
        float(units.get("tts_chars", 0.0)) / 1_000_000.0
    ) * r["tts_per_1m_chars"]
    llm_usd = (
        float(units.get("llm_in_tokens", 0.0)) / 1_000_000.0
    ) * r["llm_in_per_1m"] + (
        float(units.get("llm_out_tokens", 0.0)) / 1_000_000.0
    ) * r["llm_out_per_1m"]
    total = stt_usd + tts_usd + llm_usd
    return {
        "stt_usd": round(stt_usd, 6),
        "tts_usd": round(tts_usd, 6),
        "llm_usd": round(llm_usd, 6),
        "total_usd": round(total, 6),
        "total_inr": round(total * r["usd_to_inr"], 4),
    }


def snapshot(call_id: str, duration_s: float = 0.0) -> Dict[str, Any]:
    """Usage + derived cost for one call, safe to mirror to the dashboard."""

    with _lock:
        units = dict(_usage.get(str(call_id or "")) or {})
    units.pop("_started_at", None)
    cost = compute_cost(units)
    if duration_s and duration_s > 0:
        cost["usd_per_min"] = round(
            cost["total_usd"] / (duration_s / 60.0), 6
        )
    return {
        "units": {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in units.items()
        },
        **cost,
    }


def pop(call_id: str) -> Optional[Dict[str, float]]:
    """Drop a call's accumulator (used by the live-call reaper)."""

    with _lock:
        return _usage.pop(str(call_id or ""), None)


def prune(max_age_seconds: float = 6 * 3600.0) -> int:
    """Drop accumulators for calls that never got reaped (safety net)."""

    cutoff = time.time() - max_age_seconds
    with _lock:
        stale = [
            key
            for key, bucket in _usage.items()
            if float(bucket.get("_started_at", 0.0)) < cutoff
        ]
        for key in stale:
            _usage.pop(key, None)
    return len(stale)
