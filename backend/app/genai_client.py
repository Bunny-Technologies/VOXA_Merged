"""Shared Gemini client factory: direct AI Studio key or Vertex AI.

2026-09-15: the billing account's Gemini Developer API tier (Paid Tier 2)
carries a ~$2,000 monthly cap that the project's sales credits cannot
raise. The same tokens billed through Vertex AI count as ordinary Cloud
spend, which the credits do cover. The google-genai SDK serves both
backends; only the Client constructor differs, and response shapes
(including usage_metadata consumed by cost_meter) are identical.

Switching is env-gated so rollback never needs a code change:

  GEMINI_USE_VERTEX=true        route Gemini calls through Vertex AI
  GEMINI_VERTEX_LOCATION        Vertex location (default "global")
  GEMINI_VERTEX_RETRY_LOCATION  location of a live call's second try
                                (default "global")
  GEMINI_VERTEX_RETRY_PROJECT   project of a live call's second try
                                (default: the primary project). A second
                                billed project with Vertex enabled and
                                roles/aiplatform.user for the runtime
                                service account gives the retry its own
                                shared-quota pool when the primary 429s.
  GEMINI_VERTEX_PROJECT         override project (defaults to
                                GOOGLE_CLOUD_PROJECT, then the known
                                project id)

In Vertex mode no API key is involved: auth comes from Application
Default Credentials (locally: gcloud ADC; on Cloud Run: the runtime
service account, which needs roles/aiplatform.user).
"""

from __future__ import annotations

import concurrent.futures
import copy
import os
import threading
import time
from typing import Any, Dict, Optional

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover
    genai = None
    genai_types = None

_DEFAULT_PROJECT = "proj-go2market-dev"


def _http_options() -> Optional[Any]:
    """Retry 429/503 bursts inside the SDK instead of failing the turn.

    Vertex serves the runtime Flash model from dynamic shared quota: under
    regional contention single requests 429 even at low volume, each one
    costing a caller a canned clarification line. Two retries with
    ~1s+2s backoff fit inside the thinking-filler window the caller is
    already hearing. GEMINI_RETRY_ATTEMPTS=1 disables retries.

    Retries are worth keeping but the burst that motivated them was
    smaller than it looked. Of 178 Gemini 429s logged over the fortnight
    to 2026-09-19, 174 read "billing account has exceeded its monthly
    spending cap" -- the project's credits had lapsed on 09-15/16 -- and
    only 4 were real contention. Retrying a spend-cap 429 cannot succeed,
    so it just spends the caller's patience three times over; if that
    state recurs it wants a billing alert, not more attempts here. A
    50-way concurrent probe after the credits were restored throttled 0
    times (scripts/_vertex_credits_probe.py).
    """
    if genai_types is None:
        return None
    attempts = int(os.getenv("GEMINI_RETRY_ATTEMPTS", "3"))
    return genai_types.HttpOptions(
        retry_options=genai_types.HttpRetryOptions(
            attempts=attempts,
            initial_delay=float(os.getenv("GEMINI_RETRY_DELAY", "0.8")),
            max_delay=8.0,
            exp_base=2.0,
            jitter=0.3,
            http_status_codes=[429, 500, 502, 503, 504],
        )
    )


_SERVER_DEADLINE_HEADER = {"X-Server-Timeout": "30"}
# A typical live call answers in ~1s; less than this left is not worth a try.
_MIN_RETRY_MS = 1000


def live_generate_content(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Any,
    first_try_ms: Optional[int] = None,
) -> Any:
    """generate_content under a deadline, for calls made while a caller waits.

    The client above has no timeout, so a stalled Vertex request ran until
    the server gave up: gemini-3.8-flash turns took 20-120s on 2026-10-08
    while the caller heard one "एक क्षण" and then silence.

    The deadline is enforced on our side only. Left to itself the SDK also
    sends it as X-Server-Timeout, and under load Vertex then drops the
    request at ~3.8s with 504 DEADLINE_EXCEEDED: half the classify calls on
    2026-10-09 15:00 (rev 00320), against ~1s each without the header. So
    the header carries a generous server deadline instead, the first try
    is abandoned after LIVE_GEMINI_FIRST_TRY_MS (a stalled request; one ran
    21.6s that afternoon), and the rest of the budget goes to one retry.
    The SDK's own retry_options never fire here: 1.21.1 retries on response
    status only and a 5xx arrives as an exception. Campaign compilation
    does not use this. LIVE_GEMINI_TIMEOUT_MS=0 restores the unbounded wait.
    """
    timeout_ms = int(os.getenv("LIVE_GEMINI_TIMEOUT_MS", "5000"))
    if timeout_ms <= 0 or genai_types is None:
        return client.models.generate_content(
            model=model, contents=contents, config=config
        )
    if first_try_ms is None:
        first_try_ms = int(os.getenv("LIVE_GEMINI_FIRST_TRY_MS", "2500"))
    first_ms = min(timeout_ms, first_try_ms)
    started = time.monotonic()
    config.http_options = genai_types.HttpOptions(
        timeout=first_ms, headers=dict(_SERVER_DEADLINE_HEADER)
    )
    try:
        return client.models.generate_content(
            model=model, contents=contents, config=config
        )
    except Exception:
        left_ms = timeout_ms - (time.monotonic() - started) * 1000.0
        if left_ms < _MIN_RETRY_MS:
            raise
        config.http_options = genai_types.HttpOptions(
            timeout=int(left_ms), headers=dict(_SERVER_DEADLINE_HEADER)
        )
        return _retry_client(client).models.generate_content(
            model=model, contents=contents, config=config
        )


_HEDGE_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=64, thread_name_prefix="gemini-hedge",
)


def live_generate_content_hedged(
    client: Any,
    *,
    model: str,
    contents: Any,
    config: Any,
    hedge_after_ms: int,
    first_try_ms: Optional[int] = None,
) -> Any:
    """live_generate_content, but a slow first try is raced, not abandoned.

    The same request also goes to the retry location once the first has
    run hedge_after_ms (or failed sooner), and whichever answers first is
    used; both share the LIVE_GEMINI_TIMEOUT_MS budget. A slow region then
    costs one extra request instead of the caller's turn. With no second
    location to race against, this is live_generate_content(first_try_ms).
    """

    timeout_ms = int(os.getenv("LIVE_GEMINI_TIMEOUT_MS", "5000"))
    second = _retry_client(client)
    if (
        timeout_ms <= 0
        or genai_types is None
        or hedge_after_ms <= 0
        or second is client
    ):
        return live_generate_content(
            client, model=model, contents=contents, config=config,
            first_try_ms=first_try_ms,
        )

    started = time.monotonic()
    deadline = started + timeout_ms / 1000.0

    def attempt(target: Any, budget_ms: float) -> Any:
        own = copy.copy(config)
        own.http_options = genai_types.HttpOptions(
            timeout=int(budget_ms), headers=dict(_SERVER_DEADLINE_HEADER)
        )
        return target.models.generate_content(
            model=model, contents=contents, config=own
        )

    pending = {_HEDGE_POOL.submit(attempt, client, timeout_ms)}
    concurrent.futures.wait(pending, timeout=hedge_after_ms / 1000.0)
    first = next(iter(pending))
    if not first.done() or first.exception() is not None:
        left_ms = (deadline - time.monotonic()) * 1000.0
        if left_ms >= _MIN_RETRY_MS:
            pending.add(_HEDGE_POOL.submit(attempt, second, left_ms))

    error: Optional[BaseException] = None
    while pending:
        done, pending = concurrent.futures.wait(
            pending,
            timeout=max(0.0, deadline - time.monotonic()),
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        if not done:
            break
        for future in done:
            if future.exception() is None:
                return future.result()
            error = future.exception()
    if error is not None:
        raise error
    raise TimeoutError(f"Gemini gave no answer within {timeout_ms}ms")


def gemini_uses_vertex() -> bool:
    return os.getenv("GEMINI_USE_VERTEX", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def gemini_backend_ready(api_key: str = "") -> bool:
    """True when make_gemini_client() can produce a usable client.

    Call sites previously gated on the API key being present; in Vertex
    mode there is no key, so they must gate on this instead.
    """
    if genai is None:
        return False
    if gemini_uses_vertex():
        return True
    key = (
        (api_key or "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    return bool(key)


def make_gemini_client(api_key: str = "") -> Optional[Any]:
    """Build a google-genai Client honoring the backend switch.

    Returns None when the SDK is missing or (in API-key mode) no key is
    configured, matching the old inline gates.
    """
    if genai is None:
        return None
    if gemini_uses_vertex():
        return _vertex_client(_vertex_location())
    key = (
        (api_key or "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    if not key:
        return None
    return genai.Client(api_key=key, http_options=_http_options())


def make_authoring_gemini_client(api_key: str = "") -> Optional[Any]:
    """Client for the offline campaign compile/repair/deepen jobs.

    The authoring model (CAMPAIGN_COMPILE_MODEL, gemini-3.7-flash) is served
    by Vertex only from the "global" location; asia-south1 answers 404 and
    every compile silently fell back to the generic flow, which then failed
    validation with a 422 (2026-10-17). Authoring is not latency-bound, so
    it uses CAMPAIGN_COMPILE_VERTEX_LOCATION (default "global") instead of
    the in-call GEMINI_VERTEX_LOCATION.
    """
    if genai is None:
        return None
    if gemini_uses_vertex():
        location = (
            os.getenv("CAMPAIGN_COMPILE_VERTEX_LOCATION", "").strip()
            or "global"
        )
        return _vertex_client(location)
    return make_gemini_client(api_key)


def _vertex_location() -> str:
    return os.getenv("GEMINI_VERTEX_LOCATION", "").strip() or "global"


def _vertex_project() -> str:
    return (
        os.getenv("GEMINI_VERTEX_PROJECT", "").strip()
        or os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        or _DEFAULT_PROJECT
    )


def _vertex_client(location: str) -> Any:
    return _vertex_client_for(_vertex_project(), location)


def _vertex_client_for(project: str, location: str) -> Any:
    return genai.Client(
        vertexai=True,
        project=project,
        location=location,
        http_options=_http_options(),
    )


_retry_clients: Dict[str, Any] = {}
_retry_clients_lock = threading.Lock()


def _retry_client(client: Any) -> Any:
    """The client the second try of a live call goes to.

    asia-south1 answered in 0.7s idle but 10-21s for 17 minutes of the
    2026-10-12 1000-call batch (41% of requests abandoned), and stayed slow
    after our load fell, so a retry in the same region mostly failed too.
    global measured 1.0s idle. GEMINI_VERTEX_RETRY_LOCATION equal to
    GEMINI_VERTEX_LOCATION retries on the same client as before.

    2026-10-16: at 90 live calls both asia-south1 and global 429'd
    "Resource exhausted" in the same minute (26 and 16 of ~1000 turns).
    GEMINI_VERTEX_RETRY_PROJECT sends the second try through another
    project's dynamic shared quota instead of the same pool twice.
    """
    if genai is None or not gemini_uses_vertex():
        return client
    location = (
        os.getenv("GEMINI_VERTEX_RETRY_LOCATION", "global").strip()
        or _vertex_location()
    )
    project = (
        os.getenv("GEMINI_VERTEX_RETRY_PROJECT", "").strip()
        or _vertex_project()
    )
    same_project = project == _vertex_project()
    if same_project and location == _vertex_location():
        return client
    key = location if same_project else f"{project}/{location}"
    with _retry_clients_lock:
        if key not in _retry_clients:
            _retry_clients[key] = (
                _vertex_client(location) if same_project
                else _vertex_client_for(project, location)
            )
        return _retry_clients[key]
