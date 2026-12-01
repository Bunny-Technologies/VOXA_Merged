# Concurrent call ramp plan

Prepared 2026-09-19 for `voxa-campaign-service` (project `proj-go2market-dev`,
region `asia-south1`). All quota figures below were read from the Service Usage
API on that date; all latency figures were read from Cloud Logging over the
preceding 72 hours.

Run `scripts/_concurrency_monitor.py` for the whole duration of the test. It
writes one row per poll window to `_tmp_concurrency_ramp.csv` and is the source
of the numbers referenced in the abort criteria.

## The limit ladder

These are listed in the order we expect to hit them, not in order of size.

| Limit | Measured value | Binds at roughly |
| --- | --- | --- |
| Vendor SIP trunk channels | **UNKNOWN — must be confirmed with the client/vendor** | unknown |
| Cloud Run instance (single process) | 1 instance, 8 vCPU / 8 GiB, containerConcurrency 250 | unknown, to be measured |
| TTS Chirp3-HD requests | 500 / min / project (raised from default 200) | ~100 concurrent calls |
| TTS all requests | 1000 / min | ~200 concurrent calls |
| TTS concurrent StreamingSynthesize | 200 / 5 min / project (raised from default 100) | ~200 concurrent calls |
| STT concurrent StreamingRecognize | 211 / 5 min / project | ~211 concurrent calls |
| Vertex Gemini `gemini-3.5-flash` @ `asia-south1` | measured clean to 50 concurrent | not observed to bind |

Four rungs deserve comment.

**The trunk is the first unknown and blocks scheduling the test.** Nothing in
GCP tells us how many simultaneous channels the telephony vendor will accept.
Confirm this number before booking a slot; if it is below 50 there is no point
running steps 2 and 3.

**Cloud Run is pinned to exactly one instance** (`minScale=1`, `maxScale=1`)
because live call sessions live in per-process memory. `app/state_store.py`
mirrors state to GCS for the dashboard but is not the source of truth on the
turn path, so a second instance would strand calls rather than share load. The
serving revision was confirmed at 1 instance today. Every concurrent call is
therefore a coroutine in one Python process, and the practical ceiling is the
GIL and 8 vCPU, not the configured concurrency of 250. (Unrelated to capacity:
about 63 instances are alive project-wide because ~60 old tagged revisions also
carry `minScale=1`. That is a cost issue, not a throughput one.)

**Gemini is *not* the first rung. An earlier draft of this document said it
bound at ~3 concurrent calls. It did not: it had run out of money.** Of the 178
Gemini `429 RESOURCE_EXHAUSTED` responses in the last 14 days, 174 carry the
message *"Your billing account has exceeded its monthly spending cap"* and link
to `ai.studio/billing`. That is the AI Studio spend cap, hit on 2026-09-15 and
09-16 while the project's credits had lapsed — a billing state, not a
concurrency ceiling, and it would have fired at one concurrent call just as
readily as at three. The credits have since been restored.

Only **4** of the 178 are genuine capacity throttles (*"Resource exhausted.
Please try again later"*, the Vertex shared-quota message), all on 09-16. Those
are what `app/genai_client.py`'s retry policy is for, and they remain a good
reason to keep it.

Measured against the production configuration on 2026-09-19 with credits
restored (`gemini-3.5-flash`, `GEMINI_VERTEX_LOCATION=asia-south1`, ADC), waves
of 1, 3, 10, 25 and 50 truly-concurrent `generate_content` calls all returned
200 with no throttling, and latency stayed flat: p50 ~2.9 s at every wave, p95
3.9 s at 50 concurrent versus 4.8 s for a single cold call. Reproduce with
`scripts/_vertex_credits_probe.py`.

Two caveats. The probe sends one short prompt per call, while a real turn sends
conversation context and sometimes an audio buffer, so tokens-per-minute could
bind before requests-per-minute does. And the spend cap can return: it is a
property of the billing account, so it should be watched as a billing alert,
not discovered again as a latency regression.

**TTS is the only limit that has rejected this service for reasons of
capacity.** Cloud Logging holds 298 TTS `429`s in the last 14 days, against the
*"All requests per minute"* metric with `reason: "RATE_LIMIT_EXCEEDED"` — the
project-wide ceiling, not the Chirp3-HD voice metric. They are confined to
2026-09-09 and 09-10, before the increases landed, and there have been none
since. The service degraded rather than failed: the logs show
`TTS_VOICE_DOWNGRADE ... from=en-IN-Chirp3-HD-Aoede to=en-IN-Neural2-A`, so
callers got a worse voice instead of silence. That ladder is worth keeping in
mind as the expected symptom at step 3 — watch for downgrades before outright
errors. The 1000/min ceiling covers every synthesis the project makes, so
prewarm and cache-miss traffic count against it too. Reproduce the audit with
`scripts/_429_timeline.py`, which splits billing-cap from capacity causes.

The Chirp3-HD figure assumes roughly one synthesis per bot turn. At 100
concurrent calls with a turn every ~15 seconds that is ~400 requests/min
against a 500/min cap, i.e. 80% utilised with no headroom for retries or cache
misses. TTS prewarm and the GCS audio cache (`VOXA_TTS_PREWARM`,
`VOXA_AUDIO_CACHE_GCS`) reduce this, but by an amount we have not measured.
Validate the real turn rate at step 1 from the monitor's `turns` column before
trusting the extrapolation.

## Baseline

From 279 `TURN_LATENCY` events across 25 calls in the last 72 hours, at
essentially one concurrent call:

- `speech_end_to_result_ms` p50 **990 ms**, p95 **5532 ms**
- `EMPTY_STT_RECOVERED` on 87 of 279 turns (**31%**)
- `IDLE_REPROMPT` 12 times
- idle CPU utilisation 0.01, memory utilisation 0.03

The p95 and the empty-STT rate are already poor at one call. The ramp measures
how much worse they get, not whether they are good.

## Ramp steps

Hold each step for at least 10 minutes so the 60-second Cloud Run metric
alignment produces several settled points. Let calls run to natural completion
rather than cutting them, so the turn rate is representative.

**Step 1 — 25 concurrent.** Establish the per-call cost of everything. Read off
CPU and memory utilisation per call, turns per minute (to check the Chirp3-HD
arithmetic above), and whether p95 `speech_end_to_result_ms` has moved from the
990/5532 baseline. Confirm `live_call_count` from `/health` matches the number
of calls the dialer thinks are up; a gap means sessions are leaking.

**Step 2 — 50 concurrent.** This is the number we intend to quote. Watch TTS
request rate against the 500/min Chirp3-HD and 1000/min all-requests ceilings,
and CPU crossing 50%. Extrapolate linearly from steps 1 and 2 before deciding
whether step 3 is worth running.

**Step 3 — 100 concurrent.** Expect this to fail somewhere. The point is to
learn where. TTS request rate and CPU are the two most likely, in that order:
TTS is the only limit that has rejected this service before.

### Abort criteria

Stop the ramp and do not proceed to the next step if any of these hold for two
consecutive monitor windows:

- p95 `speech_end_to_result_ms` above **8000 ms** (baseline p95 is 5532 ms; past
  8 s the caller has usually started talking over the bot)
- **any** `RESOURCE_EXHAUSTED` from TTS or STT. These are hard quota walls and
  TTS is the one that has fired before. Match on the exception type or on
  `RATE_LIMIT_EXCEEDED`, never on the bare string `429` — Cloud Run access-log
  lines contain client ports that alias it, which is what produced the phantom
  Gemini ceiling in the first draft of this plan
- more than 5 Gemini `RESOURCE_EXHAUSTED` responses per minute, which would
  mean the retry budget is exhausted rather than absorbing the burst. None have
  been observed to date, so treat any at all as worth investigating
- CPU utilisation sustained above **0.80**
- `EMPTY_STT_RECOVERED` rate above **45%** of turns (baseline is 31%)
- WebSocket disconnect or error count rising window over window
- `live_call_count` diverging from the dialer's count, or instance count
  reading anything other than 1

Note that CPU and memory arrive 60–120 seconds late because of Cloud Run's
metric alignment and ingestion delay; the monitor reports this as `age`. Use
p95 latency, quota hits and WebSocket errors as the fast signals and treat CPU
as confirmation.

## What to tell the client

**Quote 50 concurrent calls today.** That is inside every measured quota with
margin, and it is the largest number we can support without changing the
architecture. It is not yet a tested number — step 2 of this ramp is what turns
it from a calculation into a measurement, and the quote should follow the test,
not precede it.

**The architectural ceiling is roughly 150–200 concurrent calls**, set by the
STT (211) and TTS (200) concurrent-session quotas, and by whether one 8-vCPU
Python process can carry that many audio streams at all. The second half of
that is unverified; step 3 is the first evidence we will have.

Going beyond ~200 requires two pieces of work, in order:

1. Move live session state out of process memory into a shared store, so
   `maxScale` can exceed 1. Until this is done, adding CPU means resizing one
   instance, and horizontal scaling is impossible regardless of quota. This is
   the larger of the two tasks and the one that gates everything else.
2. Then request quota increases for TTS and STT concurrent streaming sessions,
   and for the TTS 1000/min all-requests ceiling. These are ordinary quota
   requests, and the project has already been granted two of them
   (Chirp3-HD 200→500, concurrent StreamingSynthesize 100→200), so the path is
   known to work. Vertex Gemini also has real per-base-model regional limits
   that can be raised the same way if it ever binds — it has not so far.
