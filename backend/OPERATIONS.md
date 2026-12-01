# VOXA release and rollback runbook

## Invariants

- Production FreeSWITCH stays on `smart-routing-uat-6` until candidate UAT gates pass.
- Cloud Run stays at `max-instances=1` while `CampaignStore` sessions are in memory.
  Provision Redis and move call/session state before raising this limit.
- API, Gemini, and audio-build tokens must be Secret Manager references, never
  literal Cloud Run environment values.
- One audio sample rate per call. Prerecorded WAVs, live/streaming TTS, STT, and
  the FreeSWITCH `uuid_audio_stream` leg all run at `LIVE_SAMPLE_RATE_HZ` (16 kHz).
  A path that declares a different rate (the old 24 kHz streaming TTS) plays
  pitch-shifted — the deep "devil" voice. The controller `STREAM_SAMPLE_RATE`
  setvar must equal the leg rate.
- Universal affirm/negate/callback vocabulary is application-layer, matched at
  runtime by `universal_route_phrases` (see `campaign_depth.py`). It is never
  copied into a campaign's compiled YAML. Campaign-specific stage wording is
  authored by the Gemini compiler into each stage's `choices`; both are matched
  together in `detect_stage_choice`.
- Model calls made *during* a call pin `thinking_budget=0` via
  `live_thinking_config()`. The default budget spent 805-950 hidden reasoning
  tokens on a ~40-token grounded reply, measured at 4.2s against 1.3s with
  thinking off. Campaign compilation keeps the default, where depth outranks
  latency. Never cap `max_output_tokens` on a thinking-enabled call: the budget
  is consumed before the answer and the reply comes back empty.
  Rollback: `GEMINI_LIVE_THINKING_BUDGET=-1`.
- Streaming STT that returns nothing is retried once with a bounded batch
  recognize before the caller is reprompted. Captured misses proved the audio was
  clean and recognizable, so an empty streaming result is not evidence of silence.
  Rollback: `LIVE_EMPTY_STT_BATCH_FALLBACK=false`.
- The terminal playback watchdog waits for the audio still queued in
  FreeSWITCH, never for time since the TTS chunks were sent. This build emits no
  `mod_audio_stream` playback events, so there is no progress signal and a
  stall-based timer collapsed into a flat 3s timer: a 16s closing clip streams
  over the WebSocket in a fraction of a second and was cut after 3.2s
  (`LOCAL-5065bb56fa98`). `tts_complete` therefore carries `audio_ms` and
  `pending_playout_ms`, and the controller holds the line for that playout plus
  the stall grace. Tunables: `VOXA_TERMINAL_STREAM_STALL_SECONDS` (default 3s)
  and `VOXA_TERMINAL_STREAM_MAX_WAIT_SECONDS` (default 45s, applied *after* the
  queued audio has played). A controller without the queued-audio field falls
  back to the old flat timer, so deploy backend and controller together.
  Rollback: restore
  `/opt/voxa-bot/voxa_realtime_controller.py.bak.20260820-closing` and restart
  `voxa-bot-controller.service`.
- The thinking filler only covers turns slower than
  `LIVE_THINKING_FILLER_DELAY_MS` (default 1800ms, above a healthy grounded
  answer). It claims no `turn_id`, so the controller cannot mistake it for a
  turn's playback completing, and the reply waits for it rather than cutting it
  mid-word. Rollback: `LIVE_THINKING_FILLER=false`, or
  `LIVE_THINKING_FILLER_KEYBOARD=false` to drop the keystroke bed only.
- Only strong evidence may flip a call's language on one turn: Devanagari script,
  Hindi frame words, or an English sentence of at least
  `_EN_SWITCH_CONFIDENT_WORDS` Latin words with no Hindi marker. A short stock
  English phrase is how a Hindi speaker code-switches, so it must win
  `LIVE_LANGUAGE_SWITCH_MIN_TURNS` (default 2) consecutive turns instead. This is
  a recognition concern as much as a courtesy one: on a UAT call "OK I will do."
  flipped a confidently-Hindi call to `en-IN`, after which 3 turns were dropped
  and 3 garbled, while every `hi-IN` turn on the same call transcribed cleanly —
  `hi-IN` primary reads this caller population's Hinglish better than `en-IN`.
  Rollback: `LIVE_LANGUAGE_SWITCH_MIN_TURNS=1` restores flip-on-first-signal.
- Caller speech is classified by `webrtcvad`, not by loudness alone. An RMS reading
  is a loudness meter, so a horn or a passing truck cleared the fixed gate exactly
  like a voice and cancelled bot playback mid-sentence. The energy gate is also
  measured per call, so a noisy line raises its own bar instead of latching open.
  The detector fails open — if the wheel is missing or errors it treats audio as
  speech, because a deaf bot is worse than a jumpy one. Confirm the wheel is in the
  image (`webrtcvad-wheels==2.0.14`, cp311 manylinux) rather than assuming the path
  is active; `speech_start` and `BARGE_IN_CONFIRMED` carry `webrtcvad` and
  `noise_floor` so a live call proves it. Rollback: `LIVE_VAD_USE_WEBRTC=false`,
  or `LIVE_VAD_AGGRESSIVENESS=2` if real speech is being dropped.
- A grounded answer outranks the stage menu. The loop guard used to count any turn
  it could not map to a stage choice, so a caller who was answered correctly three
  times was then told "aage badhne ke liye 'haan', rokne ke liye 'nahi'" — the
  rigid-keyword complaint. Grounded answers are now computed first and counted
  separately (`STAGE_GROUNDED_ANSWER_BUDGET`), and the guard fires only on turns
  that genuinely went unanswered. Affirmation matching is leading-token and
  polarity-aware, so "Haan, bataiye kya karna hai?" advances while
  "yes but what is covered?" still routes to the question.
- Cloud Run environment variables override code defaults, so changing a default
  in `app/main.py` ships nothing if the service already sets that name. Every
  tunable here is read with `os.getenv(NAME, default)`. The 2026-08-26 audio
  release changed four defaults and only one took effect: the service already
  pinned `LIVE_VAD_RMS_THRESHOLD=700`, `LIVE_VAD_SILENCE_MS=650`,
  `LIVE_VAD_EARLY_SILENCE_MS=350` and `LIVE_BARGE_IN_CONFIRM_MS=180`, so the
  gate ran *higher* and the endpointing *tighter* than the values being
  replaced, while `LIVE_VAD_USE_WEBRTC` landed only because it was a new name
  with no override. The logs said so plainly — `webrtcvad=True` sitting next to
  `voiced_ms=180.00` when the new default was 350. After changing any default,
  read it back with
  `gcloud run revisions describe REVISION --format="value(spec.containers[0].env)"`.
- A caller's own words outrank the stage menu once routing has converged. Free
  text used to be captured only at stages with no menu at all, which refused
  every survey question that also listed haan/nahin: a caller answering
  "हजारीबाग से बोल रहा हूं" to "are you from {district_name} district?" had
  nothing captured and was told to answer yes or no. `free_text_answer_is_safe`
  now allows capture when every answer-bearing route lands on the stage's own
  `next`, so the branch cannot change where the call goes. Stages that genuinely
  fork still clarify — greeting, where negate means wrong person, and
  satisfaction, where negate opens the dissatisfied branch.
- The leading-affirmation budget is counted in tokens, and Hindi needs more of
  them. "हाँ जी, मैं ही बोल रहा हूँ" is the ordinary polite answer to "am I
  speaking with X ji?" and runs to seven, one over the old English-tuned six, so
  it fell through to the LLM and the stage never advanced: 28 of 42 calls in the
  PM-KISAN UAT batch died at greeting. The budget is now 10, and a polarity veto
  rejects any reply whose later tokens negate or contrast, so "हाँ लेकिन मुझे
  नहीं चाहिए" is still not an acceptance.
  Rollback: `VOXA_AFFIRM_LEAD_MAX_TOKENS=6`, or `VOXA_AFFIRM_LEAD_MATCH=false`.
- Ended calls are reaped rather than left resident. `end_live_call` marked
  `ended=True` and kept the entry, so `live_calls`, `store.sessions` and
  `live_turn_locks` grew for the life of the container: `live_call_count` read
  175 during a 7-call test, and sessions sat in memory at 51 and 18 minutes on a
  service pinned to one instance. `reap_finished_live_calls` runs on call start
  and call end, holds ended calls for `LIVE_CALL_RETENTION_SECONDS` (120s, so a
  late audio fetch still gets 410 rather than 404), and drops calls the
  controller never ended after `LIVE_CALL_MAX_AGE_SECONDS` (1800s). `/health`
  now reports active calls in `live_call_count` and the raw dict size in
  `live_calls_resident`. Rollback: `LIVE_CALL_MAX_AGE_SECONDS=0`.
- Safety phrases must be listed per Hindi conjugation, and `stop_dnc` must
  out-rank `repeat`. The table carried one verb form (`कॉल मत करना`) while
  callers use the polite imperatives, so `कॉल मत कीजिए` matched nothing and
  `मुझे दोबारा कॉल मत कीजिए` matched `repeat` on the bare token `दोबारा` —
  the bot replayed its pitch at a caller asking never to be called again.
  `detect_common_intent` breaks ties between equal-priority safety intents on
  matched-phrase length, so the stems `कॉल मत`, `फोन मत` and `नंबर हटा` are
  listed to beat `दोबारा`. Keep `अधिकारी से बात` narrow: in a grievance survey
  "मैंने अधिकारी से बात की थी" is an answer, not a transfer request.
  `scripts/test_safety_intents.py` guards both directions.

```powershell
gcloud run deploy voxa-campaign-service `
  --source . `
  --project proj-go2market-dev `
  --region asia-south1 `
  --no-traffic `
  --tag worldclass-candidate `
  --max-instances 1
```

Required candidate configuration:

- `LIVE_STREAMING_STT_FINAL_GRACE_SECONDS=0.25`
- `VOXA_AUTO_LANG_MIRROR=true`, `LIVE_LANGUAGE_SWITCH_MIN_TURNS=2`
- `VOXA_SENSE_SHADOW=true`; `VOXA_SENSE_LIVE=true` once shadow agreement is proven
  on the campaign being called (see release gates)
- `VOXA_TTS_PREWARM=true`, `VOXA_AUDIO_CACHE_GCS=true`
- Cloud Tasks queue, build URL, and Secret Manager-backed build token

The Cloud Run service account needs `roles/cloudtasks.enqueuer`; the audio-build
queue targets `/internal/campaigns/{campaign_id}/build-audio`.

## Existing campaigns

Compiled campaigns are upgraded to the current deterministic stage-choice
contract when they are loaded, so a gate added after a campaign was approved
does not silently push its calls onto the LLM. Two consequences:

- A depth shortfall (thin facts, low compile score, missing route phrases)
  blocks *approval* but not a live call. Calls on such campaigns log
  `CAMPAIGN_DEPTH_SHORTFALL`; a call is refused only for safety errors such as
  unresolvable spoken placeholders or a missing required stage.
- Campaigns approved before audio prewarm have no prerecorded cache. Queue one
  without recompiling:

```powershell
curl -X POST -H "X-API-Key: $env:VOXA_CLIENT_API_KEY" -d "{}" `
  "$BASE/api/v1/campaigns/$CAMPAIGN_ID/build-audio-cache"
```

Poll `audio_status` until `ready`; builds are idempotent and reuse objects that
already exist in Cloud Storage.

## Secret migration

Create or rotate these Secret Manager entries and grant the Cloud Run service
account `roles/secretmanager.secretAccessor`:

- `voxa-client-api-key`
- `voxa-gemini-api-key`
- `voxa-audio-build-token`

Bind them to the candidate with Cloud Run `--update-secrets`:

```powershell
gcloud run services update voxa-campaign-service `
  --project proj-go2market-dev `
  --region asia-south1 `
  --update-secrets VOXA_CLIENT_API_KEY=voxa-client-api-key:latest,GEMINI_API_KEY=voxa-gemini-api-key:latest,VOXA_AUDIO_BUILD_TOKEN=voxa-audio-build-token:latest
```

After both the VM and candidate consume the new API key, disable the previous
secret version. Never print secret payloads during migration.

## Release gates

1. Candidate `/health` is `ok`, storage is `gcs`, and audio queue is configured.
2. Recompile a rich offer. Validation score is at least 80, fact coverage is
   100%, and `audio_status=ready`.
3. Run at least 30 representative EN/HI UAT turns.
4. Export candidate `TURN_LATENCY`, `SENSE_MATCH`, `LANG_MIRROR`, and TTS logs.
5. Run:

```powershell
python scripts/score_runtime_logs.py candidate.log --require-worldclass
```

6. Promote sense matching only after shadow agreement exceeds 90% with no
   safety-intent collisions. Sense runs only when exact matching misses, so read
   `SENSE_MATCH` lines where `exact=unknown` and confirm every `accepted=True`
   names the intent the caller actually asked for.
7. `local_hit` in `TURN_LATENCY` covers every non-LLM path
   (`LOCAL_ROUTE_SOURCE_PREFIXES`). A new local path must be added there or the
   gate will score it as an LLM turn.
8. Point the FreeSWITCH VM to the candidate tag only after all gates pass.

## Rollback

Application rollback. The VM calls the plain service URL (see `BASELINE.md`), so
traffic is the release switch; moving a tag rolls nothing back:

```powershell
gcloud run services update-traffic voxa-campaign-service `
  --project proj-go2market-dev `
  --region asia-south1 `
  --to-revisions PREVIOUS_READY_REVISION=100
```

Revisions in release order: `00106-p89` (pre-2026-08-26), `00137-few`
(2026-08-26 audio/flow), `00140-xez` (2026-08-27 answer capture, greeting
affirm, call reaping, corrected VAD env), `00142-cal` (2026-08-28 Hindi safety
phrase coverage, DNC no longer misread as repeat), `00145-huw` (2026-08-28
free-text capture floor, greeting-is-not-affirm, empty-STT give-up cap),
`00152-ves` (2026-08-29 STT language pinning, precondition_denied),
`00154-vis`/`00156-tiv` (ack-is-not-answer guard), `00158-ron` (one-word
answers accepted), `00160-koh` (2026-08-29 barge-in V2, dashboard, state
mirror, intent memory, answer_type). Roll back one step at a time.

### Barge-in V2 (00160-koh)

V1 fired `speech_start` on CUMULATIVE voiced time and reused
`LIVE_BARGE_IN_CONFIRM_MS` (deployed: 700) as an utterance-retention gate,
which silently discarded short real answers ("हाँ", ~400ms) on a 180ms
pause. V2 (see `evaluate_barge_in_v2` in `app/main.py`):

- consecutive voiced run: `LIVE_BARGE_CONSEC_MS` (default 200);
- grace: `LIVE_BARGE_GRACE_MS` (500) per bot turn,
  `LIVE_GREETING_BARGE_GRACE_MS` (2000) wall-time from connect — the
  greeting plays on FreeSWITCH with no backend TTS task;
- word sensor while bot audio plays: cancel only after the streaming
  recognizer hears a real word (`LIVE_BARGE_REQUIRE_WORD`, default on),
  safety valve `LIVE_BARGE_WORD_TIMEOUT_MS` (1200);
- retention now uses `LIVE_VAD_MIN_SPEECH_MS`, never the barge gate;
- telemetry: `BARGE_IN_REJECTED reason=grace|no_word` and `run_ms`/`word`
  on `BARGE_IN_CONFIRMED`.

**Rollback: `LIVE_BARGE_V2=false`** restores the V1 block unchanged (the
old `LIVE_BARGE_IN_CONFIRM_MS`/`LIVE_BARGE_IN_NOISE_RESET_MS` env values
are still set on the service and only V1 reads them).

### Realtime dashboard, state mirror, intent memory (00160-koh)

- `GET /dashboard?key=<VOXA_DASHBOARD_TOKEN>` — one self-contained realtime
  page (SSE at `/dashboard/stream`, drill-down at `/dashboard/call/{id}`).
  Token lives in the service env; local copy in
  `_tmp_greenshield/dashboard_token.txt`.
- Live-call state is mirrored per turn to the shared state store
  (`app/state_store.py`): one JSON object per call under
  `gs://proj-go2market-dev-voxa-campaigns/state/live_calls/`. Firestore was
  the plan but database creation is denied at the org level for the
  available account; `VOXA_STATE_BACKEND=firestore` + `VOXA_FIRESTORE_DB`
  switches backends once an owner creates it (and the
  google-cloud-firestore pin is resolved, see requirements.txt note).
- Intent memory (`app/intent_memory.py`): confident Gemini resolutions of
  stage-INDEPENDENT intents are remembered (exact + sorted-token keys) and
  replayed before Gemini, logged as `INTENT_LEARNED`/`INTENT_MEMORY_HIT`,
  scored as local routes. Audit `GET /api/v1/learned-intents`, revert
  `DELETE /api/v1/learned-intents/{doc_id}` (X-API-Key).
  **Kill switch: `VOXA_LEARN_ENABLED=false`.**
- Log-based metrics `voxa_*` (turns, empty-STT, barges, replays, calls,
  learning) + alert policies "VOXA: empty-STT burst" and "VOXA: calls closed
  on dead audio" live in Cloud Monitoring.
- Batch gate: `python scripts/batch_scorecard.py` prints pass/fail per
  metric for the window in `_tmp_greenshield/batch_window.txt`; exit code
  1 on any FAIL. Thresholds live at the top of the script.
- Campaign compile now stamps `answer_type` (open/binary/menu) on every
  capture stage; validation blocks approval (depth_errors) when it is
  missing or inconsistent. Live calls on legacy campaigns fall back to the
  old heuristic.

### Devanagari in reports: read the file, not the console

Verified 2026-08-28: Cloud Logging stores real Devanagari
(`transcript='हेलो! हेलो!'`) and the report files on disk are correct UTF-8.
This machine's console is code page 437, so *anything* printed through
PowerShell shows '?' — including `Get-Content -Encoding UTF8`, which reads
correctly and then renders through the same console. Open
`_tmp_greenshield/batch_report.txt` in an editor. Three "encoding fixes" were
spent on this rendering artefact before it was pinned down; `scripts/voxa_logs.py`
carries the detail.

### Campaign content is versioned separately from code

`00145-huw` ships alongside PM-KISAN campaign **version 2**, and the two are
independent. Rolling the revision back does **not** revert the campaign; copy
`compiled/backup-20260828_182649.yaml` over `compiled/latest.yaml` for that,
and remember an instance keeps its in-memory copy while
`current_version >= latest_version`, so a content change needs a version bump
*and* a new revision before running instances pick it up.

Version 2 changed four prompts and three choice sets:

- `greeting` shortened from 46 to 24 Hindi words; the purpose statement moved
  to `district_confirmation` so identity is confirmed before the caller has to
  sit through the preamble.
- `district_confirmation` became an open question. It previously asked
  "क्या आप {district_name} ज़िले से हैं?" where `district_name` is the literal
  word "आपके", i.e. "are you from *your* district?". The dialer does send a
  real district but the VM controller's SIP allowlist is still the
  loan-collection set and drops it, so the placeholder can never be filled.
  It also opened with "धन्यवाद सर।" to a callee list containing Gangadeyi,
  GUDDIDEVI and DASHARATH KUMARI.
- `grievance_channel`, `process_experience` and `suggestion` each had a single
  choice bucket named `affirm` holding every option, so `captured_value` was
  the string "affirm" regardless of the answer. `process_experience` was the
  worst case: "आसान थी" (easy) and "कठिन थी" (difficult) sat in the same
  bucket. These now carry real labels (`portal`/`csc`/`district_officer`,
  `easy`/`difficult`, `no_suggestion`), and off-menu replies are still stored
  verbatim.

### Campaign defects are fixed in the generator, not the artifact

Everything listed under version 2 above was hand-patched into
`compiled/latest.yaml`. That fixed one campaign. Recompiling from the client's
own `Kisan Survey_2708.docx` would have reintroduced all of it, because the
source still contains "धन्यवाद सर।" and "[ज़िले का नाम]", and the generator had
nothing to stop it. `00149-huw` moves those fixes into the compiler.

There are three places to intervene and they are not equally reliable. The
compile prompt (`_compile_with_gemini`, rules 7F-1 and 17A–17D) is a nudge the
model can ignore. `_normalize_campaign_config` always runs and does the two
things that can be done deterministically: strip gendered honorifics from
every spoken line, and inject `precondition_not_met` into survey campaigns.
**`validate_compiled_campaign` is the only guarantee**, because it blocks
approval. Every one of the five defects passed validation on 2026-08-27, which
was the real bug; each now raises a `depth_error`:

- a capture stage whose question enumerates two or more options but defines
  fewer than two answer buckets, or buckets them under `affirm`/`negate`
- a placeholder filled with a pronoun (`PLACEHOLDER_FILLER_VALUES`) rather
  than a real value
- a gendered honorific addressed to the caller
- a greeting over `GREETING_MAX_WORDS` (35) in any language
- a survey with no `precondition_not_met` stage

They are `depth_errors`, not `live_blocking_errors`, so tightening a gate
never disconnects a call on a campaign approved under the older contract.

`SIP_SUPPLIED_VARIABLES` must stay in step with the SIP header allowlist in
`voxa_realtime_controller.py`. The PM-KISAN district bug existed because the
dialer sent a real district, the controller dropped it, and validation had no
way to know the placeholder was undeliverable.

Two gotchas worth keeping:

- `\bया\b` never matches. "या" ends in the matra ा, which is not a word
  character, so `\b` cannot fire after it. Hindi option-detection was silently
  dead until `DISJUNCTION_RE` bounded on the Devanagari block instead; the
  collapsed stages were only being caught via their English translations.
- Extract client documents straight to a UTF-8 file
  (`read_docx.py <src> <dst>`). Piping Devanagari through the Windows console
  produces mojibake that cannot be recovered by re-decoding.

`scripts/test_campaign_generation_gates.py` pins both directions: the original
artifact must fail and the corrected one must pass.
`_tmp_greenshield/proof_recompile.py` is the end-to-end proof — it recompiles
the untouched client docx in-process and asserts none of the five defects come
back. On 2026-08-29 it also produced a `not_registered` bucket routing to
`precondition_not_met`, which no one asked for and which is exactly the exit
the "मैंने कोई शिकायत लिखाया ही नहीं" caller needed.

### Free-text capture has a substantiveness floor

`free_text_is_substantive` gates `capture_answer`. Widening free-text capture
on 2026-08-27 let "हेलो हेलो" be recorded as the grievance-channel answer and
"बात बताओ।" as the process answer. Capturing nothing is recoverable;
capturing a wrong answer is not, because it is indistinguishable from real
data. The token lists are deliberately narrow — "ठीक" and "आसान" are real
answers and must not be filtered.

### A greeting is not a confirmation

"नमस्कार जी" missed `SOCIAL_GREETING_EXACT` and then matched affirm on the
bare "जी" token, so callers who only said hello were recorded as confirming
identity. Trailing honorifics are stripped before the greeting check.

### Dead lines are closed, not held open

`LIVE_MAX_EMPTY_STT_TURNS` (default 5) ends a call after that many consecutive
empty-STT turns. One call in the 2026-08-28 batch produced 22 of them across
seven minutes on loud audio (RMS up to 8967) that Google returned no
transcript for — an answering machine or an unusable line. Rollback:
`LIVE_MAX_EMPTY_STT_TURNS=0` restores the old hold-forever behaviour.

Feature rollbacks:

- STT finalization: `LIVE_STREAMING_STT_FINAL_GRACE_SECONDS=0.80`
- Pre-recording: `VOXA_TTS_PREWARM=false`
- GCS audio lookup: `VOXA_AUDIO_CACHE_GCS=false`
- Language mirror: `VOXA_AUTO_LANG_MIRROR=false`
- Sense routing: `VOXA_SENSE_LIVE=false`
- Single-token sense acceptance: `VOXA_SENSE_SINGLE_TOKEN_MIN_MARGIN=1.1`
  (above the maximum margin, which restores the two-token requirement)

Verify rollback by calling `/health`, checking the VM unit, and completing one
test call. Target recovery time is under five minutes.
