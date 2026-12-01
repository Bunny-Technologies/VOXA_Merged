# Campaign guardrails — the logic we apply

Two independent layers protect every campaign. Layer 1 runs **once**, when a
campaign is created, and decides whether it is allowed to go live at all.
Layer 2 runs **on every turn of every live call**, and decides what the bot is
allowed to say, store, and how long it may keep the caller on the line.

A campaign that fails Layer 1 is never dialled. A caller who hits Layer 2 is
always released politely rather than left in a loop.

Everything below is enforced in code, not by convention. File and symbol names
are given so any item can be traced.

---

## Layer 1 — Build-time gates (campaign creation and approval)

Entry point: `validate_and_simulate_campaign` in `app/main.py`. It runs the
structural validator, then the conversation simulator. Any failure goes back to
the generator as a repair instruction and the campaign is regenerated. Approval
is blocked until both pass, so an unfixable script can never be dialled.

### 1A. Structural validation — `validate_compiled_campaign`

**Flow integrity (a caller can never fall off the end of the script)**

| Check | Rule |
|---|---|
| Stage completeness | Every stage must speak, end, or transfer. A stage that does none is rejected. |
| Route targets | Every `next` and every intent route must name a stage that exists. |
| Dead ends | A non-terminal stage with no valid exit is rejected. |
| Reachability | A stage no path can reach is flagged; the mandatory stages must be reachable. |
| Required stages | Callback, transfer, and (for surveys) the `precondition_not_met` stage must be present. |

**Opening and disclosure**

- The greeting must contain `{customer_name}` — no anonymous openings.
- Greeting is capped at **20 words / 150 characters** (target 14 / 90). The
  PM-KISAN greeting that shipped at 46 Hindi words (~19 seconds) is what this
  gate exists to stop; callers were talking over the bot before it finished.
- The "this is an automated call" disclosure must survive compilation
  (`AUTOMATED_DISCLOSURE_TERMS`). Dropping it is treated as a compliance
  failure, not a wording choice.
- Gendered honorifics (`सर`, `साहब`, `मैडम`, `sir`, `madam`) are banned from the
  greeting. The callee list is mixed-gender and "धन्यवाद सर।" was going to
  women.

**Personalisation safety**

- Every `{placeholder}` spoken anywhere must be declared in
  `customer_variables`.
- A placeholder whose value is a filler pronoun or stub (`your`, `the`, `this`,
  `n/a`, `tbd`, `-` …, `PLACEHOLDER_FILLER_VALUES`) is rejected. This is what
  stops "which is *your* district?" shipping as if it were personalised.

**Question and answer shape** — this is the gate that protects your survey data

- `answer_type` must be `open`, `binary`, or `menu`.
- A `menu` stage must define **at least two** named choice buckets.
- A `binary` stage must actually offer yes/no in its spoken line.
- A stage with 2+ options may not name its buckets `affirm`/`negate` — that is
  a yes/no route bolted onto a question that is not yes/no.
- **Rule 17F:** a `binary` stage may not capture a prose slot (`..._suggestion`,
  `..._reason`, `..._feedback`). PM-KISAN's `q6_suggestion` was labelled binary
  and silently discarded every suggestion a farmer gave.
- Callback stages are forced to `action: capture_callback` with `answer_type:
  open`, deterministically, in `_normalize_campaign_config` — the model kept
  classifying "when should we call you back?" as yes/no.
- Every question found in the uploaded script must have a capture stage. A
  question the generator quietly dropped fails the compile.

**Grounding (the bot may not invent facts)**

- Every number the bot speaks must be traceable to the uploaded script
  (`ungrounded_conversational_numbers`).
- Required facts from the script must be covered by some stage
  (`analyze_fact_coverage`); gaps are reported per fact.
- `business_rules` must be non-empty.

### 1B. Conversation simulation — `app/flow_sim.py`

Before approval, the compiled campaign is run through **10 scripted callers**,
offline, with no telephony and no cost. This exists because unit tests only
covered isolated functions; every defect the client found in August was a
*conversation-level* defect that only a full call could expose.

The personas:

| Persona | What it does |
|---|---|
| `cooperative` | Answers every question in kind. Must reach completion. |
| `cooperative_stt` | Answers correctly, but the way the recogniser actually hears it — filler words around the phrase, nukta dropped. Must still complete. |
| `asks_questions` | Asks side questions between answers. |
| `asks_to_hang_up` | Explicitly asks to end the call. Must be released within 4 turns. |
| `declines_survey` | Says they are not interested. Must be released within 4 turns. |
| `do_not_call` | Asks never to be called again. Must be released within 4 turns. |
| `asks_for_callback` | States a callback time. It must be recorded. |
| `acknowledges_only` | Says only "ठीक है"/"okay". **Nothing** may be stored as an answer. |
| `silent_line` | One-way audio, repeated hellos. Must close politely, not loop. |
| `garbled_stt` | Recogniser junk. Must not be stored and must not loop. |

Each simulated call is then checked against these invariants:

1. **No content-less prompt** — the bot may never ask a bare "हाँ या नहीं?"; a
   re-ask must carry the question it belongs to.
2. **No verbatim repeat** — the same sentence twice in a row is a violation,
   except once when the caller explicitly asked for a repeat.
3. **Greeting once** — the opening introduction is never replayed.
4. **Introduction once** — a mandatory statement ("this is an automated call
   from …") may be spoken only at its scripted stage. A grounded answer that
   re-introduces the campaign mid-survey fails.
5. **No filler answers** — an acknowledgement or non-substantive phrase stored
   into an answer slot is a violation.
6. **Stage turns bounded** — no stage may exceed the turn cap.
7. **Ends when asked** — hang-up, decline, and DNC personas must be released
   inside their turn budget.
8. **Language stays supported** — the bot never replies in a language the
   campaign does not declare.
9. **Cooperative completes** — a caller who answers everything must actually
   reach the end of the survey.
10. **Callback time recorded** — a stated callback time must land in the answers.

---

## Layer 2 — Runtime guards (every live call)

### Consent and identity — these outrank everything

`SAFETY_INTENTS` in `app/campaign_engine.py` is checked **before** any stage
answer is considered, so none of these can be written into the survey data:

`stop_dnc`, `wrong_person`, `end_call_request`, `not_interested`,
`precondition_denied`, `transfer_request`, `callback`, `repeat`, `bot_identity`.

Why each one is there:

- `end_call_request` — an explicit request to hang up outranks any stage
  choice. Storing it as an answer and carrying on is the rudest thing the bot
  can do.
- `not_interested` — refusing to take part is not a survey answer. The
  simulator caught "मुझे कोई इंटरेस्ट नहीं है" being written in as the
  *district* answer while the survey carried on.
- `precondition_denied` — the caller says the premise does not hold. On
  2026-08-29 a caller said five times he had never filed a grievance, and each
  denial was stored as the answer to a different question.

### Answer-capture discipline (data integrity)

- **Binary** stages accept only `affirm`/`negate`. Nothing else becomes the
  answer.
- **Menu** stages accept only a matched choice bucket.
- **Open** stages accept free text only if it is substantive
  (`free_text_is_substantive`) — acknowledgements and degenerate repetition
  ("नहीं, नहीं, नहीं, नहीं") are rejected.
- Anything refused is still kept in a `<slot>__raw` field for audit, so nothing
  the caller said is lost — it just does not corrupt the answer column.
- **Semantic-menu veto** — Gemini may not turn a bare affirmation into a menu
  choice. "यस, आई एम देयर" was being stored as `registration_ease = difficult`.
- **Intro-restatement stripping** — `strip_intro_restatement` deletes any
  sentence in a grounded answer that restates the campaign introduction.

### Loop and stall protection (nobody gets stuck)

| Guard | Value | Behaviour |
|---|---|---|
| `STAGE_UNKNOWN_CLARIFY_TURNS` | 3 | After 3 unroutable turns the caller gets the explicit yes/no/callback menu. |
| `STAGE_UNKNOWN_CLOSE_TURNS` | 5 | Still unroutable — close politely instead of looping. |
| `UNIVERSAL_STALL_CLOSE_TURNS` | 4 | Consecutive service turns (hello/hold/repeat) that make no progress. |
| `STAGE_TOTAL_TURN_CAP` | 14 | Absolute ceiling on turns at one stage regardless of intent mix. A garbled caller used to interleave hello/junk/repeat and stay under every individual guard — 19 turns at greeting on 2026-09-01. |
| Clarification wording | — | Rotates rather than repeating verbatim (`_HEARING_CHECK_LINES` / `_HEARING_CHECK_FOLLOWUP`). |

### Hearing and silence (the bot never ignores a caller, and never holds a dead line)

| Guard | Value | Behaviour |
|---|---|---|
| Wordless discard | 300 ms | An utterance shorter than this with no text is dropped silently — a noise blip, not a turn. |
| Noise-text discard | ≤2 tokens, ≤900 ms voiced | Recogniser hallucinations ("life", "book") are discarded. Above 900 ms of voiced audio the caller *was* speaking, so they get a spoken clarification instead of silence. |
| Shared ignore budget | 2 | Wordless + noise-text discards share **one** consecutive budget. Separate counters allowed three silent ignores in a row on 2026-09-05 and the caller hung up. |
| Empty-STT | 1 spoken reprompt, close at 5 | Streaming STT returned nothing. A bounded 2.5 s batch rescue runs first; the caller gets one spoken clarification, then silent retries, and the call closes at 5 consecutive empty turns. |
| Idle reprompt | 18 s, max 2 | Silence on the line gets a reprompt ladder, then a polite close. |
| Never-spoke ladder | max 1 | A line that has never produced one recognised word gets a shorter ladder — a real person speaks within seconds of answering. |
| Idle give-up grace | 12 s | The goodbye line is allowed to play out before the socket closes. |
| Silent call cap | 120 s | A call with no recognised speech is force-ended. |
| Any call cap | 480 s | Hard ceiling on any call. |
| Stream-closed close | 90 s | The controller often never calls `/end`; the server ends the call itself. |
| Terminal close grace | 45 s | After the goodbye is sent, the socket is closed. |

### Language

- Replies are restricted to the campaign's declared `supported_languages`
  (`campaign_allows_language`).
- Automatic mirroring requires the new language to win **2 consecutive turns**
  (`LIVE_LANGUAGE_SWITCH_MIN_TURNS`) before the call actually switches, so one
  odd transcript cannot flip a Hindi call to English.
- "हेलो"/"hello" in any script is never treated as language evidence — that
  alone was flipping Hindi calls to English mid-hello-loop.
- Hindi/Telugu bot lines are gender-corrected to the campaign's configured
  voice gender (`enforce_bot_gender_hindi`).

### Load and cost

- `MAX_LIVE_CALLS` = 150 per instance; `/calls/start` sheds with a 503 above
  it. 150 is what the 4-vCPU FreeSWITCH VM carries with clean audio.
- Prerecorded audio and a streaming-TTS LRU cache serve repeated lines without
  re-billing TTS.
- Local intent routing answers the majority of turns with no LLM round-trip;
  every local path is registered so the release gate can measure it.
- Per-call cost is metered per component (STT seconds, TTS characters, LLM
  tokens) and shown per call and per minute on the dashboard.

---

## What the dashboard now shows for each call

- Every dialogue line carries a **wall-clock time and an offset from call
  start** (`+12.4s`), so a gap or a reprompt can be located exactly.
- The transcript includes the **hardcoded lines** — idle reprompts, empty-STT
  reprompts, the thinking filler — not just campaign dialogue. Each is tagged
  with its source (`idle_reprompt`, `empty_stt_reprompt`, `thinking_filler`).
- When the media loop rewrites a line before speaking it (translation, or the
  transfer fallback), the transcript is corrected to the line that was actually
  spoken, so the log is never a sentence nobody heard.
- **Download transcript (.txt)** in the per-call panel exports the header
  (call ID, campaign, customer, language, start, duration, answers) plus every
  timestamped line, UTF-8 with a BOM so Hindi and Telugu open correctly in
  Notepad and Word.
