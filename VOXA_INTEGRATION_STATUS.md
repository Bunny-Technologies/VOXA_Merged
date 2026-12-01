# VOXA consolidated integration foundation

This package is based on the supplied `VOXA_Exotel_Rebranded.zip`. It preserves the existing campaign engine, Google Cloud speech implementation, Gemini client, FreeSWITCH WebSocket media path, campaign compiler/validator, and Exotel single-number adapter.

## Added in this consolidated update

- Registered the existing `app/studio_persistence.py` router in `main.py` so `/api/studio/state` is available in this source package.
- Added `/api/contacts` CSV/XLSX import, contact listing (masked phone display), and deletion endpoints backed by SQLite.
- Added provider catalogue/status endpoints for STT, TTS, LLM and telephony choices.
- Added a persistent dry-run execution-plan API. It estimates batches and concurrency but always records zero dial attempts.
- Added Audience & Contacts upload UI, campaign association, import results and contact table.
- Added telephony platform preference selection for Exotel, FreeSWITCH and Asterisk. This saves a preference only; it does not switch the runtime adapter.
- Added a campaign execution dry-run control.

## Provider/platform capability matrix

### STT

| Provider | Catalogue entry | Runtime state in supplied source |
|---|---|---|
| Google Cloud Speech | Chirp / latest short/long | Existing Google Cloud Speech paths in `main.py`; credentials and cloud permissions required |
| Deepgram | Nova 3 / Nova 2 | Catalogue only; adapter not implemented |
| Azure AI Speech | Speech-to-text | Catalogue only; adapter not implemented |
| OpenAI | Whisper / transcription | Catalogue only; adapter not implemented |
| AssemblyAI | Universal | Catalogue only; adapter not implemented |

### TTS

| Provider | Catalogue entry | Runtime state in supplied source |
|---|---|---|
| Google Cloud Text-to-Speech | Neural2 / Chirp3-HD | Existing Google Cloud TTS paths in `main.py`; credentials required |
| ElevenLabs | Multilingual v2 / Flash | Catalogue only; adapter not implemented |
| Azure AI Speech | Neural voice | Catalogue only; adapter not implemented |
| OpenAI | TTS 1 / TTS 1 HD | Catalogue only; adapter not implemented |
| Cartesia | Sonic | Catalogue only; adapter not implemented |

### LLM

| Provider | Runtime state |
|---|---|
| Google Gemini | Existing `genai_client.py` integration; API key or Google Cloud/Vertex configuration required |
| OpenAI | Catalogue only; adapter not implemented |
| Anthropic | Catalogue only; adapter not implemented |
| Azure OpenAI | Catalogue only; adapter not implemented |

### Telephony

| Platform | Runtime state in supplied source |
|---|---|
| FreeSWITCH | Existing WebSocket media/runtime integration is present in `main.py`; external dialer/controller, SIP routing, deployment URL, and production hardening must be verified. |
| Exotel | Existing REST connect-two-numbers test adapter and dry-run. It is **not** an AI media bridge and bulk dialing is not implemented. |
| Asterisk | Selection/catalogue only; ARI/SIP/media adapter not implemented. |

Provider catalogues are selectable options, not proof that a provider is supported in production. The status endpoint reports presence of environment configuration only; it does not perform a paid live provider test.

## New local endpoints

- `GET /api/studio/state`, `PUT /api/studio/state`
- `GET /api/contacts/capabilities`
- `POST /api/contacts/import/{campaign_id}` (multipart `file`, plus `consent_confirmed`)
- `GET /api/contacts/{campaign_id}` (phone numbers masked)
- `DELETE /api/contacts/{campaign_id}/{contact_id}`
- `GET /api/providers/catalog`
- `GET /api/providers/status`
- `POST /api/executions/dry-run`
- `GET /api/executions`
- `GET /api/executions/{job_id}`

New configuration/contact/execution endpoints are localhost-only. Do not expose them to a public network without authentication, tenant isolation, CSRF protection where relevant, rate limiting, audit logging, encryption at rest, and appropriate retention/deletion controls.

## Contact file format

CSV or XLSX, with a header row. Recognized phone headers include `phone_number`, `phone`, `mobile`, `mobile_number`, and `msisdn`. Optional recognized columns include customer name, language, consent/opt-in and DNC/opt-out. Phone numbers must be E.164 (for example `+919876543210`). Legacy `.xls` must be saved as `.xlsx` first.

Consent is only treated as a *declared value in the uploaded file*. The checkbox is an operator assertion; neither is independent proof of lawful consent. No imported contact is automatically dialed. DNC/opt-out records are marked suppressed.

## Important functionality still requiring provider work/credentials

This is an integration foundation, not a declaration that all seven product phases are production-complete. In particular:

1. The new campaign planner is dry-run only; there is no bulk dialer, worker fleet, pause/resume/stop execution loop, retry executor, or durable call queue consuming contacts.
2. Exotel's current adapter can connect two numbers but does not stream bidirectional audio to the VOXA AI engine. Do not use it as an AI voicebot call.
3. Asterisk ARI/media integration is not implemented.
4. FreeSWITCH runtime code exists, but the supplied archive does not prove a complete deployment/origination path for the customer's environment. Validate the existing controller and media contract before enabling production use.
5. Only Google Cloud STT/TTS and Gemini have existing provider-specific code paths in this archive. Other provider choices require adapter implementations, credential handling, language/model validation, retries, timeout handling and billing meters.
6. Overview, Call Intelligence, Analytics and Usage & Billing still contain demo/sample data and require actual event aggregation and metering APIs.
7. The Studio preferences and new contacts/execution stores are local SQLite development stores. They are not a tenant-isolated production database. Phone numbers are stored locally and must be protected before real customer data is used.

## Run locally (Windows)

From the project root:

```cmd
voxa_env\Scripts\activate.bat
cd backend
python -m py_compile app\main.py app\studio_persistence.py app\contact_management.py app\provider_catalog.py app\campaign_execution.py
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/static/studio.html`.

Use synthetic contacts first. Test uploads and dry-run execution only. No endpoint added in this package places a call.
