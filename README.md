# VOXA + VOXA + Exotel — Integrated premium frontend

The customer-provided original VOXA `index.html` is preserved unchanged as `backend/static/original-voxa.html`. The operational dashboard is `backend/static/studio.html`: it keeps the original purple-white VOXA layout and adds the VOXA backend controls.

## Windows CMD quick start

From the extracted `VOXA_VOXA_Exotel_Full` folder:

```cmd
cd backend
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
set ALLOW_DRAFT_LOCAL_CALLS=true
set VOXA_TTS_PREWARM=false
set VOXA_AUDIO_CACHE_GCS=false
set REQUIRE_CLOUD_STORAGE=false
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/studio . Do not double-click the integrated HTML: it needs the VOXA server.

## Test the integrated workflow

1. In Campaigns, create a VOXA campaign with a name and message, then click **Compile campaign in VOXA**. This creates a VOXA draft with the real backend compiler, not an outbound call.
2. In **Flow & Validation**, inspect the backend-produced stages and approval messages.
3. Alternatively use **Upload & Compile** to send an actual TXT, DOCX, PDF, CSV, XLSX, YAML, or JSON campaign document through VOXA's extraction and compilation API.
4. Use **Local Microphone Test** to start an existing VOXA campaign session. Browser speech recognition and voice output are supported only when available in the browser.
5. Use **Exotel Gateway** to inspect configuration and run a test-number dry-run. A dry-run never places a call.

## Backend integration boundary

Real VOXA endpoints: `POST /campaigns`, `POST /campaigns/upload`, `GET /campaigns`, `GET /campaigns/{id}`, `POST /start-local-call`, `POST /chat-turn`, `GET /api/exotel/status`, `POST /api/exotel/dial`.

Exotel's existing REST adapter is preserved. Live phone dialing is **off by default** and requires administrator authorization, an explicit test allowlist, customer consent and valid Exotel credentials. The connect-two-numbers API is NOT the bidirectional AI Voicebot media bridge. Real live AI phone conversations require a separate supported Exotel Voicebot/WebSocket integration, Exotel account configuration, secure callbacks and public WSS endpoint.

VOXA campaign volume, batch, retries, time windows, STT/TTS provider selection and persona settings remain frontend preferences; they are not yet server-side execution constraints. KPI charts, analytics, call records and billing estimates remain demonstrative unless explicitly backed by VOXA session results. No bulk dialer is shipped.

Do not use the local app with real customers or expose it publicly without full tenant-aware authentication, authorization, verified consent, suppression, security and rate limit controls. Exotel credentials must stay on the server and never in HTML/JavaScript.


## Rebranding notes

This edition is branded **VOXA** across the dashboard and application source. The campaign compilation engine, local voice test, and Exotel integration remain in place. Previously configured environment variables using the former project prefix must be renamed to `VOXA_...` as documented in `.env.example`. Any persistent cloud paths or separately deployed services require configuration verification before use. Live outbound Exotel calling remains disabled until authorized and configured.
