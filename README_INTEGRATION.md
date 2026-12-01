# VOXA Green UI + Actual FastAPI Backend (local-development integration)

This folder merges your uploaded forest-green dashboard with the Python FastAPI code in `backend/app/`.

## Install on Windows
1. Back up your existing `VOXA_Exotel_Integration` folder and data before replacing any files.
2. Extract this ZIP into a **new folder**, e.g. `C:\Users\Admin\Downloads\VOXA_Merged`, rather than overwriting your original data directory.
3. Open Command Prompt:
   ```bat
   cd /d C:\Users\Admin\Downloads\VOXA_Merged
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r backend\requirements.txt
   cd backend
   python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
4. Open `http://127.0.0.1:8000/static/studio.html`, then go to **Backend connection** and click **Refresh backend status**.
5. For your previously compiled campaigns, copy the relevant **data** directory from your own existing project into this new project's `backend/data` **while the server is stopped**; do not upload that data to a public server. You may need the same supported environment configuration as your existing installation. No credentials are included in the archive.

If your dependencies are already installed in the original virtual environment, you can instead copy just the updated `backend/static/studio.html`, `backend/app/voxa_ui_persistence.py`, and append the import/`app.include_router` lines shown at the bottom of the supplied `backend/app/main.py` into your original `main.py`. Then launch from the `backend` folder.

## What is integrated
- `/campaigns` : list compiled campaign records
- `/campaigns/{campaign_id}` : inspect compiled configuration
- `/campaigns` POST : compile a selected green-UI draft explicitly
- `/campaigns/upload` POST : upload and compile a document
- `/campaigns/{campaign_id}/approve` POST : trigger existing validation/approval
- `/api/contacts/import/{campaign_id}` POST and `/api/contacts/{campaign_id}` GET : contact upload/lookup
- `/start-local-call` POST, `/chat-turn` POST : actual local VOXA conversation engine (text responses; local testing)
- `/api/providers/catalog` and `/api/providers/status` : actual backend provider metadata and credentials present/not detected
- `/api/exotel/status` : Exotel adapter capability state
- `/api/exotel/dial` POST with `dry_run:true` ONLY : number validation (no call)
- `/api/executions/dry-run` : actual saved dry-run plan, requires existing imported contacts
- `/api/voxa-ui/state` GET/PUT : **new isolated local-only SQLite state** for green UI preferences, employees, notes, and drafts (does not configure runtime agents)

## Architecture and safeguards
- The forest-green UI still includes a browser-only illustrative employee designer and sample playground. The separate **Backend connection** tab explicitly invokes actual backend endpoints.
- AI employee definitions, knowledge notes, custom stage changes, preferred STT/TTS/LLM choices, automation drafts and telephony preferences are persisted as **planning preferences only**. They do **not** currently configure the runtime speech pipeline, knowledge retrieval or live calling.
- The original backend's limited Google speech paths and Gemini client remain unchanged. No new Sarvam/ElevenLabs/Exotel media bridge integration was fabricated.
- `GET /api/providers/status` reports **credential presence**, not successful provider calls.
- Exotel dry-run always submits `dry_run:true`; the UI contains no live-dial control.
- `/api/voxa-ui/state`, like the project's other local configuration endpoints, is **localhost-only**. Do **not** expose this project directly to the internet without authentication, user/tenant isolation, secret management and additional security testing.
- Your archive's `.venv`, any `.env` secrets, SQLite data, existing customer lists, campaign uploads, personal logs and compiled campaign records are deliberately NOT included in this distribution. Preserve those locally, separately.

## Verified in supplied runtime
- Python `compileall` and JavaScript `node --check` pass.
- FastAPI TestClient returned HTTP 200 for the new state route and original campaign, provider, Exotel status and dashboard routes.
- Writing a small test state to the new SQLite state endpoint returned HTTP 200.
- Full end-to-end browser interaction with your private provider credentials and real campaign data has **not** been tested.
