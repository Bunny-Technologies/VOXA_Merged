# VOXA outbound integration

This update combines the supplied VOXA_Merged snapshot with the supplied VOXA_Outbound_Demo snapshot. Existing merged-only documentation and live WebSocket test are retained. Live calls are disabled by default in the example configuration and START_DEMO.cmd. The demo launcher is intentionally local-only; use OUTBOUND_SETUP.md for real calling.

## Windows
Use Python 3.12. From the repository root, copy backend/.env.example to backend/.env only if you do not already have a local .env. Configure keys locally. Run START_DEMO.cmd and open http://127.0.0.1:8000/studio. For real calling, follow OUTBOUND_SETUP.md; use a consenting allowlisted recipient and a publicly reachable TLS media endpoint. Inbound and production/bulk calling are not validated.

## Tests
From backend, with the environment active, set VOXA_STATE_BACKEND=local, REQUIRE_CLOUD_STORAGE=false, VOXA_TTS_PREWARM=false, VOXA_AUDIO_CACHE_GCS=false, VOXA_OUTBOUND_ENABLED=false, EXOTEL_ENABLE_LIVE=false, then run `python -m unittest test_demo_workflow test_outbound_pilot`. Three tests passed in the merge environment with mock providers; no actual calls were placed. The older test_live_websocket.py is an interactive live test and was preserved, not run. Browser interaction and real credentials still require validation on your machine.

## Repository
Apply the accompanying binary-capable git patch to a clean feature branch based on the current main, after `git apply --check`. Do not force push or delete the repository. If the patch does not apply, stop and reconcile differences against the current repository. Check `git ls-files` for previously tracked secrets/runtime data; .gitignore does not untrack files. Rotate any credentials previously committed or shared. Use a pull request for review.
