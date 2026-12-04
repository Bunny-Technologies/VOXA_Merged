# VOXA outbound pilot on Windows

This patch targets the original VOXA_Merged project (local commit 9723560), Python 3.12, and one Uvicorn worker. Stop the server and extract the patch into the project root, beside backend. It updates main.py, requirements.txt and two dashboard pages. Keep any custom edits to those files in Git first. Keep your current backend/.env.

## Local configuration

Open CMD in the project folder with the existing virtual environment active:

    cd backend
    python -m pip install -r requirements.txt
    python test_outbound_pilot.py

The test uses a synthetic recipient and simulated external HTTP. It can run without credentials.

Merge these settings into backend/.env. Set each key only once. Use a replacement Sarvam key if the previous key was shared. Generate separate random operator and media secrets by running python -c "import secrets; print(secrets.token_urlsafe(32))" twice on your own machine.

    SARVAM_API_KEY=<new private key>
    SARVAM_STT_MODEL=saaras:v4
    SARVAM_TTS_MODEL=bulbul:v3
    SARVAM_VOICE_EN=ishita
    SARVAM_VOICE_TE=neha
    SARVAM_VOICE_TA=ritu
    EXOTEL_ACCOUNT_SID=<your account SID>
    EXOTEL_API_KEY=<your key>
    EXOTEL_API_TOKEN=<your token>
    EXOTEL_CALLER_ID=<your provisioned ExoPhone as displayed by Exotel>
    EXOTEL_API_HOST=api.in.exotel.com
    EXOTEL_FLOW_ID=<published App Bazaar flow ID>
    EXOTEL_TEST_ALLOWLIST=<your consenting test mobile in +countrycode format>
    VOXA_ADMIN_TOKEN=<first generated secret>
    EXOTEL_MEDIA_SECRET=<second generated secret>
    VOXA_OUTBOUND_ENABLED=false
    EXOTEL_ENABLE_LIVE=false

Use api.exotel.com for an account in the Singapore cluster. EXOTEL_ENABLE_LIVE controls the older two-number test. The new flow uses its own VOXA_OUTBOUND_ENABLED switch. The Sarvam calls use your provider account and may consume credits. The VOXA campaign engine decides the response. Existing campaign compilation/translation configuration still applies.

Start from backend:

    python -m uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --log-level warning

Open http://127.0.0.1:8000/static/voxa-tools.html and choose Microphone Test. Choose a compiled campaign, start the local session, click Start microphone, speak, then click Stop and send. The browser captures and plays audio. The server calls Sarvam for recognition and synthesis. No carrier is involved in this step.

## Exotel outbound flow

1. Use an Exotel account enabled for outbound calling and the bidirectional Voicebot Applet, with an ExoPhone and permission to dial the test number.
2. Provide a TLS-terminated publicly reachable WSS address that routes to the SAME running VOXA instance. Publish only the exact /media/exotel/outbound path. The dashboard and HTTP API stay on loopback. A URL pointing to localhost cannot be reached by Exotel. Use an approved public reverse proxy, real DNS and a valid certificate. For example, with Caddy on the same reachable host, configure the following block using your own hostname:

       voice.example.com {
           @outbound path /media/exotel/outbound
           handle @outbound {
               reverse_proxy 127.0.0.1:8000
           }
           handle {
               respond 404
           }
       }

   Keep query strings out of proxy/access logs. A private laptop behind NAT needs a reachable gateway or a path-restricted tunnel. Share only the media endpoint.
3. In Exotel App Bazaar, publish a flow starting with **Voicebot (bidirectional)**. Set its stream URL to the following with your actual hostname and media secret. Set an end/hang-up step after the applet. Use mono linear PCM and 16 kHz.

       wss://voice.example.com/media/exotel/outbound?sample-rate=16000&auth=YOUR_MEDIA_SECRET

   The service verifies the custom auth value in Exotel's start event, checks the account, and accepts only a Call SID returned from a VOXA outbound request. Set EXOTEL_FLOW_ID to this published flow. No incoming-number routing is required.
4. Set VOXA_OUTBOUND_ENABLED=true and restart Uvicorn. Open http://127.0.0.1:8000/studio and choose Backend connection. Refresh backend status, choose a compiled campaign under Compiled campaign manager, then validate and approve it.
5. In **Outbound AI call**, enter the allowlisted recipient, operator token, and language. Confirm consent, click **Place outbound AI call**, and confirm the displayed number. Exotel dials the recipient first. When they answer, the flow opens the WebSocket, VOXA starts the same campaign engine, and the server sends Sarvam-generated greeting audio.
6. Answer twice, interrupt once, hang up and select Refresh call status. Look for the carrier SID, a connected media session, and completed turns. A carrier submission alone confirms only API acceptance. No-answer/busy may take time to appear in carrier status. If submission is uncertain, inspect Exotel logs before starting another attempt. Use the same browser tab to refresh an outstanding attempt.

## Operational limits

This is a single-recipient pilot, with a 30-second ring timeout and 180-second call limit. Uses utterance-level Sarvam REST recognition, silence detection and playback clearing rather than streaming partial transcripts. Measure response delays and interruption accuracy on your real phone line. Retrying the same request ID reuses its durable attempt. A fresh attempt is a new call. Audio is processed in memory; the local attempt record holds the carrier and session IDs, turn count and state. Existing campaign/session logging is governed by existing VOXA settings. Account configuration, live audio quality, handset delivery and carrier billing need a real test on your account. Inbound routing, bulk dispatch and production load validation are outside this change.
