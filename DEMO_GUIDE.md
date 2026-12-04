# VOXA outbound demonstration

Extract the folder to a new location on Windows and run START_DEMO.cmd with Python 3.12 installed. First launch installs the local demo dependencies. Open http://127.0.0.1:8000/studio in Chrome or Edge. The demo launcher disables carrier dialing and cloud prewarming for that process.

## Show the campaign in five minutes

1. Open Backend connection. Under Upload & compile a campaign file, enter “Feedback walkthrough”, set the ID to FEEDBACK_WALKTHROUGH, and choose backend/campaigns/demo_support_feedback.yaml. The response shows what Maya will say, what the backend captures and where each reply goes.
2. In Compiled campaign manager select Feedback walkthrough, inspect the flow and select Validate and approve. The English/Hindi survey includes one feedback question. Approval runs the existing checks and simulations.
3. In Local VOXA conversation select the same campaign, enter Alex, choose English and start. Answer “Yes speaking”, “Yes”, then “I would like more time for questions”. Maya thanks Alex and closes. Start again and ask for a callback or decline to see another path.
4. Open Voice & AI Marketplace. The 22-second English example plays offline and uses two synthetic Flite voices reading the tested exchange. To hear a provider, choose the preview provider, model, language and Play provider sample. Each request generates a new sample on that provider account. The language selector loads an editable phrase.
5. For the live microphone use Backend connection → Open microphone tester. Select the campaign and language. Start a session and record a short reply. The browser captures audio and the server uses the Sarvam account for speech recognition and synthesis.

## Provider settings in backend/.env

| Preview | Settings |
| --- | --- |
| Sarvam | SARVAM_API_KEY. SARVAM_TTS_MODEL and SARVAM_VOICE_EN (or HI, TE, TA, KN, ML, MR) select the model and speaker. The default is bulbul:v3. |
| OpenAI | OPENAI_API_KEY. The sample uses Alloy. |
| ElevenLabs | ELEVENLABS_API_KEY. Optionally set ELEVENLABS_VOICE_ID to a voice available to your account. |
| Azure AI Speech | AZURE_SPEECH_KEY and AZURE_SPEECH_REGION. |
| Cartesia | CARTESIA_API_KEY and CARTESIA_VOICE_ID for an accessible voice. |
| Google Cloud | Install google-cloud-texttospeech in the demo Python environment, configure Application Default Credentials, and enable Text-to-Speech. VOXA lists voices for the chosen family and language at request time. |
| Amazon Polly | Install boto3 in the demo Python environment and configure your AWS profile and region with Polly access. |
| Gemini campaign authoring | Install google-genai (see backend/requirements.txt), configure GEMINI_API_KEY or the project's Vertex settings, and set CAMPAIGN_COMPILE_MODEL to a model your account can use. |

Restart after changing .env. A selected marketplace voice affects the audition. Current outbound calls use the Sarvam settings. For real provider checks, start with one English phrase and listen for intelligibility before trying other languages. If an account lacks a model or voice, Studio shows the error.

## Existing Demo Support Hours campaign

The original contains a draft fallback flow with Avni instead of Maya. Its prebuilt audio failed because the Cloud Tasks setup was incomplete. The source contains no opening hours. Re-upload its original source.txt to regenerate the draft with the updated compiler. An English fallback now retains the supplied agent, objective and spoken greeting. It creates a needs question and a callback path from the Studio brief. Review the generated wording, translations, and approval results. A fallback can be exercised locally. A validated structured campaign or successful Gemini compilation is needed for a phone pilot.

## One real outbound call

Use OUTBOUND_SETUP.md for the Exotel Voicebot configuration, public WSS media endpoint, allowlisted recipient, admin token and Sarvam credentials. Stop the demo launcher. Start the server manually from backend with the configured .env and one worker as shown there. Use an approved campaign for the authorized phone test. Confirm the phone rings, the greeting plays, the customer can interrupt, and two spoken replies are understood. Refresh call status with the operator token to inspect the actual agent and customer transcript while its session is in memory. A carrier SID alone verifies submission.

## Regression checks

From backend, run the following in the project Python environment:

    python -m unittest test_demo_workflow test_outbound_pilot

The tests exercise upload, approval, chat, exported YAML import, model preview routes with substituted provider responses, and an Exotel media session with two simulated turns. Live provider synthesis, telephone delivery, interruption timing and Windows browser playback require an account or device test. Bulk dispatch and inbound calls remain outside this outbound pilot.
