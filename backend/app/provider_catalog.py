"""Provider catalogue and capability reporting. No secrets are returned.

A catalogue entry is not a claim that an adapter is installed or enabled.
The existing runtime currently implements Google Cloud speech paths and a
Gemini client; other listed providers require credentials and adapter work.
"""
from __future__ import annotations
import os
from .voice_samples import choices
from fastapi import APIRouter, Request, HTTPException
router = APIRouter(prefix="/api/providers", tags=["Provider Integrations"])

CATALOG = {
 "stt": [
  {"provider":"Google Cloud Speech","models":["chirp_2","latest_short","latest_long"],"adapter":"existing_google_cloud_path"},
  {"provider":"Deepgram","models":["nova-3","nova-2"],"adapter":"requires_adapter"},
  {"provider":"Azure AI Speech","models":["speech-to-text"],"adapter":"requires_adapter"},
  {"provider":"OpenAI","models":["whisper-1","gpt-4o-mini-transcribe"],"adapter":"requires_adapter"},
  {"provider":"AssemblyAI","models":["universal-2"],"adapter":"requires_adapter"}],
 "tts": [
  {"provider":"Google Cloud Text-to-Speech","models":["Neural2","Chirp3-HD"],"adapter":"existing_google_cloud_path"},
  {"provider":"ElevenLabs","models":["eleven_multilingual_v2","eleven_flash_v2_5"],"adapter":"requires_adapter"},
  {"provider":"Azure AI Speech","models":["neural-voice"],"adapter":"requires_adapter"},
  {"provider":"OpenAI","models":["tts-1","tts-1-hd"],"adapter":"requires_adapter"},
  {"provider":"Cartesia","models":["sonic-3"],"adapter":"requires_adapter"}],
 "llm": [
  {"provider":"Google Gemini","models":["configured_campaign_model","configured_runtime_model"],"adapter":"existing_genai_client"},
  {"provider":"OpenAI","models":["gpt-4o-mini","gpt-4.1-mini"],"adapter":"requires_adapter"},
  {"provider":"Anthropic","models":["claude-sonnet"],"adapter":"requires_adapter"},
  {"provider":"Azure OpenAI","models":["deployment_name"],"adapter":"requires_adapter"}],
 "telephony": [
  {"provider":"Exotel","protocol":"REST + provider media streaming","adapter":"limited_existing_connect_two_numbers_only","live_ai_bridge":False},
  {"provider":"FreeSWITCH","protocol":"SIP + Event Socket / media WebSocket","adapter":"legacy_runtime_references_require_review","live_ai_bridge":False},
  {"provider":"Asterisk","protocol":"ARI + External Media / SIP","adapter":"requires_adapter","live_ai_bridge":False}]
}

CATALOG["tts"] = [
    {"provider": provider, "models": list(models), "adapter": "studio_preview"}
    for provider, models in choices().items()
]
CATALOG["stt"].append({"provider": "Sarvam AI", "models": [os.getenv("SARVAM_STT_MODEL", "saaras:v4")], "adapter": "outbound_speech"})
CATALOG["telephony"][0].update(adapter="outbound_single_recipient_pilot", live_ai_bridge=True)

def _local(request: Request):
    host=request.client.host if request.client else ""
    if host not in {"127.0.0.1","::1","localhost","testclient"}:
        raise HTTPException(403,"Local development only")

@router.get("/catalog")
def catalog(request: Request):
    _local(request)
    return {"catalog":CATALOG,"note":"Catalog options do not imply an installed, authenticated, or tested provider adapter."}

@router.get("/status")
def status(request: Request):
    _local(request)
    env = {
      "Google Cloud Speech": bool(os.getenv("GOOGLE_APPLICATION_CREDENTIALS") or os.getenv("GOOGLE_CLOUD_PROJECT")),
      "Google Cloud Text-to-Speech": bool(os.getenv("GOOGLE_APPLICATION_CREDENTIALS") or os.getenv("GOOGLE_CLOUD_PROJECT")),
      "Google Gemini": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_CLOUD_PROJECT")),
      "Deepgram": bool(os.getenv("DEEPGRAM_API_KEY")), "Azure AI Speech": bool(os.getenv("AZURE_SPEECH_KEY")),
      "OpenAI": bool(os.getenv("OPENAI_API_KEY")), "AssemblyAI": bool(os.getenv("ASSEMBLYAI_API_KEY")),
      "ElevenLabs": bool(os.getenv("ELEVENLABS_API_KEY")), "Cartesia": bool(os.getenv("CARTESIA_API_KEY")),
      "Anthropic": bool(os.getenv("ANTHROPIC_API_KEY")), "Azure OpenAI": bool(os.getenv("AZURE_OPENAI_API_KEY")),
      "Exotel": bool(os.getenv("EXOTEL_ACCOUNT_SID") and os.getenv("EXOTEL_API_KEY") and os.getenv("EXOTEL_API_TOKEN") and os.getenv("EXOTEL_CALLER_ID") and os.getenv("EXOTEL_FROM_NUMBER")),
      "FreeSWITCH": bool(os.getenv("VOXA_PUBLIC_BASE_URL")),
      "Asterisk": bool(os.getenv("ASTERISK_ARI_URL") and os.getenv("ASTERISK_ARI_USERNAME") and os.getenv("ASTERISK_ARI_PASSWORD"))}
    env.update({"Sarvam AI": bool(os.getenv("SARVAM_API_KEY")),
                "Google Cloud": env["Google Cloud Text-to-Speech"],
                "Amazon Polly": bool(os.getenv("AWS_PROFILE") or os.getenv("AWS_ACCESS_KEY_ID")),
                "Exotel": all(os.getenv(key) for key in ("EXOTEL_ACCOUNT_SID","EXOTEL_API_KEY","EXOTEL_API_TOKEN","EXOTEL_CALLER_ID","EXOTEL_FLOW_ID"))})
    return {"configured":env,"live_calling_enabled":os.getenv("VOXA_OUTBOUND_ENABLED","").lower()=="true","reason":"The outbound pilot checks the operator token, recipient allowlist, consent and campaign approval on submission."}
