"""Short provider-specific auditions in the local operator dashboard."""
import asyncio
import os
import re
from contextlib import closing
from xml.sax.saxutils import escape

import httpx
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from .outbound_speech import local_operator, synthesize

router = APIRouter(prefix="/api/voice-samples", dependencies=[Depends(local_operator)])
LANGUAGES = ("en-IN", "hi-IN", "te-IN", "ta-IN", "kn-IN", "ml-IN", "mr-IN")
AZURE = dict(zip(LANGUAGES, ("Neerja", "Swara", "Shruti", "Pallavi", "Sapna", "Sobhana", "Aarohi")))


def choices():
    sarvam_model = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
    return {
        "Sarvam AI": {sarvam_model: LANGUAGES},
        "Google Cloud": {"Neural2": ["en-IN", "hi-IN"], "Chirp3-HD": LANGUAGES},
        "OpenAI": {"tts-1": LANGUAGES, "tts-1-hd": LANGUAGES},
        "ElevenLabs": {"eleven_multilingual_v2": LANGUAGES[:2], "eleven_flash_v2_5": LANGUAGES[:2]},
        "Azure AI Speech": {"neural-voice": LANGUAGES},
        "Amazon Polly": {"standard": LANGUAGES[:2], "neural": LANGUAGES[:2]},
        "Cartesia": {"sonic-3": ["en-IN", "hi-IN"]},
    }


@router.get("")
def catalog():
    return choices()


class Sample(BaseModel):
    provider: str
    model: str
    language: str
    text: str = Field(min_length=1, max_length=500)


def setting(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise HTTPException(503, f"Set {name} in backend/.env and restart.")
    return value


def cloud_audio(s):
    if s.provider == "Amazon Polly":
        import boto3
        client = boto3.client("polly", region_name=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-south-1")
        voice = "Aditi" if s.model == "standard" else "Kajal"
        response = client.synthesize_speech(Text=s.text, Engine=s.model, LanguageCode=s.language,
                                           VoiceId=voice, OutputFormat="mp3")
        with closing(response["AudioStream"]) as stream:
            return stream.read()
    from google.cloud import texttospeech as tts
    client = tts.TextToSpeechClient()
    voices = client.list_voices(language_code=s.language, timeout=15).voices
    prefix = f"{s.language}-{s.model}-"
    names = sorted(v.name for v in voices if v.name.startswith(prefix))
    if not names:
        raise HTTPException(422, f"Google returned no {s.model} voice for {s.language}.")
    return client.synthesize_speech(
        input=tts.SynthesisInput(text=s.text),
        voice=tts.VoiceSelectionParams(language_code=s.language, name=names[0]),
        audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.MP3), timeout=25
    ).audio_content


async def remote_audio(s):
    mime = "audio/mpeg"
    if s.provider == "OpenAI":
        url = "https://api.openai.com/v1/audio/speech"
        headers = {"Authorization": "Bearer " + setting("OPENAI_API_KEY")}
        payload = {"json": {"model": s.model, "voice": "alloy", "input": s.text, "response_format": "mp3"}}
    elif s.provider == "ElevenLabs":
        voice = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
        if not re.fullmatch(r"[\w-]+", voice):
            raise HTTPException(503, "Check ELEVENLABS_VOICE_ID.")
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice}"
        headers = {"xi-api-key": setting("ELEVENLABS_API_KEY")}
        payload = {"json": {"model_id": s.model, "text": s.text, "language_code": s.language[:2]}}
    elif s.provider == "Azure AI Speech":
        region = setting("AZURE_SPEECH_REGION")
        if not re.fullmatch(r"[a-z0-9]+", region):
            raise HTTPException(503, "Check AZURE_SPEECH_REGION.")
        url = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        headers = {"Ocp-Apim-Subscription-Key": setting("AZURE_SPEECH_KEY"), "Content-Type": "application/ssml+xml",
                   "X-Microsoft-OutputFormat": "audio-24khz-48kbitrate-mono-mp3", "User-Agent": "VOXA"}
        voice = f"{s.language}-{AZURE[s.language]}Neural"
        payload = {"content": f'<speak version="1.0" xml:lang="{s.language}"><voice name="{voice}">{escape(s.text)}</voice></speak>'.encode()}
    else:
        url = "https://api.cartesia.ai/tts/bytes"
        headers = {"Authorization": "Bearer " + setting("CARTESIA_API_KEY"), "Cartesia-Version": "2025-04-16"}
        payload = {"json": {"model_id": s.model, "transcript": s.text, "language": s.language[:2],
                            "voice": {"mode": "id", "id": setting("CARTESIA_VOICE_ID")},
                            "output_format": {"container": "wav", "encoding": "pcm_s16le", "sample_rate": 24000}}}
        mime = "audio/wav"
    async with httpx.AsyncClient(timeout=25) as client:
        response = await client.post(url, headers=headers, **payload)
        response.raise_for_status()
        return response.content, mime


@router.post("")
async def preview(sample: Sample):
    if sample.language not in choices().get(sample.provider, {}).get(sample.model, ()):
        raise HTTPException(422, "Choose a supported provider, model and language.")
    try:
        if sample.provider == "Sarvam AI":
            audio, _ = await synthesize(sample.text, sample.language)
            mime = "audio/wav"
        elif sample.provider in {"Google Cloud", "Amazon Polly"}:
            audio = await asyncio.to_thread(cloud_audio, sample)
            mime = "audio/mpeg"
        else:
            audio, mime = await remote_audio(sample)
        if not audio or (mime == "audio/wav" and audio[:4] != b"RIFF") or (
            mime == "audio/mpeg" and not (audio.startswith(b"ID3") or
                                          len(audio) > 1 and audio[0] == 255 and audio[1] & 224 == 224)):
            raise HTTPException(502, "The provider returned invalid audio.")
        return Response(audio, media_type=mime, headers={"Cache-Control": "no-store"})
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"{sample.provider} returned HTTP {exc.response.status_code}. Check model access and credentials.") from exc
    except ImportError as exc:
        raise HTTPException(503, f"Install backend/requirements.txt for {sample.provider} previews.") from exc
    except Exception as exc:
        raise HTTPException(502, f"{sample.provider} preview failed ({type(exc).__name__}). Check provider access and region.") from exc
