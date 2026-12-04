"""Server-side speech shared by the microphone tester and outbound phone calls."""
import base64
import io
import os
import wave
from typing import Literal

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

Language = Literal["en-IN", "hi-IN", "te-IN", "ta-IN", "kn-IN"]


def local_operator(request: Request):
    if (not request.client or request.client.host not in {"127.0.0.1", "::1", "testclient"}
            or request.url.hostname not in {"127.0.0.1", "localhost", "::1", "testserver"}
            or request.headers.get("X-VOXA-Studio") != "1"
            or request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/")):
        raise HTTPException(403, "Open Studio on localhost.")


router = APIRouter(prefix="/api/server-speech", dependencies=[Depends(local_operator)])


async def sarvam(path, **kwargs):
    key = os.getenv("SARVAM_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Set SARVAM_API_KEY and restart VOXA.")
    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.post("https://api.sarvam.ai/" + path,
                                         headers={"api-subscription-key": key}, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(502, f"Sarvam {path} returned HTTP {exc.response.status_code}.") from exc
    except (httpx.RequestError, ValueError) as exc:
        raise HTTPException(502, f"Sarvam {path} unavailable.") from exc


async def transcribe(audio, language, filename="speech.wav", mime="audio/wav"):
    data = await sarvam("speech-to-text", data={"language_code": language,
                        "model": os.getenv("SARVAM_STT_MODEL", "saaras:v4")},
                        files={"file": (filename, audio, mime)})
    return str(data.get("transcript") or "").strip()


async def synthesize(text, language, rate=16000):
    data = await sarvam("text-to-speech", json={"text": text, "language_code": language,
                        "model": os.getenv("SARVAM_TTS_MODEL", "bulbul:v3"),
                        "speaker": os.getenv("SARVAM_VOICE_" + language[:2].upper(), "ishita"),
                        "speech_sample_rate": rate, "output_audio_codec": "wav"})
    try:
        wav = base64.b64decode(data["audios"][0], validate=True)
        with wave.open(io.BytesIO(wav)) as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, rate):
                raise ValueError("unexpected WAV format")
            pcm = reader.readframes(reader.getnframes())
            if not pcm:
                raise ValueError("empty audio")
        return wav, pcm
    except (ValueError, KeyError, IndexError, TypeError, EOFError, wave.Error) as exc:
        raise HTTPException(502, "Sarvam returned invalid PCM audio.") from exc


def as_wav(pcm, rate):
    target = io.BytesIO()
    with wave.open(target, "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", ""))
        writer.writeframes(pcm)
    return target.getvalue()


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=2500)
    language: Language = "en-IN"


@router.post("/speak")
async def speak(body: Speech):
    wav, _ = await synthesize(body.text, body.language)
    return Response(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})


@router.post("/listen")
async def listen(file: UploadFile = File(...), language: Language = Form("en-IN")):
    mime = (file.content_type or "").split(";")[0]
    extensions = {"audio/webm": "webm", "audio/mp4": "mp4", "audio/wav": "wav", "audio/ogg": "ogg"}
    if mime not in extensions:
        raise HTTPException(415, "Unsupported recording format.")
    audio = await file.read(2_000_001)
    if not 0 < len(audio) <= 2_000_000:
        raise HTTPException(422, "Use a short, nonempty recording.")
    return {"text": await transcribe(audio, language, "sample." + extensions[mime], mime)}
