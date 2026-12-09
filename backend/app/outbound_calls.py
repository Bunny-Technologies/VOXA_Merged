"""Single-recipient outbound Voicebot pilot. Controls are localhost-only."""
import asyncio
import audioop
import base64
import hmac
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from .models import ChatTurnRequest, StartCallRequest
from .outbound_speech import Language, as_wav, local_operator, synthesize, transcribe

router = APIRouter()
DB = Path(__file__).resolve().parents[1] / "data" / "outbound_attempts.sqlite3"


def ledger(query, args=()):
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS attempts
            (id TEXT PRIMARY KEY, sid TEXT UNIQUE, campaign TEXT, language TEXT,
             state TEXT, created REAL, session TEXT, turns INTEGER DEFAULT 0)""")
        cur = db.execute(query, args)
        return [dict(row) for row in cur.fetchall()]


def snapshot(key):
    rows = ledger("SELECT id,sid,campaign,state,session,turns FROM attempts WHERE id=?", (key,))
    if not rows:
        raise HTTPException(404, "Unknown attempt.")
    return rows[0]


class Dial(BaseModel):
    request_id: UUID
    campaign_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")
    number: str = Field(pattern=r"^\+[1-9][0-9]{7,14}$")
    language: Language = "en-IN"
    consent: bool


def validate_settings(token, body):
    admin = os.getenv("VOXA_ADMIN_TOKEN", "")
    if not admin or not hmac.compare_digest(admin, token or ""):
        raise HTTPException(403, "Enter the configured operator token.")
    if os.getenv("VOXA_OUTBOUND_ENABLED", "").lower() != "true":
        raise HTTPException(403, "VOXA_OUTBOUND_ENABLED is disabled.")
    if not body.consent or body.number not in {x.strip() for x in os.getenv("EXOTEL_TEST_ALLOWLIST","").split(",")}:
        raise HTTPException(403, "Confirm consent and use an allowlisted test number.")
    fields = ["EXOTEL_ACCOUNT_SID", "EXOTEL_API_KEY", "EXOTEL_API_TOKEN", "EXOTEL_CALLER_ID",
              "EXOTEL_FLOW_ID", "EXOTEL_MEDIA_SECRET", "SARVAM_API_KEY"]
    missing = [name for name in fields if not os.getenv(name)]
    if missing:
        raise HTTPException(503, "Set " + ", ".join(missing))
    host = os.getenv("EXOTEL_API_HOST", "api.in.exotel.com")
    if host not in {"api.exotel.com","api.in.exotel.com"} or not all(
            re.fullmatch(r"[A-Za-z0-9_-]+", os.environ[k]) for k in ("EXOTEL_ACCOUNT_SID","EXOTEL_FLOW_ID")):
        raise HTTPException(503, "Check Exotel host, SID and flow ID.")
    if len(os.environ["EXOTEL_MEDIA_SECRET"]) < 32:
        raise HTTPException(503, "Use a media secret of at least 32 characters.")
    return host


async def submit(host, body):
    account = os.environ["EXOTEL_ACCOUNT_SID"]
    flow = os.environ["EXOTEL_FLOW_ID"]
    async with httpx.AsyncClient(timeout=20) as client:
        res = await client.post(f"https://{host}/v1/Accounts/{account}/Calls/connect.json",
                 auth=(os.environ["EXOTEL_API_KEY"], os.environ["EXOTEL_API_TOKEN"]),
                 data={"From":body.number, "CallerId":os.environ["EXOTEL_CALLER_ID"],
                       "Url":f"http://my.exotel.com/{account}/exoml/start_voice/{flow}",
                       "TimeLimit":"180", "TimeOut":"30", "Record":"false"})
    res.raise_for_status()
    sid = res.json()["Call"]["Sid"]
    if not isinstance(sid,str) or not sid:
        raise ValueError("missing SID")
    return sid


@router.post("/api/outbound/calls", dependencies=[Depends(local_operator)])
async def dial(body: Dial, x_voxa_admin_token: str = Header("")):
    from .main import store
    host = validate_settings(x_voxa_admin_token, body)
    try:
        campaign = store.get_campaign(body.campaign_id)
    except KeyError:
        raise HTTPException(404, "Campaign not found.")
    if campaign.status != "APPROVED":
        raise HTTPException(409, "Approve this campaign before dialing.")
    key = str(body.request_id)
    inserted = ledger("""INSERT INTO attempts(id,campaign,language,state,created)
                      VALUES(?,?,?,'submitting',?) ON CONFLICT(id) DO NOTHING RETURNING id""",
                      (key,body.campaign_id,body.language,time.time()))
    if inserted:
        print(f"[EXOTEL] Submitting fresh attempt {key}; flow={os.environ['EXOTEL_FLOW_ID']}", flush=True)
        try:
            sid = await submit(host, body)
            ledger("UPDATE attempts SET state='submitted',sid=? WHERE id=?", (sid,key))
            print(f"[EXOTEL] Call accepted: attempt={key}, sid={sid}", flush=True)
        except httpx.HTTPStatusError as exc:
            state = 'rejected' if 400 <= exc.response.status_code < 500 else 'submission_unknown'
            ledger("UPDATE attempts SET state=? WHERE id=?", (state,key))
            raise HTTPException(502,f"Exotel HTTP {exc.response.status_code}. Check the carrier call log.") from exc
        except (ValueError, KeyError, TypeError, httpx.RequestError) as exc:
            ledger("UPDATE attempts SET state='submission_unknown' WHERE id=?", (key,))
            raise HTTPException(502,"Submission uncertain. Check Exotel call logs before another attempt.") from exc
    else:
        print(f"[EXOTEL] Existing attempt {key}; no new carrier call", flush=True)
    return snapshot(key)


@router.get("/api/outbound/calls/{key}", dependencies=[Depends(local_operator)])
async def status(key: UUID):
    item = snapshot(str(key))
    if not item["sid"]:
        return item
    host = os.getenv("EXOTEL_API_HOST", "api.in.exotel.com")
    if host not in {"api.in.exotel.com", "api.exotel.com"}:
        raise HTTPException(503, "Invalid Exotel host.")
    try:
        async with httpx.AsyncClient(timeout=6) as client:
            res = await client.get(f"https://{host}/v1/Accounts/{os.environ['EXOTEL_ACCOUNT_SID']}/Calls/{item['sid']}.json",
                                   auth=(os.environ["EXOTEL_API_KEY"], os.environ["EXOTEL_API_TOKEN"]))
        res.raise_for_status()
        carrier = res.json()["Call"]["Status"]
        if carrier in {"busy", "no-answer", "failed", "canceled", "completed"}:
            state = "ended_without_media" if carrier == "completed" else carrier
            ledger("UPDATE attempts SET state=? WHERE id=? AND state='submitted'", (state,str(key)))
        item = snapshot(str(key))
        item["carrier_status"] = carrier
    except (httpx.HTTPError, ValueError, KeyError):
        item["carrier_status"] = "unavailable"
    return item


@router.get("/api/outbound/calls/{key}/transcript", dependencies=[Depends(local_operator)])
def transcript(key: UUID, x_voxa_admin_token: str = Header("")):
    from .main import store
    token = os.getenv("VOXA_ADMIN_TOKEN", "")
    if not token or not hmac.compare_digest(token, x_voxa_admin_token):
        raise HTTPException(403, "Enter the configured operator token to view dialogue.")
    attempt = snapshot(str(key))
    session = store.sessions.get(attempt["session"])
    return {
        "available": session is not None,
        "dialogue": [
            {"speaker": row["speaker"], "text": row["text"], "stage": row.get("stage")}
            for row in list(session.transcript)
        ] if session else [],
    }


async def run_voice(ws, attempt, stream, rate):
    from .main import start_local_call, chat_turn
    started = time.monotonic()
    greeting = await asyncio.to_thread(start_local_call, StartCallRequest(campaign_id=attempt["campaign"],
          customer_id=attempt["id"],preferred_language=attempt["language"]), include_audio=False)
    session = greeting["call_id"]
    ledger("UPDATE attempts SET session=? WHERE id=?", (session,attempt["id"]))
    language = attempt["language"]
    print(f"[VOXA] Greeting prepared in {time.monotonic()-started:.2f}s", flush=True)

    async def play(reply):
        nonlocal language
        language = reply.get("reply_language") or language
        print(f"[VOXA] Generating TTS: language={language}, rate={rate}", flush=True)
        started = time.monotonic()
        text = reply.get("bot_text")
        if not isinstance(text, str) or not text.strip():
            print("[VOXA] Greeting/reply text is empty", flush=True)
            raise ValueError("empty bot response")
        _, pcm = await synthesize(text, language, rate)
        if not pcm or len(pcm) % 2 or audioop.rms(pcm, 2) == 0:
            print("[TTS] Rejected empty, malformed or silent PCM", flush=True)
            raise ValueError("empty or silent TTS audio")
        print(f"[TTS] Generation time: {time.monotonic()-started:.2f}s", flush=True)
        print(f"[VOXA] TTS ready: bytes={len(pcm)}, duration={len(pcm)/(rate*2):.2f}s, rms={audioop.rms(pcm, 2)}", flush=True)
        packet_count = 0
        for i in range(0, len(pcm), 3200):
            block = pcm[i:i+3200].ljust(3200, bytes(1))
            await ws.send_json({"event": "media", "stream_sid": stream,
                                "media": {"payload": base64.b64encode(block).decode("ascii")}})
            packet_count += 1
        print(f"[EXOTEL] Sent {packet_count} audio packets", flush=True)
        mark = uuid4().hex
        await ws.send_json({"event": "mark", "stream_sid": stream, "mark": {"name": mark}})
        print("[EXOTEL] Playback mark sent", flush=True)
        return mark, time.monotonic() + packet_count * 3200 / (rate * 2) + 2.0

    playing, playback_deadline = await play(greeting)
    print("[VOXA] Greeting sent. Waiting for playback", flush=True)
    ended = bool(greeting.get("end_call"))
    utterance = bytearray()
    silence = 0
    first_media = True
    last_event = time.monotonic()
    while True:
        now = time.monotonic()
        if playing and now >= playback_deadline:
            playing = None
            print("[WARNING] Playback acknowledgement not received", flush=True)
            if ended:
                return "playback_unconfirmed"
            print("[VOXA] Listening fallback activated", flush=True)
        remaining = 40 - (now - last_event)
        if remaining <= 0:
            print("[EXOTEL] No incoming events for 40 seconds", flush=True)
            return "media_idle_timeout"
        timeout = min(remaining, max(0.001, playback_deadline-now)) if playing else remaining
        try:
            msg = await asyncio.wait_for(ws.receive_json(), timeout)
        except asyncio.TimeoutError:
            continue
        last_event = time.monotonic()
        if msg.get("stream_sid") not in (None, stream):
            raise ValueError("stream mismatch")
        event = msg.get("event")
        if event != "media":
            print(f"[EXOTEL] Received event: {event}", flush=True)
        if event == "stop":
            print("[EXOTEL] Stop reason:", msg.get("stop", {}).get("reason"), flush=True)
            return "stream_ended"
        if playing and event == "mark" and msg.get("mark", {}).get("name") == playing:
            playing = None
            print("[EXOTEL] Playback confirmed", flush=True)
            if ended:
                return "conversation_completed"
            print("[VOXA] Listening to customer", flush=True)
        if event != "media":
            continue
        encoded = msg["media"]["payload"]
        if len(encoded) > 160000:
            raise ValueError("oversized media")
        pcm = base64.b64decode(encoded, validate=True)
        if not pcm or len(pcm) % 2:
            continue
        rms = audioop.rms(pcm, 2)
        if first_media:
            print(f"[EXOTEL] First incoming audio: bytes={len(pcm)}, rms={rms}", flush=True)
            first_media = False
        if playing:
            continue
        loud = rms >= 300
        if not loud and not utterance:
            continue
        if loud and not utterance:
            print(f"[STT] Customer speech detected. RMS={rms}", flush=True)
        utterance.extend(pcm)
        silence = 0 if loud else silence + len(pcm)
        if silence < rate*2*0.65 and len(utterance) < rate*2*15:
            continue
        print(f"[STT] Processing customer audio: {len(utterance)/(rate*2):.2f}s", flush=True)
        started = time.monotonic()
        text = await transcribe(as_wav(utterance, rate), language)
        print(f"[STT] Completed in {time.monotonic()-started:.2f}s. Recognized characters={len(text)}", flush=True)
        utterance.clear()
        silence = 0
        if not text:
            print("[STT] Empty transcript; listening again", flush=True)
            continue
        started = time.monotonic()
        reply = await asyncio.to_thread(chat_turn, ChatTurnRequest(call_id=session,text=text,language=language), include_audio=False)
        print(f"[VOXA] Conversation response generated in {time.monotonic()-started:.2f}s", flush=True)
        ledger("UPDATE attempts SET turns=turns+1 WHERE id=?", (attempt["id"],))
        ended = bool(reply.get("end_call"))
        playing, playback_deadline = await play(reply)
        last_event = time.monotonic()
        print("[VOXA] Reply audio sent", flush=True)


@router.websocket("/media/exotel/outbound")
async def media(ws: WebSocket):
    await ws.accept()
    print("[EXOTEL] WebSocket accepted; awaiting start", flush=True)
    key = None
    result = "media_failed"
    try:
        first = await asyncio.wait_for(ws.receive_json(),5)
        if first.get("event")=="connected":
            first = await asyncio.wait_for(ws.receive_json(),5)
        if first.get("event") != "start" or not isinstance(first.get("start"), dict):
            print("[EXOTEL] Rejected: missing start event", flush=True)
            await ws.close(1008)
            return
        start = first["start"]
        secret = os.getenv("EXOTEL_MEDIA_SECRET", "")
        params = start.get("custom_parameters") or {}
        supplied = params.get("auth", "") if isinstance(params, dict) else ""
        if len(secret) < 32 or not isinstance(supplied, str) or not hmac.compare_digest(secret, supplied):
            print("[EXOTEL] Rejected: media authentication failed (missing or mismatched auth)", flush=True)
            await ws.close(1008)
            return
        if start.get("account_sid") != os.getenv("EXOTEL_ACCOUNT_SID"):
            print("[EXOTEL] Rejected: account SID mismatch", flush=True)
            await ws.close(1008)
            return
        fmt = start["media_format"]
        rate = int(fmt["sample_rate"])
        if (rate not in (8000, 16000, 24000) or
                fmt.get("encoding", "audio/x-raw") != "audio/x-raw" or
                str(fmt.get("bit_rate", "16")) != "16"):
            print("[EXOTEL] Rejected unsupported media format", flush=True)
            raise ValueError("unsupported media format")
        sid = start["call_sid"]
        stream = first.get("stream_sid") or start.get("stream_sid")
        if not isinstance(stream, str) or not stream or (start.get("stream_sid") and start["stream_sid"] != stream):
            raise ValueError("missing or conflicting stream SID")
        print(f"[EXOTEL] Stream authenticated: sample_rate={rate}, sid={sid}", flush=True)
        # A fast answer can race the REST response that assigned the carrier SID.
        for _ in range(84):
            rows = ledger("""UPDATE attempts SET state='connected' WHERE sid=? AND state='submitted'
                             AND created>? RETURNING id,campaign,language""",(sid,time.time()-180))
            if rows:
                break
            await asyncio.sleep(0.25)
        if not rows:
            print(f"[EXOTEL] Rejected: no pending ledger entry for sid={sid}", flush=True)
            await ws.close(1008)
            return
        key = rows[0]["id"]
        print(f"[EXOTEL] Stream started: sample_rate={rate}; attempt={key}", flush=True)
        result = await asyncio.wait_for(run_voice(ws,rows[0],stream,rate),185)
        await ws.close()
    except WebSocketDisconnect as exc:
        print(f"[EXOTEL] Disconnected: code={exc.code}", flush=True)
        result = "disconnected"
    except (Exception, asyncio.CancelledError) as exc:
        # Avoid logging URLs, authentication data or customer text.
        print(f"[EXOTEL] Media failure: {type(exc).__name__}", flush=True)
        try:
            await ws.close(1011)
        except RuntimeError:
            pass
        if isinstance(exc, asyncio.CancelledError):
            raise
    finally:
        if key:
            ledger("UPDATE attempts SET state=? WHERE id=?", (result,key))
