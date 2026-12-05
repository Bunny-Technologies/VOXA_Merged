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
        try:
            sid = await submit(host, body)
            ledger("UPDATE attempts SET state='submitted',sid=? WHERE id=?", (sid,key))
        except httpx.HTTPStatusError as exc:
            state = 'rejected' if 400 <= exc.response.status_code < 500 else 'submission_unknown'
            ledger("UPDATE attempts SET state=? WHERE id=?", (state,key))
            raise HTTPException(502,f"Exotel HTTP {exc.response.status_code}. Check the carrier call log.") from exc
        except (ValueError, KeyError, TypeError, httpx.RequestError) as exc:
            ledger("UPDATE attempts SET state='submission_unknown' WHERE id=?", (key,))
            raise HTTPException(502,"Submission uncertain. Check Exotel call logs before another attempt.") from exc
    return snapshot(key)


@router.get("/api/outbound/calls/{key}", dependencies=[Depends(local_operator)])
async def status(key: UUID):
    item = snapshot(str(key))
    if item["state"] != "submitted" or not item["sid"]:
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
    greeting = await asyncio.to_thread(start_local_call, StartCallRequest(campaign_id=attempt["campaign"],
          customer_id=attempt["id"],preferred_language=attempt["language"]), include_audio=False)
    session = greeting["call_id"]
    ledger("UPDATE attempts SET session=? WHERE id=?", (session,attempt["id"]))
    language = attempt["language"]
    async def play(reply):
        nonlocal language

        language = reply.get("reply_language") or language

        print(
            f"[VOXA] Generating TTS: language={language}, rate={rate}",
            flush=True
        )

        _, pcm = await synthesize(
            reply["bot_text"], language, rate
        )

        print(
            f"[VOXA] TTS ready: bytes={len(pcm)}, "
            f"duration={len(pcm)/(rate*2):.2f}s, "
            f"rms={audioop.rms(pcm, 2)}",
            flush=True
        )

        packet_count = 0

        for i in range(0, len(pcm), 3200):
            block = pcm[i:i+3200].ljust(3200, bytes(1))

            await ws.send_json({
                "event": "media",
                "stream_sid": stream,
                "media": {
                    "payload": base64.b64encode(block).decode("ascii")
                }
            })

            packet_count += 1

        print(
            f"[EXOTEL] Sent {packet_count} audio packets",
            flush=True
        )

        mark = uuid4().hex

        await ws.send_json({
            "event": "mark",
            "stream_sid": stream,
            "mark": {"name": mark}
        })

        print("[EXOTEL] Playback mark sent", flush=True)

        return mark

    playing = await play(greeting)
    ended = bool(greeting.get("end_call"))
    utterance = bytearray()
    silence = 0
    interrupt_audio = bytearray()
    while True:
        msg = await asyncio.wait_for(ws.receive_json(), 40)
        if msg.get("stream_sid") not in (None,stream):
            raise ValueError("stream mismatch")
        event = msg.get("event")

        if event != "media":
            print(f"[EXOTEL] Received event: {event}", flush=True)

        if event == "stop":
            print("[EXOTEL] Stop reason:",
                  msg.get("stop", {}).get("reason"),
                  flush=True)
        if event == "stop":
            return "stream_ended"
        if event == "mark" and msg.get("mark",{}).get("name")==playing:
            playing = None
            if ended:
                return "conversation_completed"
        if event != "media":
            continue
        encoded = msg["media"]["payload"]
        if len(encoded)>160000:
            raise ValueError("oversized media")
        pcm = base64.b64decode(encoded,validate=True)
        loud = audioop.rms(pcm,2) >= 300
        if playing:
            interrupt_audio.clear()
            continue

        if not loud and not utterance:
            continue
        utterance.extend(pcm)
        silence = 0 if loud else silence+len(pcm)
        if silence < rate*2*0.65 and len(utterance)<rate*2*15:
            continue
        text = await transcribe(as_wav(utterance,rate),language)
        utterance.clear()
        silence = 0
        if not text:
            continue
        reply = await asyncio.to_thread(chat_turn,ChatTurnRequest(call_id=session,text=text,language=language), include_audio=False)
        ledger("UPDATE attempts SET turns=turns+1 WHERE id=?", (attempt["id"],))
        ended = bool(reply.get("end_call"))
        playing = await play(reply)


@router.websocket("/media/exotel/outbound")
async def media(ws: WebSocket):
    await ws.accept()
    key = None
    result = "media_failed"
    try:
        first = await asyncio.wait_for(ws.receive_json(),5)
        if first.get("event")=="connected":
            first = await asyncio.wait_for(ws.receive_json(),5)
        start = first["start"]
        secret = os.getenv("EXOTEL_MEDIA_SECRET","")
        supplied = start.get("custom_parameters",{}).get("auth","")
        if (first.get("event")!="start" or len(secret)<32 or not hmac.compare_digest(secret,supplied)
                or start.get("account_sid")!=os.getenv("EXOTEL_ACCOUNT_SID")):
            await ws.close(1008)
            return
        rate = int(start["media_format"]["sample_rate"])
        print(f"[EXOTEL] Stream started: sample_rate={rate}", flush=True)
        if rate not in (8000,16000,24000):
            raise ValueError("unsupported sample rate")
        sid = start["call_sid"]
        # A fast answer can race the REST response that assigned the carrier SID.
        for _ in range(12):
            rows = ledger("""UPDATE attempts SET state='connected' WHERE sid=? AND state='submitted'
                             AND created>? RETURNING id,campaign,language""",(sid,time.time()-180))
            if rows:
                break
            await asyncio.sleep(0.25)
        if not rows:
            await ws.close(1008)
            return
        key = rows[0]["id"]
        result = await asyncio.wait_for(run_voice(ws,rows[0],first["stream_sid"],rate),185)
        await ws.close()
    except WebSocketDisconnect as exc:
        print(f"[EXOTEL] Disconnected: code={exc.code}", flush=True)
        result = "disconnected"
    except (Exception, asyncio.CancelledError):
        try:
            await ws.close(1011)
        except RuntimeError:
            pass
        raise
    finally:
        if key:
            ledger("UPDATE attempts SET state=? WHERE id=?", (result,key))
