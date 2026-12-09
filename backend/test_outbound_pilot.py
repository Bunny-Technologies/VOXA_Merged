"""Offline integration test. No outbound network or real calls."""
import base64
import audioop
import math
import struct
import json
import os
import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from app import main, outbound_calls, outbound_speech
from app.campaign_engine import Campaign


class OutboundPilot(unittest.TestCase):
    def test_dashboard_to_phone_turn(self):
        cfg = dict(EXOTEL_ACCOUNT_SID="demo", EXOTEL_API_TOKEN="fixture",EXOTEL_API_KEY="fixture",
                   EXOTEL_CALLER_ID="0123456789", EXOTEL_TEST_ALLOWLIST="+12025550100",
                   EXOTEL_MEDIA_SECRET="x"*32, VOXA_ADMIN_TOKEN="operator",EXOTEL_FLOW_ID="123",
                   VOXA_OUTBOUND_ENABLED="true", SARVAM_API_KEY="fixture", EXOTEL_API_HOST="api.in.exotel.com")
        calls=[]
        async def carrier(req):
            if req.url.host=="api.in.exotel.com":
                if req.method == "GET":
                    return httpx.Response(200,json={"Call":{"Status":"completed"}})
                fields=parse_qs(req.content.decode())
                self.assertEqual(fields["From"],["+12025550100"])
                self.assertNotIn("To",fields)
                self.assertTrue(fields["Url"][0].endswith("/start_voice/123"))
                calls.append("dial")
                return httpx.Response(200,json={"Call":{"Sid":"pilot-call" if len(calls)==1 else "pilot-call-2"}})
            self.assertEqual(req.url.host,"api.sarvam.ai")
            if req.url.path=="/text-to-speech":
                body=json.loads(req.content)
                self.assertTrue(body["text"].strip())
                rate = body["speech_sample_rate"]
                pcm = b"".join(struct.pack("<h", int(4000*math.sin(2*math.pi*440*i/rate))) for i in range(1600))
                wav=outbound_speech.as_wav(pcm,rate)
                return httpx.Response(200,json={"audios":[base64.b64encode(wav).decode()]})
            self.assertIn(b"RIFF",req.content)
            return httpx.Response(200,json={"transcript":"hello"})
        client=httpx.AsyncClient
        def fake_client(**kwargs):
            return client(transport=httpx.MockTransport(carrier),**kwargs)
        campaign=Campaign("demo","demo","demo",{"default_language":"en-IN","stages":{
                "greeting":{"say":"Hello. Can you hear me?", "on":{"affirm":"closing"}},
                "closing":{"say":"Goodbye.", "end":True}}},status="APPROVED")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,cfg), patch.object(
                outbound_calls,"DB",Path(tmp)/"test.db"),patch.dict(main.store.campaigns,{"demo":campaign}),patch.object(
                httpx,"AsyncClient",fake_client):
            c=TestClient(main.app)
            headers={"X-Voxa-Studio":"1","X-Voxa-Admin-Token":"operator"}
            self.assertIn("Place outbound AI call",c.get("/studio").text)
            self.assertEqual(c.post("/api/server-speech/speak",json={"text":"Hello"},headers=headers).status_code,200)
            sample=outbound_speech.as_wav(bytes(3200),16000)
            self.assertEqual(c.post("/api/server-speech/listen",files={"file":("sample.wav",sample,"audio/wav")},headers=headers).json()["text"],"hello")
            body={"campaign_id":"demo","number":"+12025550100","request_id":str(uuid4()),"consent":True}
            url="/api/outbound/calls"
            self.assertEqual(c.post(url,json=body).status_code,403)
            self.assertEqual(c.post(url,json={**body,"consent":False},headers=headers).status_code,403)
            for _ in range(2):
                reply=c.post(url,json=body,headers=headers)
                self.assertEqual(reply.json()["sid"],"pilot-call",reply.text)
            self.assertEqual(len(calls),1)
            with c.websocket_connect("/media/exotel/outbound") as ws:
                ws.send_json({"event":"start","stream_sid":"stream","start":{
                    "call_sid":"pilot-call","media_format":{"sample_rate":16000},
                    "custom_parameters":{"auth":"incorrect"},"account_sid":"demo"}})
                self.assertEqual(ws.receive()["code"],1008)
            with c.websocket_connect("/media/exotel/outbound") as ws:
                ws.send_json({"event":"connected"})
                ws.send_json({"event":"start","stream_sid":"stream","start":{
                    "call_sid":"pilot-call","media_format":{"sample_rate":16000},
                    "custom_parameters":{"auth":"x"*32},"account_sid":"demo"}})
                packet = ws.receive_json()
                self.assertEqual(packet["event"], "media")
                self.assertGreater(audioop.rms(base64.b64decode(packet["media"]["payload"]), 2), 0)
                greeting_mark = ws.receive_json()
                self.assertEqual(greeting_mark["event"], "mark")
                ws.send_json(greeting_mark)
                def audio(pcm):
                    ws.send_json({"event":"media","stream_sid":"stream","media":{
                            "payload":base64.b64encode(pcm).decode()}})
                audio(b"\xff\x0f"*3200)
                audio(bytes(22000))
                packet = ws.receive_json()
                self.assertEqual(packet["event"], "media")
                self.assertGreater(audioop.rms(base64.b64decode(packet["media"]["payload"]), 2), 0)
                mark=ws.receive_json()
                self.assertEqual(mark["event"],"mark")
                ws.send_json(mark)
                audio(b"\xff\x0f"*3200)
                audio(bytes(22000))
                packet = ws.receive_json()
                self.assertEqual(packet["event"], "media")
                self.assertGreater(audioop.rms(base64.b64decode(packet["media"]["payload"]), 2), 0)
                self.assertEqual(ws.receive_json()["event"],"mark")
                ws.send_json({"event":"stop"})
                self.assertEqual(ws.receive()["type"],"websocket.close")
            state=c.get(url+"/"+body["request_id"],headers=headers).json()
            self.assertEqual(state["state"],"stream_ended")
            self.assertEqual(state["turns"],2)
            self.assertEqual(state["carrier_status"], "completed")
            fresh = c.post(url, json={**body, "request_id":str(uuid4())}, headers=headers)
            self.assertEqual(fresh.json()["sid"], "pilot-call-2")
            self.assertEqual(len(calls), 2)
            self.assertTrue(state["session"])
            transcript_url = url+"/"+body["request_id"]+"/transcript"
            self.assertEqual(c.get(transcript_url, headers={"X-Voxa-Studio":"1"}).status_code, 403)
            transcript = c.get(transcript_url, headers=headers).json()
            self.assertTrue(transcript["available"])
            self.assertIn("hello", [turn["text"] for turn in transcript["dialogue"]])


if __name__=="__main__":
    unittest.main()
