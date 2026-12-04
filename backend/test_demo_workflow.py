"""Local demo regressions. No provider requests or phone calls."""
import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml
from fastapi.testclient import TestClient

from app import main, voice_samples, outbound_speech

ROOT = Path(__file__).resolve().parent
HEADERS = {"X-VOXA-Studio": "1"}


class DemoWorkflow(unittest.TestCase):
    def test_upload_approve_and_talk(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "UPLOADED_SCRIPT_DIR", Path(tmp)), patch.object(
                main, "persist_campaign", return_value=Path(tmp)/"record.yaml"), patch.dict(main.store.campaigns):
            client = TestClient(main.app)
            script = (ROOT/"campaigns/demo_support_feedback.yaml").read_bytes()
            result = client.post("/campaigns/upload", data={"campaign_id":"feedback-test","campaign_name":"Feedback test"},
                                 files={"file":("feedback.yaml",script)})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["status"], "DRAFT")
            approved = client.post("/campaigns/feedback-test/approve")
            self.assertEqual(approved.status_code, 200, approved.text)
            reply = client.post("/start-local-call?include_audio=false", json={"campaign_id":"feedback-test",
                                "customer_id":"demo","customer_name":"Alex"}).json()
            self.assertIn("Alex", reply["bot_text"])
            for customer, expected in [("yes speaking","feedback"),("yes","improve"),("More time for questions","Thank you")]:
                reply = client.post("/chat-turn?include_audio=false", json={"call_id":reply["call_id"],
                                    "language":"en-IN","text":customer}).json()
                self.assertIn(expected, reply["bot_text"])
            self.assertTrue(reply["end_call"])
            wrapped = yaml.safe_dump({"config":yaml.safe_load(script),"source_path":"old-path","status":"APPROVED"})
            restored = client.post("/campaigns/upload", data={"campaign_id":"restored","campaign_name":"Restored"},
                                   files={"file":("export.yaml",wrapped)}).json()
            self.assertEqual(restored["compiled_by"],"structured_yaml")
            self.assertEqual(restored["status"],"DRAFT")
            self.assertEqual(restored["config"]["stages"]["feedback"]["capture"],"demo_feedback")

    def test_model_samples(self):
        mp3 = (ROOT/"static/demo-conversation.mp3").read_bytes()
        wav = outbound_speech.as_wav(bytes(640),16000)
        async def reply(req):
            if req.url.host == "api.sarvam.ai":
                return httpx.Response(200,json={"audios":[base64.b64encode(wav).decode()]})
            return httpx.Response(200,content=wav if req.url.host=="api.cartesia.ai" else mp3)
        client_type = httpx.AsyncClient
        def mock_http(**kwargs):
            return client_type(transport=httpx.MockTransport(reply), **kwargs)
        keys = {k:"fixture" for k in ["OPENAI_API_KEY","SARVAM_API_KEY","CARTESIA_API_KEY","CARTESIA_VOICE_ID",
                                      "AZURE_SPEECH_KEY","AZURE_SPEECH_REGION","ELEVENLABS_API_KEY"]}
        with patch.dict(os.environ,keys), patch.object(httpx,"AsyncClient",mock_http), patch.object(voice_samples,"cloud_audio",return_value=mp3):
            c=TestClient(main.app)
            for provider,models in c.get("/api/voice-samples",headers=HEADERS).json().items():
                for model in models:
                    with self.subTest(provider=provider,model=model):
                        r=c.post("/api/voice-samples",headers=HEADERS,json={"provider":provider,"model":model,
                                 "language":"en-IN","text":"Hello"})
                        self.assertEqual(r.status_code,200,r.text[:80] if r.status_code!=200 else "")
                        self.assertTrue(r.headers["content-type"].startswith("audio/"))
            self.assertEqual(c.get("/api/voice-samples").status_code,403)
            self.assertEqual(c.post("/api/voice-samples",headers=HEADERS,json={"provider":"OpenAI","model":"other",
                             "language":"en-IN","text":"Hello"}).status_code,422)


if __name__ == "__main__":
    unittest.main()
