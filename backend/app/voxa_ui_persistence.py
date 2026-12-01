"""Local-only saved state for the new VOXA green UI. NOT a production account store."""
from __future__ import annotations
import json, sqlite3, threading
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
router = APIRouter(prefix="/api/voxa-ui", tags=["VOXA UI Workspace"])
DB = Path(__file__).resolve().parent.parent / "data" / "voxa_ui.sqlite3"
LOCK = threading.RLock()
SECTIONS = {"agents": list,"campaigns": list,"segments": list,"knowledge": list,"automations": list,"flow": dict,"selected": dict,"preferences": dict}
class Payload(BaseModel):
    state: dict = Field(default_factory=dict)
def localhost(request: Request):
    if request.client is None or request.client.host not in ("127.0.0.1","::1","localhost","testclient"):
        raise HTTPException(403,"Local development only")
def db():
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(str(DB),timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS voxa_ui_state (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT NOT NULL)")
    return c
@router.get("/state")
def get_state(request: Request):
    localhost(request)
    with LOCK, db() as c:
        r=c.execute("SELECT body FROM voxa_ui_state WHERE id=1").fetchone()
    return {"state":json.loads(r[0]) if r else None,"scope":"local_development","runtime_applied":False}
@router.put("/state")
def put_state(payload: Payload,request: Request):
    localhost(request)
    state=payload.state
    if set(state)-set(SECTIONS): raise HTTPException(422,"Unexpected workspace field")
    for key,value in state.items():
        if type(value) is not SECTIONS[key]: raise HTTPException(422,"Invalid field type: "+key)
    for key in ("agents","campaigns","knowledge","automations","segments"):
        if len(state.get(key,[]))>500:raise HTTPException(422,"Too many records")
    body=json.dumps(state,ensure_ascii=False,separators=(",",":"))
    if len(body.encode())>256000:raise HTTPException(413,"Workspace state too large")
    low=body.lower()
    for item in ('"api_key"','"api_token"','"password"','"phone_number"','"secret"'):
        if item in low:raise HTTPException(422,"Do not save secrets or phone numbers in UI preferences")
    with LOCK,db() as c:
        c.execute("INSERT INTO voxa_ui_state(id,body) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",(body,))
    return {"saved":True,"scope":"local_development","runtime_applied":False}
