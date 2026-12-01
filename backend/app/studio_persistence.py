"""Local-development-only persistent Studio planning preferences.

Does not configure the realtime voice engine, authorize contacts, or trigger dialing.
For deployed environments replace local-only access with tenant-aware authentication.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/studio", tags=["Studio Settings"])
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "studio_preferences.sqlite3"
LOCK = threading.RLock()
ALLOWED = {
    "campaigns": list, "selectedCampaign": int, "agent": dict,
    "models": dict, "billing": dict, "settings": dict,
    "recording": bool, "transcripts": bool, "segments": list, "telephony": dict,
}


class StudioPayload(BaseModel):
    state: Dict[str, Any] = Field(default_factory=dict)


def _require_localhost(request: Request) -> None:
    # No credential-bearing frontend exists yet. Never expose these write APIs
    # to the network until proper authentication and workspace isolation exist.
    host = request.client.host if request.client else ""
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=403, detail="Local development access only")


def _db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DB_PATH), timeout=10)
    connection.execute("CREATE TABLE IF NOT EXISTS studio_state (id INTEGER PRIMARY KEY CHECK (id=1), payload TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")
    return connection


def _validate(state: Dict[str, Any]) -> Dict[str, Any]:
    if set(state) - set(ALLOWED):
        raise HTTPException(422, detail="Unrecognized Studio settings section")
    for key, value in state.items():
        typ = ALLOWED[key]
        if type(value) is not typ:
            raise HTTPException(422, detail=f"Invalid data type for {key}")
    if len(state.get("campaigns", [])) > 500 or len(state.get("segments", [])) > 500:
        raise HTTPException(422, detail="Too many planning records")
    # This endpoint holds planning preferences only, not contacts or API secrets.
    if any(key in json.dumps(state).lower() for key in ['"api_key"', '"api_token"', '"password"', '"phone_number"']):
        raise HTTPException(422, detail="Secrets and contact phone numbers cannot be stored here")
    encoded = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 256_000:
        raise HTTPException(413, detail="Studio preferences exceed size limit")
    return state


@router.get("/state")
def read_studio_state(request: Request):
    _require_localhost(request)
    with LOCK:
        with _db() as con:
            row = con.execute("SELECT payload FROM studio_state WHERE id=1").fetchone()
    return {"state": json.loads(row[0]) if row else None, "scope": "local_development", "runtime_applied": False}


@router.put("/state")
def write_studio_state(payload: StudioPayload, request: Request):
    _require_localhost(request)
    state = _validate(payload.state)
    encoded = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    with LOCK:
        with _db() as con:
            con.execute("INSERT INTO studio_state(id,payload) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,updated_at=CURRENT_TIMESTAMP", (encoded,))
    return {"saved": True, "scope": "local_development", "runtime_applied": False}
