"""Durable campaign execution planning API.

This release deliberately supports dry-run planning only. It does not dial.
Live campaign execution requires a verified provider media bridge, tenant auth,
consent evidence, jurisdictional policy, and provider concurrency approval.
"""
from __future__ import annotations
import json, sqlite3, uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router=APIRouter(prefix="/api/executions",tags=["Campaign Execution"])
DB=Path(__file__).resolve().parent.parent/"data"/"voxa_contacts.sqlite3"

def _local(req):
    if not req.client or req.client.host not in {"127.0.0.1","::1","localhost","testclient"}:
        raise HTTPException(403,"Local development only")
def _db():
    DB.parent.mkdir(parents=True,exist_ok=True); c=sqlite3.connect(DB,timeout=15); c.row_factory=sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS execution_jobs(id TEXT PRIMARY KEY,campaign_id TEXT NOT NULL,status TEXT NOT NULL,mode TEXT NOT NULL,total_contacts INTEGER NOT NULL,eligible_contacts INTEGER NOT NULL,batch_size INTEGER NOT NULL,max_concurrency INTEGER NOT NULL,max_retries INTEGER NOT NULL,timezone TEXT NOT NULL,calling_start TEXT NOT NULL,calling_end TEXT NOT NULL,created_at TEXT NOT NULL,details_json TEXT NOT NULL)""")
    return c
class Plan(BaseModel):
    campaign_id:str=Field(min_length=1,max_length=128,pattern=r"^[A-Za-z0-9_-]+$")
    batch_size:int=Field(default=50,ge=1,le=10000)
    max_concurrency:int=Field(default=5,ge=1,le=500)
    max_retries:int=Field(default=1,ge=0,le=5)
    timezone:str="Asia/Kolkata"
    calling_start:str=Field(default="10:00",pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    calling_end:str=Field(default="18:00",pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    consent_confirmed:bool=False

@router.post("/dry-run")
def create_dry_run(plan:Plan,request:Request):
    _local(request)
    try: ZoneInfo(plan.timezone)
    except ZoneInfoNotFoundError: raise HTTPException(422,"Unknown IANA time zone")
    if plan.calling_start>=plan.calling_end: raise HTTPException(422,"Calling start must be earlier than calling end")
    with _db() as c:
        rows=c.execute("SELECT COUNT(*) total, SUM(CASE WHEN consent_status='DECLARED' AND dnc=0 THEN 1 ELSE 0 END) eligible FROM contacts WHERE campaign_id=?",(plan.campaign_id,)).fetchone()
        total=int(rows['total'] or 0); eligible=int(rows['eligible'] or 0)
        if total==0: raise HTTPException(422,"No contacts imported for this campaign")
        # A spreadsheet declaration is not verified legal consent. Dry-run may count it,
        # but no dial action is ever performed by this endpoint.
        jid=uuid.uuid4().hex; now=datetime.now(timezone.utc).isoformat()
        details={"batches":(eligible+plan.batch_size-1)//plan.batch_size,"max_parallel_calls":plan.max_concurrency,
          "retry_policy":"configured_only_not_executed","consent_declarations":eligible,
          "consent_verification":"not independently verified","dial_attempts":0}
        c.execute("INSERT INTO execution_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(jid,plan.campaign_id,"DRY_RUN_READY","dry_run",total,eligible,plan.batch_size,plan.max_concurrency,plan.max_retries,plan.timezone,plan.calling_start,plan.calling_end,now,json.dumps(details)))
    return {"job_id":jid,"campaign_id":plan.campaign_id,"status":"DRY_RUN_READY","mode":"dry_run","total_contacts":total,"eligible_by_uploaded_declaration":eligible,"batch_size":plan.batch_size,"max_concurrency":plan.max_concurrency,"estimated_batches":details['batches'],"dial_attempts":0,"live_dialing_enabled":False,"notice":"No calls were placed. Uploaded consent declarations require independent verification before live dialing."}

@router.get("")
def list_jobs(request:Request,limit:int=100):
    _local(request); limit=max(1,min(limit,500))
    with _db() as c: rows=c.execute("SELECT * FROM execution_jobs ORDER BY created_at DESC LIMIT ?",(limit,)).fetchall()
    return {"items":[{**dict(r),"details":json.loads(r['details_json'])} for r in rows]}

@router.get("/{job_id}")
def get_job(job_id:str,request:Request):
    _local(request)
    with _db() as c: row=c.execute("SELECT * FROM execution_jobs WHERE id=?",(job_id,)).fetchone()
    if not row: raise HTTPException(404,"Execution job not found")
    result=dict(row); result['details']=json.loads(result.pop('details_json')); result['live_dialing_enabled']=False
    return result
