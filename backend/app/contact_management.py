"""Local-development contact import and audience management API.

Imports CSV/XLSX contacts into SQLite. It never starts or schedules calls.
For production, replace localhost-only access with tenant auth, encrypted PII
storage, retention controls, and consent evidence verification.
"""
from __future__ import annotations
import csv, hashlib, io, json, re, sqlite3, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

router = APIRouter(prefix="/api/contacts", tags=["Audience & Contacts"])
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "voxa_contacts.sqlite3"
MAX_BYTES = 12 * 1024 * 1024
PHONE_RE = re.compile(r"^\+[1-9][0-9]{7,14}$")


def _local(request: Request):
    host = request.client.host if request.client else ""
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(403, "Local development only; add tenant authentication before deployment")


def _conn():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, timeout=15)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("""CREATE TABLE IF NOT EXISTS contacts (
      id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, import_id TEXT NOT NULL,
      customer_name TEXT NOT NULL DEFAULT '', phone_number TEXT NOT NULL,
      phone_hash TEXT NOT NULL, language TEXT NOT NULL DEFAULT 'en-IN',
      consent_status TEXT NOT NULL, dnc INTEGER NOT NULL DEFAULT 0,
      extra_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL,
      UNIQUE(campaign_id, phone_hash))""")
    c.execute("CREATE INDEX IF NOT EXISTS ix_contacts_campaign ON contacts(campaign_id, created_at)")
    return c


def _key(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").strip().lower())


def _truth(v: Any) -> bool:
    return str(v or "").strip().lower() in {"yes", "y", "true", "1", "consented", "opted in", "opt-in", "approved"}


def _rows(filename: str, content: bytes):
    ext = Path(filename).suffix.lower()
    if ext == ".csv":
        try: text = content.decode("utf-8-sig")
        except UnicodeDecodeError: text = content.decode("latin-1")
        return list(csv.DictReader(io.StringIO(text)))
    if ext in {".xlsx", ".xlsm"}:
        try:
            from openpyxl import load_workbook
            wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
            ws = wb.active
            vals = ws.iter_rows(values_only=True)
            headers = [str(x or "").strip() for x in next(vals, ())]
            return [dict(zip(headers, row)) for row in vals if any(x is not None for x in row)]
        except Exception as e:
            raise HTTPException(422, f"Could not read Excel workbook: {e}") from e
    raise HTTPException(415, "Upload CSV or XLSX. Legacy XLS is not supported; save it as XLSX first.")


@router.get("/capabilities")
def capabilities(request: Request):
    _local(request)
    return {"formats": [".csv", ".xlsx"], "max_upload_bytes": MAX_BYTES,
            "required_columns": ["phone_number"],
            "recognized_columns": {"name": ["name", "customer_name", "full_name"],
              "phone": ["phone", "phone_number", "mobile", "mobile_number", "telephone"],
              "language": ["language", "preferred_language", "locale"],
              "consent": ["consent", "consent_status", "opt_in", "permission"],
              "dnc": ["dnc", "do_not_call", "suppressed"]},
            "calls_enabled": False}


@router.post("/import/{campaign_id}")
async def import_contacts(campaign_id: str, request: Request, file: UploadFile = File(...),
                          consent_confirmed: bool = Form(False)):
    _local(request)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", campaign_id):
        raise HTTPException(422, "Invalid campaign ID")
    content = await file.read(MAX_BYTES + 1)
    if not content: raise HTTPException(400, "Uploaded file is empty")
    if len(content) > MAX_BYTES: raise HTTPException(413, "File exceeds 12 MB")
    rows = _rows(file.filename or "contacts.csv", content)
    if not rows: raise HTTPException(422, "No contact rows found")
    headers = list(rows[0].keys())
    by_key = {_key(h): h for h in headers}
    def col(names):
        return next((by_key[n] for n in names if n in by_key), None)
    name_col = col(["customername", "fullname", "name", "contactname"])
    phone_col = col(["phonenumber", "mobile", "mobilenumber", "phone", "telephone", "msisdn"])
    lang_col = col(["language", "preferredlanguage", "locale"])
    consent_col = col(["consent", "consentstatus", "optin", "permission", "consentconfirmed"])
    dnc_col = col(["dnc", "donotcall", "suppressed", "optout"])
    if not phone_col:
        raise HTTPException(422, "Phone column not found. Use Phone, Phone Number, Mobile or MSISDN.")
    import_id = uuid.uuid4().hex
    seen = set(); valid = invalid = duplicate = eligible = no_consent = suppressed = 0
    errors = []; inserted = []
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as con:
        for idx, row in enumerate(rows, start=2):
            raw = str(row.get(phone_col) or "").strip()
            phone = re.sub(r"[\s().-]", "", raw)
            if phone.startswith("00"): phone = "+" + phone[2:]
            if not PHONE_RE.fullmatch(phone):
                invalid += 1
                if len(errors) < 100: errors.append({"row": idx, "reason": "Invalid phone; use E.164 such as +919876543210"})
                continue
            valid += 1
            digest = hashlib.sha256(phone.encode()).hexdigest()
            if digest in seen:
                duplicate += 1
                if len(errors) < 100: errors.append({"row": idx, "reason": "Duplicate phone number in this file"})
                continue
            seen.add(digest)
            existing = con.execute("SELECT 1 FROM contacts WHERE campaign_id=? AND phone_hash=?", (campaign_id, digest)).fetchone()
            if existing:
                duplicate += 1
                if len(errors) < 100: errors.append({"row": idx, "reason": "Contact already imported for this campaign"})
                continue
            consent = bool(consent_confirmed and consent_col and _truth(row.get(consent_col)))
            dnc = bool(dnc_col and _truth(row.get(dnc_col)))
            if dnc: suppressed += 1
            if not consent: no_consent += 1
            if consent and not dnc: eligible += 1
            extra = {str(k): str(v)[:1000] for k, v in row.items() if k not in {name_col, phone_col, lang_col, consent_col, dnc_col} and v is not None}
            cid = uuid.uuid4().hex
            con.execute("INSERT INTO contacts(id,campaign_id,import_id,customer_name,phone_number,phone_hash,language,consent_status,dnc,extra_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
              (cid,campaign_id,import_id,str(row.get(name_col) or "")[:200],phone,digest,str(row.get(lang_col) or "en-IN")[:20],"DECLARED" if consent else "NOT_CONFIRMED",int(dnc),json.dumps(extra,ensure_ascii=False),now))
            inserted.append(cid)
    return {"import_id": import_id, "campaign_id": campaign_id, "file_name": file.filename,
      "rows_read": len(rows), "valid_phone_rows": valid, "invalid_rows": invalid,
      "duplicates": duplicate, "imported": len(inserted), "eligible_for_future_review": eligible,
      "consent_not_confirmed": no_consent, "suppressed_dnc": suppressed,
      "errors": errors, "calls_started": 0,
      "notice": "Consent values are declarations from the uploaded file, not independently verified permission. Imported contacts are not automatically callable."}


@router.get("/{campaign_id}")
def list_contacts(campaign_id: str, request: Request, limit: int = 200, offset: int = 0):
    _local(request)
    limit = max(1, min(limit, 500)); offset = max(0, offset)
    with _conn() as con:
        total = con.execute("SELECT COUNT(*) FROM contacts WHERE campaign_id=?", (campaign_id,)).fetchone()[0]
        rows = con.execute("SELECT id,customer_name,phone_number,language,consent_status,dnc,created_at FROM contacts WHERE campaign_id=? ORDER BY created_at DESC LIMIT ? OFFSET ?", (campaign_id,limit,offset)).fetchall()
    items = []
    for r in rows:
        p = r["phone_number"]
        items.append({"id":r["id"],"customer_name":r["customer_name"],"phone_masked":p[:4]+"••••"+p[-3:],"language":r["language"],"consent_status":r["consent_status"],"dnc":bool(r["dnc"]),"created_at":r["created_at"]})
    return {"campaign_id":campaign_id,"total":total,"items":items,"calls_enabled":False}


@router.delete("/{campaign_id}/{contact_id}")
def delete_contact(campaign_id: str, contact_id: str, request: Request):
    _local(request)
    with _conn() as con:
        cur = con.execute("DELETE FROM contacts WHERE campaign_id=? AND id=?", (campaign_id,contact_id))
    if not cur.rowcount: raise HTTPException(404,"Contact not found")
    return {"deleted":True,"campaign_id":campaign_id,"contact_id":contact_id}
