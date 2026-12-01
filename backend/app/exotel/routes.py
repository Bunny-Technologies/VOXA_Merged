"""Exotel adapter: dry-run default and strictly gated real dial test.

No bulk dialing and no audio bridge are implemented. Exotel Voicebot needs separate
bidirectional WebSocket integration and account permissions.
"""
import hmac
import os
import re
from datetime import datetime,timezone
from typing import Optional
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field
from .client import Config, ExotelError, PHONE, connect_customer

router=APIRouter(prefix='/api/exotel',tags=['Exotel'])
CALL_EVENTS={}

class DialRequest(BaseModel):
    campaign_id: str=Field(min_length=1,max_length=128,pattern=r'^[A-Za-z0-9_-]+$')
    to_number: str=Field(min_length=9,max_length=16)
    consent_confirmed: bool=False
    approved_test_number: bool=False
    record: bool=False
    dry_run: bool=True

@router.get('/status')
def status():
    cfg=Config.from_env()
    return {'provider':'exotel', 'live_enabled':os.getenv('EXOTEL_ENABLE_LIVE','false').lower()=='true',
            'credentials_configured':all([cfg.account_sid,cfg.api_key,cfg.api_token,cfg.caller_id,cfg.from_number]),
            'voicebot_stream_connected':False, 'bulk_dialing_enabled':False,
            'mode':'Outbound connect-two-numbers adapter; not an AI media bridge',
            'webhook_configured':bool(os.getenv('EXOTEL_WEBHOOK_SECRET'))}

@router.post('/dial')
def dial(request:DialRequest, x_voxa_admin_token:Optional[str]=Header(default=None)):
    if not PHONE.fullmatch(request.to_number):
        raise HTTPException(422,'Use E.164 phone number, e.g. +919876543210')
    if not request.consent_confirmed or not request.approved_test_number:
        raise HTTPException(400,'Confirm explicit consent and ownership/authorization of test number')
    if request.dry_run:
        return {'dry_run':True,'provider':'exotel','campaign_id':request.campaign_id,
                'status':'validated_not_dialed','message':'No phone call placed; ready for credential review'}
    if os.getenv('EXOTEL_ENABLE_LIVE','false').lower()!='true':
        raise HTTPException(403,'Live dialing disabled by server configuration')
    admin_token=os.getenv('VOXA_ADMIN_TOKEN','')
    if not admin_token or not x_voxa_admin_token or not hmac.compare_digest(admin_token,x_voxa_admin_token):
        raise HTTPException(403,'Valid server operator authorization required')
    allowed={s.strip() for s in os.getenv('EXOTEL_TEST_ALLOWLIST','').split(',') if s.strip()}
    if not allowed or request.to_number not in allowed:
        raise HTTPException(403,'Destination is not listed in EXOTEL_TEST_ALLOWLIST')
    callback=os.getenv('EXOTEL_STATUS_CALLBACK_URL','')
    try:
        result=connect_customer(request.to_number,campaign_id=request.campaign_id,
                                record=request.record,status_callback=callback)
    except ExotelError as exc:
        raise HTTPException(502,str(exc)) from exc
    if result.get('call_sid'):
        CALL_EVENTS[result['call_sid']]={'status':result['status'],'campaign_id':request.campaign_id,
                      'updated_at':datetime.now(timezone.utc).isoformat()}
    return {'dry_run':False,**result,'warning':'Connect-two-numbers is not an AI Voicebot session'}

@router.post('/status-callback')
async def status_callback(request:Request,x_voxa_webhook_secret:Optional[str]=Header(default=None)):
    expected=os.getenv('EXOTEL_WEBHOOK_SECRET','')
    if not expected or not x_voxa_webhook_secret or not hmac.compare_digest(expected,x_voxa_webhook_secret):
        raise HTTPException(403,'Webhook authentication not configured or rejected')
    ctype=request.headers.get('content-type','')
    if 'application/json' in ctype:
        data=await request.json()
    else:
        form=await request.form()
        data=dict(form)
    sid=str(data.get('CallSid') or data.get('Sid') or data.get('call_sid') or '')
    status=str(data.get('Status') or data.get('CallStatus') or data.get('status') or '')
    if not sid or not re.fullmatch(r'[A-Za-z0-9_-]{8,128}',sid):
        raise HTTPException(422,'Missing call SID')
    CALL_EVENTS[sid]={'status':status[:80],'updated_at':datetime.now(timezone.utc).isoformat()}
    return {'ok':True}

@router.get('/calls/{sid}')
def call_status(sid:str,x_voxa_admin_token:Optional[str]=Header(default=None)):
    token=os.getenv('VOXA_ADMIN_TOKEN','')
    if not token or not x_voxa_admin_token or not hmac.compare_digest(token,x_voxa_admin_token):
        raise HTTPException(403,'Operator authorization required')
    return CALL_EVENTS.get(sid,{'status':'unknown'})
