"""Exotel outbound API client. No credentials or phone numbers are logged."""
from __future__ import annotations
import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

PHONE = re.compile(r"^\+[1-9][0-9]{7,14}$")

class ExotelError(Exception):
    pass

@dataclass(frozen=True)
class Config:
    account_sid: str
    api_key: str
    api_token: str
    caller_id: str
    from_number: str
    host: str

    @classmethod
    def from_env(cls):
        return cls(os.getenv('EXOTEL_ACCOUNT_SID',''),os.getenv('EXOTEL_API_KEY',''),
                   os.getenv('EXOTEL_API_TOKEN',''),os.getenv('EXOTEL_CALLER_ID',''),
                   os.getenv('EXOTEL_FROM_NUMBER',''),os.getenv('EXOTEL_API_HOST','api.in.exotel.com'))

    def validate(self):
        if not all([self.account_sid,self.api_key,self.api_token,self.caller_id,self.from_number]):
            raise ExotelError('Exotel credentials, caller ID and origin are not fully configured')
        if self.host not in ('api.in.exotel.com','api.exotel.com'):
            raise ExotelError('Exotel host must be one of the supported official API domains')
        if not PHONE.fullmatch(self.from_number):
            raise ExotelError('EXOTEL_FROM_NUMBER must use E.164')
        if not re.fullmatch(r'[A-Za-z0-9_-]{2,128}',self.account_sid):
            raise ExotelError('Invalid account SID')


def connect_customer(to_number: str, *, campaign_id: str, record: bool=False, status_callback: str='') -> dict:
    """Connect From then To using Exotel v1 two-number call API.

    IMPORTANT: From is called first. Configure it as an authorized human/SIP endpoint;
    this does not by itself create an AI Voicebot session.
    """
    cfg=Config.from_env()
    cfg.validate()
    if not PHONE.fullmatch(to_number):
        raise ExotelError('Destination must be an E.164 telephone number')
    payload={'From':cfg.from_number,'To':to_number,'CallerId':cfg.caller_id,
             'Record':str(bool(record)).lower(), 'CustomField':campaign_id[:128]}
    if status_callback:
        if not status_callback.startswith('https://'):
            raise ExotelError('Status callback must be an HTTPS URL')
        payload['StatusCallback']=status_callback
        payload['StatusCallbackEvents']='terminal,answered'
    endpoint=f'https://{cfg.host}/v1/Accounts/{urllib.parse.quote(cfg.account_sid)}/Calls/connect'
    req=urllib.request.Request(endpoint,data=urllib.parse.urlencode(payload).encode(),method='POST')
    token=base64.b64encode((cfg.api_key+':'+cfg.api_token).encode()).decode()
    req.add_header('Authorization','Basic '+token)
    req.add_header('Content-Type','application/x-www-form-urlencoded')
    try:
        with urllib.request.urlopen(req,timeout=20) as response:
            result=json.loads(response.read(1024*1024).decode('utf-8'))
            return {'call_sid':result.get('Call',{}).get('Sid'),
                    'status':result.get('Call',{}).get('Status','submitted')}
    except urllib.error.HTTPError as exc:
        raise ExotelError(f'Exotel returned HTTP {exc.code}') from None
    except (urllib.error.URLError, ValueError) as exc:
        raise ExotelError('Exotel network/response error') from exc
