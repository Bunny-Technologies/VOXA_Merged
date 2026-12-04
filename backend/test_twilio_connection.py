
from dotenv import dotenv_values
from twilio.rest import Client
from twilio.base.exceptions import TwilioRestException
from pathlib import Path

config = dotenv_values(Path(__file__).with_name(".env"))

sid = (config.get("TWILIO_ACCOUNT_SID") or "").strip()
token = (config.get("TWILIO_AUTH_TOKEN") or "").strip()
number = (config.get("TWILIO_PHONE_NUMBER") or "").strip()

print("Account SID format:", sid.startswith("AC"))
print("Account SID length:", len(sid))
print("Auth Token length:", len(token))

try:
    client = Client(sid, token)

    account = client.api.accounts(sid).fetch()
    print("Authentication: SUCCESS")
    print("Account name:", account.friendly_name)
    print("Account status:", account.status)

    numbers = client.incoming_phone_numbers.list(
        phone_number=number
    )

    print("Phone number available:", bool(numbers))

except TwilioRestException as e:
    print("Authentication: FAILED")
    print("Error code:", e.code)
    print("HTTP status:", e.status)
    print("Reason:", e.msg)
