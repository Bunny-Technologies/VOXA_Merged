from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, field_validator


SUPPORTED_LANGUAGES = {
    "en-IN",
    "hi-IN",
    "te-IN",
    "ta-IN",
    "kn-IN",
    "ml-IN",
}


def normalize_supported_language(value: Any) -> str:
    language = str(value or "en-IN").strip()
    aliases = {
        "en": "en-IN",
        "hi": "hi-IN",
        "te": "te-IN",
        "ta": "ta-IN",
        "kn": "kn-IN",
        "ml": "ml-IN",
        "english": "en-IN",
        "hindi": "hi-IN",
        "telugu": "te-IN",
        "tamil": "ta-IN",
        "kannada": "kn-IN",
        "malayalam": "ml-IN",
    }
    normalized = aliases.get(language.lower(), language)
    return normalized if normalized in SUPPORTED_LANGUAGES else "en-IN"


class CampaignCreateRequest(BaseModel):
    """Used by POST /campaigns for pasted campaign content."""

    campaign_id: str = Field(..., min_length=1, max_length=100)
    campaign_name: str = Field(..., min_length=1, max_length=200)
    campaign_script: str = Field(..., min_length=1)

    @field_validator("campaign_id", "campaign_name", "campaign_script")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("Value cannot be empty")
        return cleaned


class StartCallRequest(BaseModel):
    """Used by POST /start-local-call for browser/local testing."""

    campaign_id: str = Field(..., min_length=1, max_length=100)
    customer_id: str = Field(default="LOCAL_CUSTOMER_001", max_length=100)
    customer_name: str = Field(default="Customer", max_length=200)
    variables: Dict[str, Any] = Field(default_factory=dict)
    preferred_language: str = Field(default="en-IN")

    @field_validator("campaign_id")
    @classmethod
    def validate_campaign_id(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("campaign_id is required")
        return cleaned

    @field_validator("customer_id", "customer_name", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("preferred_language", mode="before")
    @classmethod
    def validate_language(cls, value: Any) -> str:
        return normalize_supported_language(value)


class ChatTurnRequest(BaseModel):
    """Used by POST /chat-turn for typed local testing."""

    call_id: str = Field(..., min_length=1, max_length=150)
    text: str = Field(..., min_length=1)
    language: str = Field(default="en-IN")

    @field_validator("call_id", "text")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("Value cannot be empty")
        return cleaned

    @field_validator("language", mode="before")
    @classmethod
    def validate_language(cls, value: Any) -> str:
        return normalize_supported_language(value)


class LiveCallStartRequest(BaseModel):
    """Payload sent by the FreeSWITCH ESL controller when a call is parked."""

    freeswitch_uuid: str = Field(..., min_length=1, max_length=150)
    campaign_id: str = Field(..., min_length=1, max_length=100)
    campaign_name: str = Field(default="", max_length=200)
    customer_id: str = Field(default="", max_length=100)
    customer_name: str = Field(default="Customer", max_length=200)
    language: str = Field(default="en-IN")
    caller_number: str = Field(default="", max_length=100)
    destination_number: str = Field(default="", max_length=100)
    variables: Dict[str, Any] = Field(default_factory=dict)
    telephony: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("freeswitch_uuid", "campaign_id")
    @classmethod
    def validate_required_identifiers(cls, value: str) -> str:
        cleaned = str(value or "").strip()
        if not cleaned:
            raise ValueError("Value cannot be empty")
        return cleaned

    @field_validator(
        "campaign_name",
        "customer_id",
        "customer_name",
        "caller_number",
        "destination_number",
        mode="before",
    )
    @classmethod
    def normalize_live_text(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("language", mode="before")
    @classmethod
    def validate_live_language(cls, value: Any) -> str:
        return normalize_supported_language(value)


class LiveCallEventRequest(BaseModel):
    """Operational event posted by the FreeSWITCH controller."""

    event: str = Field(..., min_length=1, max_length=100)
    freeswitch_uuid: str = Field(default="", max_length=150)
    stage: str = Field(default="", max_length=150)
    timestamp: float = 0.0
    details: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("event", "freeswitch_uuid", "stage", mode="before")
    @classmethod
    def normalize_event_text(cls, value: Any) -> str:
        return str(value or "").strip()


class LiveCallEndRequest(BaseModel):
    """Final hang-up notification sent by the FreeSWITCH controller."""

    reason: str = Field(default="UNKNOWN", max_length=100)
    duration_seconds: int = Field(default=0, ge=0)
    freeswitch_uuid: str = Field(default="", max_length=150)
    final_stage: str = Field(default="", max_length=150)

    @field_validator("reason", "freeswitch_uuid", "final_stage", mode="before")
    @classmethod
    def normalize_end_text(cls, value: Any) -> str:
        return str(value or "").strip()


class CampaignStatusResponse(BaseModel):
    campaign_id: str
    campaign_name: str
    status: str
    campaign_type: str = "generic"
    compiled_by: str = "unknown"
    reused_existing_flow: bool = False
    stage_count: int = 0
    faq_count: int = 0
    local_intent_count: int = 0
    message: Optional[str] = None


class BotResponse(BaseModel):
    """Common response for local and FreeSWITCH call routes."""

    call_id: str
    campaign_id: str
    stage: str
    intent: str
    action: str
    bot_text: str
    end_call: bool = False
    transfer_required: bool = False
    transfer_destination: Optional[str] = None
    turn_id: Optional[str] = None
    stream_url: Optional[str] = None
    freeswitch_uuid: Optional[str] = None
    reply_language: Optional[str] = None
    detected_language: Optional[str] = None
    customer_text: Optional[str] = None
    transcript: Optional[str] = None
    audio_url: Optional[str] = None
    audio_mime_type: Optional[str] = None
    tts_provider: Optional[str] = None
    voice: Optional[str] = None
    tts_error: Optional[str] = None
    campaign_status: Optional[str] = None
    draft_test_call: bool = False
    debug: Dict[str, Any] = Field(default_factory=dict)
