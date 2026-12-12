"""Pydantic schemas for Phase 7 monitoring rules and schema-validated NLP interpretation."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

ALLOWED_EVENT_TYPES = (
    "zone_entry",
    "possible_item_concealment",
    "unattended_object",
    "person_fall",
    "zone_dwell",
    "unusual_shelf_interaction",
    "suspicious_activity",
)


class NLPRuleSchedule(BaseModel):
    """Validated monitoring schedule window."""

    start: str = Field(default="00:00", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str = Field(default="23:59", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    timezone: str = Field(default="Asia/Kolkata", min_length=2, max_length=64)


class NLPValidatedRuleDraft(BaseModel):
    """Strict structured monitoring rule schema produced by NLP interpretation."""

    rule_name: str = Field(min_length=3, max_length=160)
    description: str | None = Field(default=None, max_length=500)
    event_type: Literal[
        "zone_entry",
        "possible_item_concealment",
        "unattended_object",
        "person_fall",
        "zone_dwell",
        "unusual_shelf_interaction",
        "suspicious_activity",
    ]
    target: str = Field(default="person", min_length=2, max_length=64)
    camera_code: str | None = None
    zone_id: str | None = None
    schedule: NLPRuleSchedule = Field(default_factory=NLPRuleSchedule)
    conditions: dict = Field(default_factory=dict)
    notification_enabled: bool = True
    human_review_required: bool = True


class MonitoringRuleCreate(BaseModel):
    """Create a draft monitoring rule (never auto-activated)."""

    rule_name: str = Field(min_length=3, max_length=160)
    description: str | None = Field(default=None, max_length=500)
    event_type: Literal[
        "zone_entry",
        "possible_item_concealment",
        "unattended_object",
        "person_fall",
        "zone_dwell",
        "unusual_shelf_interaction",
        "suspicious_activity",
    ]
    target_class: str = Field(default="person", max_length=64)
    camera_id: UUID | None = None
    zone_id: UUID | None = None
    schedule: NLPRuleSchedule = Field(default_factory=NLPRuleSchedule)
    conditions: dict = Field(default_factory=dict)
    notification_enabled: bool = True
    human_review_required: bool = True
    source_prompt: str | None = None


class MonitoringRuleUpdate(BaseModel):
    """Partial update to an existing monitoring rule."""

    rule_name: str | None = Field(default=None, min_length=3, max_length=160)
    description: str | None = None
    schedule: NLPRuleSchedule | None = None
    conditions: dict | None = None
    notification_enabled: bool | None = None
    status: Literal["draft", "active", "paused", "archived"] | None = None


class MonitoringRuleOut(BaseModel):
    """Persisted monitoring rule."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    rule_name: str
    description: str | None
    event_type: str
    target_class: str
    camera_id: UUID | None
    zone_id: UUID | None
    schedule: dict
    conditions: dict
    notification_enabled: bool
    human_review_required: bool
    status: str
    source_prompt: str | None
    rule_version: int
    approved_at: datetime | None
    created_at: datetime
    updated_at: datetime


class NLPInterpretRequest(BaseModel):
    """Natural-language request to draft a monitoring rule."""

    prompt: str = Field(min_length=4, max_length=1000)
    save_as_draft: bool = True


class NLPInterpretResponse(BaseModel):
    """Structured interpretation, validation messages, and optional saved draft rule."""

    original_prompt: str
    intent: str
    interpreter_mode: Literal["llm", "deterministic_fallback"]
    llm_available: bool
    proposed_rule: NLPValidatedRuleDraft
    matched_camera_id: UUID | None = None
    matched_zone_id: UUID | None = None
    validation_messages: list[str]
    is_valid: bool
    requires_admin_approval: bool = True
    draft_rule: MonitoringRuleOut | None = None


class NLPSearchQuery(BaseModel):
    """Validated structured search query executed via parameterized SQLAlchemy."""

    event_category: str | None = None
    camera_code: str | None = None
    review_status: str | None = None
    start_time_utc: datetime | None = None
    end_time_utc: datetime | None = None
    keywords: list[str] = Field(default_factory=list)


class NLPSearchRequest(BaseModel):
    """Natural-language incident search request."""

    query: str = Field(min_length=3, max_length=500)


class NLPSearchResponse(BaseModel):
    """Validated query parameters and matching PostgreSQL incident records."""

    original_query: str
    interpreter_mode: Literal["llm", "deterministic_fallback"]
    parsed_query: NLPSearchQuery
    total_matches: int
    incidents: list[dict]
