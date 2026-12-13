"""Pydantic schemas for Phase 6 candidate incidents, evidence, reviews, and notifications."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class EventObservationOut(BaseModel):
    """Supporting AI or state-machine observation linked to an incident."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    observation_type: str
    label: str
    confidence: float | None
    observed_at: datetime
    payload: dict


class EvidenceAssetOut(BaseModel):
    """Snapshot or pre/post-event clip metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    asset_type: str
    mime_type: str
    face_blurred: bool
    duration_seconds: float | None
    retention_until: datetime | None
    created_at: datetime
    file_url: str


class IncidentReviewOut(BaseModel):
    """Recorded human reviewer decision."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    reviewer_id: UUID | None
    action: str
    notes: str | None
    reviewed_at: datetime


class IncidentSummaryOut(BaseModel):
    """List view of a candidate incident."""

    id: UUID
    incident_code: str
    event_category: str
    camera_id: UUID | None
    camera_code: str | None = None
    video_id: UUID | None
    track_id: UUID | None
    local_track_label: str | None = None
    rule_id: UUID | None
    rule_version: int | None
    model_version: str | None
    state: str
    review_status: str
    verification_status: str
    uncertainty_notes: str | None
    evidence_summary: str | None
    confidence_breakdown: dict
    started_at: datetime
    ended_at: datetime | None
    created_at: datetime
    thumbnail_url: str | None = None
    clip_url: str | None = None
    face_url: str | None = None


class IncidentDetailOut(IncidentSummaryOut):
    """Full incident details including observations, evidence assets, and review history."""

    observations: list[EventObservationOut]
    evidence_assets: list[EvidenceAssetOut]
    reviews: list[IncidentReviewOut]


class IncidentReviewRequest(BaseModel):
    """Authorized human review decision payload."""

    action: Literal["reviewed", "escalated", "needs_investigation"] = "reviewed"
    notes: str | None = Field(default=None, max_length=2000)


class IncidentDismissRequest(BaseModel):
    """False-alert dismissal payload."""

    notes: str | None = Field(default=None, max_length=2000)


class NotificationOut(BaseModel):
    """Dashboard alert notification."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    event_id: UUID | None
    channel: str
    title: str
    message: str
    severity: str
    is_read: bool
    created_at: datetime


class VideoDetectIncidentsRequest(BaseModel):
    """Options for running full Phase 3-6 pipeline on an uploaded video."""

    sample_count: int = Field(default=12, ge=2, le=48)
    run_action_model: bool = False


class VideoDetectIncidentsResponse(BaseModel):
    """Pipeline execution summary for uploaded video incident detection."""

    video_id: UUID
    frames_analyzed: int
    tracks_created: int
    incidents_created: int
    incidents_deduplicated: int
    incidents: list[IncidentSummaryOut]
