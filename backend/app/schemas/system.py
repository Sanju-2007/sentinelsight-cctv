"""Pydantic schemas for health, system status, and dashboard overview."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ComponentHealth(BaseModel):
    """Health status of a single backend subsystem."""

    name: str
    status: Literal["healthy", "degraded", "unavailable", "not_configured"]
    detail: str


class HealthResponse(BaseModel):
    """Response payload for GET /api/v1/health."""

    status: Literal["healthy", "degraded"]
    app_name: str
    version: str
    environment: str
    timestamp_utc: datetime
    database: ComponentHealth
    storage: ComponentHealth


class RuntimeCapabilities(BaseModel):
    """Honest runtime and hardware inspection results."""

    python_version: str
    platform: str
    compute_device: str
    cuda_available: bool
    ffmpeg_available: bool
    opencv_available: bool
    torch_available: bool
    llm_provider: str


class PhaseReadiness(BaseModel):
    """Implementation status of each platform phase."""

    phase: int
    name: str
    status: Literal["implemented", "planned"]
    summary: str


class SystemStatusResponse(BaseModel):
    """Response payload for GET /api/v1/system/status."""

    status: Literal["healthy", "degraded"]
    timestamp_utc: datetime
    display_timezone: str
    runtime: RuntimeCapabilities
    components: list[ComponentHealth]
    phases: list[PhaseReadiness]


class CameraSummaryItem(BaseModel):
    """Lightweight camera status item for the overview table."""

    id: str
    camera_code: str
    name: str
    location: str
    stream_type: str
    status: str
    is_enabled: bool
    fps_target: int
    last_heartbeat_at: datetime | None = None
    last_error: str | None = None


class OverviewMetricsResponse(BaseModel):
    """Aggregated operational counts queried from PostgreSQL."""

    total_cameras: int = Field(ge=0)
    connected_cameras: int = Field(ge=0)
    reconnecting_cameras: int = Field(ge=0)
    disconnected_cameras: int = Field(ge=0)
    total_videos: int = Field(ge=0)
    active_tracks: int = Field(ge=0)
    events_requiring_review: int = Field(ge=0)
    unread_notifications: int = Field(ge=0)
    active_rules: int = Field(ge=0)
    registered_models: int = Field(ge=0)
    cameras: list[CameraSummaryItem]
    recent_audit_events: list[dict]


class SystemSettingsResponse(BaseModel):
    """Configurable event thresholds, retention policy, and privacy defaults."""

    detector_confidence_threshold: float
    target_inference_fps: int
    event_dedup_window_seconds: int
    pre_event_seconds: float
    post_event_seconds: float
    evidence_retention_days: int
    face_blur_thumbnails: bool
    auth_required: bool


class SystemSettingsUpdate(BaseModel):
    """Partial update for runtime thresholds and retention policy."""

    detector_confidence_threshold: float | None = Field(default=None, ge=0.1, le=0.95)
    target_inference_fps: int | None = Field(default=None, ge=1, le=30)
    event_dedup_window_seconds: int | None = Field(default=None, ge=5, le=3600)
    evidence_retention_days: int | None = Field(default=None, ge=1, le=365)
    face_blur_thumbnails: bool | None = None


class AuditLogEntry(BaseModel):
    """Immutable security and evidence-access audit entry."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    actor_id: UUID | None = None
    actor_label: str
    action: str
    resource_type: str
    resource_id: str | None = None
    details: dict = Field(default_factory=dict)
    created_at: datetime
