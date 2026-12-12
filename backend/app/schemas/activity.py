"""Pydantic schemas for camera zones, pose/action models, and activity analysis (Phase 5)."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CameraZoneCreate(BaseModel):
    """Create a configurable ROI polygon on a camera."""

    zone_key: str = Field(min_length=2, max_length=64, pattern=r"^[a-z0-9_-]+$")
    name: str = Field(min_length=2, max_length=120)
    zone_type: Literal["shelf", "restricted_area", "checkout", "entrance", "general"] = "shelf"
    polygon_points: list[list[float]] = Field(min_length=3)
    is_restricted: bool = False
    is_active: bool = True


class CameraZoneOut(BaseModel):
    """Persisted camera zone configuration."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    camera_id: UUID
    zone_key: str
    name: str
    zone_type: str
    polygon_points: list[list[float]]
    is_restricted: bool
    is_active: bool
    created_at: datetime


class PoseHealthResponse(BaseModel):
    """Live status of optional pose estimator."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    detail: str


class ActionModelHealthResponse(BaseModel):
    """Live status of temporal action recognition model."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    is_experimental: bool
    avg_latency_ms: float | None = None
    detail: str
    supported_actions: list[str]


class ObservableActivityItem(BaseModel):
    """Observable activity produced by the temporal state machine or action model."""

    activity_label: str
    track_label: str | None = None
    zone_key: str | None = None
    start_sec: float
    end_sec: float
    state: str
    is_normal: bool
    is_experimental: bool
    confidence: float | None = None
    evidence_summary: str
    uncertainty_notes: str
    supporting_stages: list[str]


class VideoActivityAnalyzeRequest(BaseModel):
    """Request options for Phase 5 temporal activity analysis on an uploaded video."""

    sample_count: int = Field(default=12, ge=2, le=48)
    run_action_model: bool = False


class VideoActivityAnalyzeResponse(BaseModel):
    """Activity recognition & temporal state-machine summary for a recording."""

    video_id: UUID
    camera_id: UUID | None
    zones_evaluated: int
    tracks_analyzed: int
    action_model_used: bool
    pose_model_used: bool
    activities: list[ObservableActivityItem]
