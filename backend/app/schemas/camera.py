"""Pydantic schemas for camera configuration and status."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CameraZoneResponse(BaseModel):
    """Configured polygon zone for a camera."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    zone_key: str
    name: str
    zone_type: str
    polygon_points: list[list[float]]
    is_restricted: bool
    is_active: bool
    created_at: datetime


class CameraCreate(BaseModel):
    """Request schema to register an authorized camera or video source."""

    camera_code: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=2, max_length=120)
    location: str = Field(min_length=2, max_length=200)
    stream_type: Literal["rtsp", "upload", "file"] = "rtsp"
    stream_url: str | None = Field(default=None, max_length=512)
    is_enabled: bool = True
    fps_target: int = Field(default=5, ge=1, le=30)
    resolution_width: int | None = Field(default=None, ge=160, le=7680)
    resolution_height: int | None = Field(default=None, ge=120, le=4320)


class CameraUpdate(BaseModel):
    """Partial update schema for camera settings."""

    name: str | None = Field(default=None, min_length=2, max_length=120)
    location: str | None = Field(default=None, min_length=2, max_length=200)
    stream_type: Literal["rtsp", "upload", "file"] | None = None
    stream_url: str | None = Field(default=None, max_length=512)
    is_enabled: bool | None = None
    fps_target: int | None = Field(default=None, ge=1, le=30)


class CameraResponse(BaseModel):
    """Public camera representation (credentials always redacted)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    camera_code: str
    name: str
    location: str
    stream_type: str
    stream_url_masked: str | None
    status: str
    is_enabled: bool
    fps_target: int
    resolution_width: int | None
    resolution_height: int | None
    last_heartbeat_at: datetime | None
    last_error: str | None
    created_at: datetime
    updated_at: datetime


class CameraConnectionTestResponse(BaseModel):
    """Result of an on-demand connectivity probe for a camera source."""

    camera_id: UUID
    camera_code: str
    reachable: bool
    status: str
    latency_ms: float | None = None
    resolution_width: int | None = None
    resolution_height: int | None = None
    fps: float | None = None
    detail: str


class CameraIngestionStartRequest(BaseModel):
    """Optional parameters when starting camera ingestion."""

    video_id: UUID | None = None
    loop_video: bool = True
    detect_objects: bool = False
    track_people: bool = False


class CameraIngestionStatusResponse(BaseModel):
    """Live worker state for an active or stopped camera ingestion stream."""

    camera_id: UUID
    camera_code: str
    is_running: bool
    status: str
    detect_objects: bool = False
    track_people: bool = False
    last_detections_count: int = 0
    active_tracks_count: int = 0
    frames_ingested: int
    frames_dropped: int
    queue_depth: int
    queue_capacity: int
    reconnect_attempts: int
    actual_fps: float
    last_frame_at_utc: datetime | None = None
    last_error: str | None = None
