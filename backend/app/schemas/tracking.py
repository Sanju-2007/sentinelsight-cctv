"""Pydantic schemas for Phase 4 temporary anonymous tracking and trajectories."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class TrajectoryPoint(BaseModel):
    """Single timestamped coordinate in a track's movement history."""

    frame_index: int
    timestamp_sec: float
    cx: float
    cy: float
    bbox: list[float]


class TrackResponse(BaseModel):
    """Persisted temporary camera-local anonymous track."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    camera_id: UUID | None
    video_id: UUID | None
    local_track_label: str
    first_seen_at: datetime
    last_seen_at: datetime
    trajectory_points: list[dict]
    confidence_avg: float | None
    interruption_count: int
    is_active: bool


class LiveTrackItem(BaseModel):
    """In-memory active track snapshot from a running camera ingestion worker."""

    track_number: int
    local_track_label: str
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    center_xy: list[float]
    trajectory_length: int
    interruption_count: int
    is_recovered: bool


class VideoTrackRequest(BaseModel):
    """Parameters for running detection + ByteTrack across sampled video frames."""

    sample_count: int = Field(default=12, ge=2, le=48)
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)


class VideoTrackResponse(BaseModel):
    """Summary and trajectories generated for an uploaded CCTV recording."""

    video_id: UUID
    frames_analyzed: int
    tracks_created: int
    detections_saved: int
    tracker_version: str
    detector_version: str
    avg_frame_latency_ms: float
    tracks: list[TrackResponse]
