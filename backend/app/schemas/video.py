"""Pydantic schemas for uploaded CCTV videos and frame extraction (Phase 2)."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class VideoResponse(BaseModel):
    """Public metadata for an uploaded CCTV recording."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    camera_id: UUID | None
    original_filename: str
    mime_type: str
    file_size_bytes: int
    duration_seconds: float | None
    fps: float | None
    frame_count: int | None
    width: int | None
    height: int | None
    codec: str | None
    recorded_at: datetime | None
    status: str
    error_detail: str | None
    uploaded_at: datetime
    stream_url: str
    thumbnail_url: str | None


class ExtractedFrameInfo(BaseModel):
    """Metadata for a single extracted frame from a recording."""

    frame_index: int
    timestamp_seconds: float
    image_url: str


class VideoFramesResponse(BaseModel):
    """Sampled frame timeline extracted from an uploaded recording."""

    video_id: UUID
    total_frames: int
    fps: float | None
    duration_seconds: float | None
    frames: list[ExtractedFrameInfo]
