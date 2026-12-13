"""Pydantic schemas for Phase 3 object detections and model registry."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DetectorHealthResponse(BaseModel):
    """Live health and capability report for the active object detector."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    avg_latency_ms: float | None = None
    detail: str
    supported_classes: list[str]


class FaceDetectorHealthResponse(BaseModel):
    """Live health report for the detection-only face cropper (no recognition)."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    avg_latency_ms: float | None = None
    detail: str


class ModelRegistryItem(BaseModel):
    """Persisted model metadata in model_registry."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    task_type: str
    provider: str
    version: str
    device: str
    status: str
    is_experimental: bool
    license_name: str | None
    avg_latency_ms: float | None
    notes: str | None
    updated_at: datetime


class DetectionRecordResponse(BaseModel):
    """Persisted object detection output."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    camera_id: UUID | None
    video_id: UUID | None
    track_id: UUID | None
    frame_index: int | None
    frame_timestamp: datetime
    class_name: str
    confidence: float
    bbox: list[float]
    model_version: str


class VideoDetectRequest(BaseModel):
    """Parameters for running object detection across sampled video frames."""

    sample_count: int = Field(default=8, ge=1, le=24)
    confidence_threshold: float | None = Field(default=None, ge=0.05, le=0.99)


class VideoDetectResponse(BaseModel):
    """Summary and detections produced from an uploaded CCTV recording."""

    video_id: UUID
    frames_analyzed: int
    detections_saved: int
    model_version: str
    avg_frame_latency_ms: float
    detections: list[DetectionRecordResponse]
