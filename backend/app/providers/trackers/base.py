"""Pluggable object tracker interface and normalized track structures (Phase 4)."""

from dataclasses import dataclass
from typing import Protocol

from app.providers.detectors.base import DetectionBox


@dataclass(frozen=True)
class TrackerConfig:
    """Configurable thresholds for camera-local person tracking."""

    track_high_thresh: float = 0.50
    track_low_thresh: float = 0.15
    new_track_thresh: float = 0.55
    match_thresh: float = 0.25
    track_buffer: int = 15
    starting_track_number: int = 101
    target_classes: tuple[str, ...] = ("PERSON",)
    cross_camera_matching: bool = False


@dataclass(frozen=True)
class TrackedObject:
    """Temporary camera-local anonymous track state on the current frame."""

    track_number: int
    local_track_label: str
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    center_xy: tuple[float, float]
    trajectory: tuple[tuple[float, float], ...]
    interruption_count: int
    is_recovered: bool


class ObjectTrackerProvider(Protocol):
    """Protocol that ByteTrack, BoT-SORT, OC-SORT, etc. must satisfy."""

    name: str
    version: str
    license_name: str

    def reset(self) -> None: ...

    def update(
        self, detections: list[DetectionBox], frame_timestamp_sec: float = 0.0
    ) -> list[TrackedObject]: ...
