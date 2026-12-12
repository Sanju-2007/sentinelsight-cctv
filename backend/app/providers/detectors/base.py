"""Pluggable object detector interfaces and shared data structures (Phase 3)."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np


class DetectorUnavailableError(RuntimeError):
    """Raised when detection is requested while no detector weights are loaded."""


@dataclass(frozen=True)
class DetectionBox:
    """Normalized object detection output returned by any detector provider."""

    class_name: str
    raw_label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    model_version: str


@dataclass(frozen=True)
class DetectorHealth:
    """Honest runtime health and metadata for an object detector provider."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    avg_latency_ms: float | None
    detail: str
    supported_classes: list[str]


class ObjectDetectorProvider(Protocol):
    """Protocol that all object detectors (RT-DETRv2, YOLO, ONNX, etc.) must satisfy."""

    name: str
    provider: str
    version: str
    license_name: str

    def load(self) -> DetectorHealth: ...

    def is_ready(self) -> bool: ...

    def health(self) -> DetectorHealth: ...

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]: ...
