"""Pluggable face detector interfaces (detection-only; NO biometric recognition or matching)."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np


class FaceDetectorUnavailableError(RuntimeError):
    """Raised when face detection is requested without loaded weights."""


@dataclass(frozen=True)
class FaceDetectionBox:
    """Single detected face bounding box and optional 5-point landmarks."""

    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    landmarks_5pt: tuple[tuple[float, float], ...]
    model_version: str


@dataclass(frozen=True)
class FaceDetectorHealth:
    """Honest runtime health for the configured face detector."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    avg_latency_ms: float | None
    detail: str


class FaceDetectorProvider(Protocol):
    """Protocol for state-of-the-art face detectors (SCRFD / RetinaFace ONNX)."""

    name: str
    provider: str
    version: str
    license_name: str

    def load(self) -> FaceDetectorHealth: ...

    def is_ready(self) -> bool: ...

    def health(self) -> FaceDetectorHealth: ...

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[FaceDetectionBox]: ...
