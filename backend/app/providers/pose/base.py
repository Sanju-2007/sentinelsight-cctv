"""Pluggable human pose estimation interfaces (Phase 5)."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np


class PoseUnavailableError(RuntimeError):
    """Raised when pose inference is requested without loaded weights."""


@dataclass(frozen=True)
class PoseKeypoints:
    """17-keypoint COCO pose estimate for a single person bounding box."""

    keypoints_xyc: tuple[tuple[float, float, float], ...]
    left_wrist_xy: tuple[float, float] | None
    right_wrist_xy: tuple[float, float] | None
    torso_aspect_ratio: float | None
    model_version: str


@dataclass(frozen=True)
class PoseHealth:
    """Honest runtime health for the configured pose estimator."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    detail: str


class PoseEstimatorProvider(Protocol):
    """Protocol for RTMPose / MMPose / ONNX pose estimators."""

    name: str
    provider: str
    version: str
    license_name: str

    def load(self) -> PoseHealth: ...

    def is_ready(self) -> bool: ...

    def health(self) -> PoseHealth: ...

    def estimate(
        self, frame_bgr: np.ndarray, person_bbox_xyxy: tuple[float, float, float, float]
    ) -> PoseKeypoints: ...
