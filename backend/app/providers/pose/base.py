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
    left_hip_xy: tuple[float, float] | None = None
    right_hip_xy: tuple[float, float] | None = None
    nose_xy: tuple[float, float] | None = None
    left_shoulder_xy: tuple[float, float] | None = None
    right_shoulder_xy: tuple[float, float] | None = None


def wrist_near_hip_or_pocket(
    pose: PoseKeypoints, person_bbox: tuple[float, float, float, float]
) -> bool:
    """Return True if a confident wrist keypoint is close to hip or lower-torso pocket band."""
    pw = max(1.0, person_bbox[2] - person_bbox[0])
    ph = max(1.0, person_bbox[3] - person_bbox[1])
    thresh = 0.24 * max(pw, ph)

    wrists = [w for w in (pose.left_wrist_xy, pose.right_wrist_xy) if w is not None]
    if not wrists:
        return False
    hips = [h for h in (pose.left_hip_xy, pose.right_hip_xy) if h is not None]
    if hips:
        return any(
            ((wx - hx) ** 2 + (wy - hy) ** 2) ** 0.5 <= thresh
            for wx, wy in wrists
            for hx, hy in hips
        )
    # Fall back to normalized hip height band (48%..72% down person bbox) when hips are occluded
    hip_y_min = person_bbox[1] + 0.48 * ph
    hip_y_max = person_bbox[1] + 0.72 * ph
    return any(
        person_bbox[0] <= wx <= person_bbox[2] and hip_y_min <= wy <= hip_y_max
        for wx, wy in wrists
    )


def hand_raised_above_shoulder(
    pose: PoseKeypoints, person_bbox: tuple[float, float, float, float]
) -> bool:
    """Return True if a confident wrist keypoint is raised above shoulder/nose or upper torso band."""
    ph = max(1.0, person_bbox[3] - person_bbox[1])
    wrists = [w for w in (pose.left_wrist_xy, pose.right_wrist_xy) if w is not None]
    if not wrists:
        return False

    shoulders = [
        s for s in (pose.left_shoulder_xy, pose.right_shoulder_xy) if s is not None
    ]
    if not shoulders and len(pose.keypoints_xyc) >= 7:
        for idx in (5, 6):
            kx, ky, kc = pose.keypoints_xyc[idx]
            if kc >= 0.30:
                shoulders.append((kx, ky))

    nose = pose.nose_xy
    if nose is None and len(pose.keypoints_xyc) >= 1:
        nx, ny, nc = pose.keypoints_xyc[0]
        if nc >= 0.30:
            nose = (nx, ny)

    if shoulders:
        min_shoulder_y = min(sy for _, sy in shoulders)
        if any(wy <= min_shoulder_y - 0.03 * ph for _, wy in wrists):
            return True
    if nose is not None:
        if any(wy <= nose[1] + 0.04 * ph for _, wy in wrists):
            return True

    if not shoulders and nose is None:
        upper_y = person_bbox[1] + 0.32 * ph
        return any(
            person_bbox[0] <= wx <= person_bbox[2] and wy <= upper_y
            for wx, wy in wrists
        )
    return False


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
