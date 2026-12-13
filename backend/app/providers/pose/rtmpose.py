"""RTMPose ONNX provider via ONNX Runtime (Apache-2.0 MMPose export compatible)."""

from pathlib import Path
import threading

import cv2
import numpy as np

from app.providers.onnx_utils import resolve_ort_execution_providers
from app.providers.pose.base import (
    PoseHealth,
    PoseKeypoints,
    PoseUnavailableError,
)


class RTMPoseOnnxProvider:
    """Portable ONNX Runtime provider for RTMPose-style 17-keypoint models.

    Note: Pose keypoints supply body motion/posture cues only and never establish
    object possession on their own.
    """

    name = "RTMPose (ONNX)"
    provider = "onnxruntime"
    license_name = "Apache-2.0"

    def __init__(
        self,
        model_path: str = "",
        keypoint_threshold: float = 0.35,
        device: str = "cpu",
    ) -> None:
        self.version = model_path or "rtmpose-onnx-unconfigured"
        self.model_path = model_path
        self.keypoint_threshold = keypoint_threshold
        self.requested_device = device
        self.active_device = "cpu"
        self._lock = threading.RLock()
        self._session = None
        self._input_name: str | None = None
        self._status: str = "not_loaded"
        self._detail: str = (
            "No RTMPose ONNX checkpoint configured (POSE_MODEL_PATH empty). "
            "Pose cues are optional."
        )

    def load(self) -> PoseHealth:
        with self._lock:
            if not self.model_path:
                self._status = "not_loaded"
                self._detail = (
                    "POSE_MODEL_PATH is not configured. Supply an exported RTMPose .onnx path to enable pose keypoints."
                )
                return self.health()

            path = Path(self.model_path)
            if not path.exists():
                self._status = "unavailable"
                self._detail = f"Pose ONNX checkpoint not found at '{path}'."
                return self.health()

            try:
                import onnxruntime as ort

                providers, active_dev = resolve_ort_execution_providers(
                    self.requested_device, ort.get_available_providers()
                )
                sess = ort.InferenceSession(str(path), providers=providers)
                self._session = sess
                self._input_name = sess.get_inputs()[0].name
                self.active_device = active_dev
                self._status = "ready"
                self._detail = f"Loaded RTMPose ONNX model from {path.name} on {active_dev}."
            except Exception as exc:
                self._session = None
                self._status = "unavailable"
                self._detail = f"Failed to load RTMPose ONNX model: {exc}"
            return self.health()

    def is_ready(self) -> bool:
        with self._lock:
            return self._status == "ready" and self._session is not None

    def health(self) -> PoseHealth:
        with self._lock:
            return PoseHealth(
                name=self.name,
                provider=self.provider,
                version=self.version,
                license_name=self.license_name,
                device=self.active_device,
                status=self._status,  # type: ignore[arg-type]
                detail=self._detail,
            )

    def estimate(
        self, frame_bgr: np.ndarray, person_bbox_xyxy: tuple[float, float, float, float]
    ) -> PoseKeypoints:
        """Run 2D SimCC pose estimation on a cropped person bounding box."""
        if not self.is_ready():
            raise PoseUnavailableError(self._detail)

        assert self._session is not None and self._input_name is not None
        h, w = frame_bgr.shape[:2]
        x1 = max(0, int(person_bbox_xyxy[0]))
        y1 = max(0, int(person_bbox_xyxy[1]))
        x2 = min(w, int(person_bbox_xyxy[2]))
        y2 = min(h, int(person_bbox_xyxy[3]))

        if x2 <= x1 or y2 <= y1:
            return PoseKeypoints((), None, None, None, self.version)

        crop = frame_bgr[y1:y2, x1:x2]
        resized = cv2.resize(crop, (192, 256))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        norm = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

        with self._lock:
            if not self.is_ready():
                raise PoseUnavailableError(self._detail)
            assert self._session is not None and self._input_name is not None
            outputs = self._session.run(None, {self._input_name: norm})
        simcc_x, simcc_y = outputs[0][0], outputs[1][0]  # [17, W*2], [17, H*2]

        keypoints: list[tuple[float, float, float]] = []
        crop_w = float(x2 - x1)
        crop_h = float(y2 - y1)
        for idx in range(min(17, simcc_x.shape[0])):
            kx = int(np.argmax(simcc_x[idx]))
            ky = int(np.argmax(simcc_y[idx]))
            conf = float(min(simcc_x[idx, kx], simcc_y[idx, ky]))
            px = round(x1 + (kx / max(simcc_x.shape[1], 1)) * crop_w, 2)
            py = round(y1 + (ky / max(simcc_y.shape[1], 1)) * crop_h, 2)
            keypoints.append((px, py, round(conf, 4)))

        left_wrist = (
            (keypoints[9][0], keypoints[9][1])
            if len(keypoints) > 9 and keypoints[9][2] >= self.keypoint_threshold
            else None
        )
        right_wrist = (
            (keypoints[10][0], keypoints[10][1])
            if len(keypoints) > 10 and keypoints[10][2] >= self.keypoint_threshold
            else None
        )
        left_hip = (
            (keypoints[11][0], keypoints[11][1])
            if len(keypoints) > 11 and keypoints[11][2] >= self.keypoint_threshold
            else None
        )
        right_hip = (
            (keypoints[12][0], keypoints[12][1])
            if len(keypoints) > 12 and keypoints[12][2] >= self.keypoint_threshold
            else None
        )
        aspect = round(crop_w / max(crop_h, 1.0), 3)
        return PoseKeypoints(
            keypoints_xyc=tuple(keypoints),
            left_wrist_xy=left_wrist,
            right_wrist_xy=right_wrist,
            torso_aspect_ratio=aspect,
            model_version=self.version,
            left_hip_xy=left_hip,
            right_hip_xy=right_hip,
        )
