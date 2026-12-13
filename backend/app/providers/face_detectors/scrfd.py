"""InsightFace SCRFD-10GF (RetinaFace family) ONNX face detector.

Privacy notice: performs spatial face localization (bounding box + 5-point
alignment landmarks) ONLY. No recognition embeddings, identity matching, or
biometric databases are created or loaded.
"""

import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from app.providers.face_detectors.base import (
    FaceDetectionBox,
    FaceDetectorHealth,
    FaceDetectorUnavailableError,
)
from app.providers.onnx_utils import (
    resolve_ort_execution_providers,
    verify_file_sha256,
)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    """Standard greedy NMS returning kept indices sorted by descending score."""
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class RetinaFaceSCRFDDetector:
    """InsightFace SCRFD-10GF ONNX face detector via ONNX Runtime."""

    name = "InsightFace SCRFD-10GF (RetinaFace)"
    provider = "onnxruntime"
    license_name = "MIT Code / Non-Commercial Research Weights (insightface)"

    _STRIDES = (8, 16, 32)
    _NUM_ANCHORS = 2
    _INPUT_SIZE = (640, 640)

    def __init__(
        self,
        model_id: str = "KlingTeam/LivePortrait",
        model_path: str = "",
        confidence_threshold: float = 0.45,
        nms_threshold: float = 0.40,
        device: str = "cpu",
        model_revision: str = "",
        expected_sha256: str = "",
        allow_non_commercial: bool = True,
    ) -> None:
        self.model_id = model_id
        self.model_path = model_path
        self.model_revision = model_revision.strip()
        self.expected_sha256 = expected_sha256.strip()
        self.requested_device = device
        self.active_device = "cpu"
        self.allow_non_commercial = allow_non_commercial
        self.is_non_commercial_weights = not bool(model_path.strip())
        if not self.is_non_commercial_weights:
            self.license_name = "Custom Local Checkpoint (verify weight license)"
        self.version = Path(model_path).name if model_path else "insightface-scrfd-det_10g"
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        self._lock = threading.RLock()
        self._session: Any = None
        self._input_name: str | None = None
        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._status: str = "not_loaded"
        self._avg_latency_ms: float | None = None
        self._detail: str = (
            "Weights not loaded yet. Call POST /api/v1/models/face/load to initialize SCRFD face detector."
        )

    def _resolve_onnx_path(self) -> Path:
        if self.model_path:
            path = Path(self.model_path)
            if not path.exists():
                raise FileNotFoundError(f"Face detector ONNX checkpoint not found at '{path}'.")
            return path

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import hf_hub_download

        kwargs: dict[str, Any] = {
            "repo_id": self.model_id,
            "subfolder": "insightface/models/buffalo_l",
            "filename": "det_10g.onnx",
        }
        if self.model_revision:
            kwargs["revision"] = self.model_revision
        downloaded = hf_hub_download(**kwargs)
        return Path(downloaded)

    def load(self) -> FaceDetectorHealth:
        """Load ONNX Runtime session for SCRFD face detection only."""
        with self._lock:
            if self.is_non_commercial_weights and not self.allow_non_commercial:
                self._session = None
                self._input_name = None
                self._status = "unavailable"
                self._detail = (
                    "Blocked in non-development mode: default InsightFace buffalo_l weights are "
                    "non-commercial research only. Supply FACE_DETECTOR_MODEL_PATH with "
                    "commercially licensed weights or set ALLOW_NON_COMMERCIAL_MODELS=true after legal review."
                )
                return self.health()

            try:
                import onnxruntime as ort

                onnx_path = self._resolve_onnx_path()
                digest = verify_file_sha256(onnx_path, self.expected_sha256)
                providers, active_dev = resolve_ort_execution_providers(
                    self.requested_device, ort.get_available_providers()
                )
                sess = ort.InferenceSession(str(onnx_path), providers=providers)
                self._session = sess
                self._input_name = sess.get_inputs()[0].name
                self.active_device = active_dev
                self._status = "ready"
                self._detail = (
                    f"Loaded {onnx_path.name} on {active_dev} (sha256:{digest[:12]}; "
                    "detection-only, no recognition embeddings)."
                )
            except Exception as exc:
                self._session = None
                self._input_name = None
                self._status = "unavailable"
                self._detail = f"Failed to load SCRFD face detector: {exc}"
            return self.health()

    def is_ready(self) -> bool:
        with self._lock:
            return (
                self._status == "ready"
                and self._session is not None
                and self._input_name is not None
            )

    def health(self) -> FaceDetectorHealth:
        with self._lock:
            return FaceDetectorHealth(
                name=self.name,
                provider=self.provider,
                version=self.version,
                license_name=self.license_name,
                device=self.active_device,
                status=self._status,  # type: ignore[arg-type]
                avg_latency_ms=(
                    round(self._avg_latency_ms, 2)
                    if self._avg_latency_ms is not None
                    else None
                ),
                detail=self._detail,
            )

    def _anchor_centers(self, feat_h: int, feat_w: int, stride: int) -> np.ndarray:
        key = (feat_h, feat_w, stride)
        with self._lock:
            cached = self._center_cache.get(key)
            if cached is not None:
                return cached
        gx, gy = np.meshgrid(np.arange(feat_w), np.arange(feat_h))
        centers = np.stack([gx, gy], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape((-1, 2))
        centers = np.stack([centers] * self._NUM_ANCHORS, axis=1).reshape((-1, 2))
        with self._lock:
            self._center_cache[key] = centers
        return centers

    def decode_outputs(
        self,
        outputs: list[np.ndarray],
        det_scale: float,
        frame_w: int,
        frame_h: int,
        threshold: float,
    ) -> list[FaceDetectionBox]:
        """Decode multi-stride SCRFD tensors into sorted FaceDetectionBox objects."""
        fmc = len(self._STRIDES)
        if len(outputs) < fmc * 3:
            return []

        scores_list: list[np.ndarray] = []
        bboxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []
        in_w, in_h = self._INPUT_SIZE

        for idx, stride in enumerate(self._STRIDES):
            scores = np.asarray(outputs[idx]).reshape(-1)
            bbox_preds = np.asarray(outputs[idx + fmc]).reshape(-1, 4) * float(stride)
            kps_preds = np.asarray(outputs[idx + fmc * 2]).reshape(-1, 10) * float(stride)

            feat_h = in_h // stride
            feat_w = in_w // stride
            centers = self._anchor_centers(feat_h, feat_w, stride)

            pos = np.where(scores >= threshold)[0]
            if pos.size == 0:
                continue

            c = centers[pos]
            b = bbox_preds[pos]
            x1 = np.clip((c[:, 0] - b[:, 0]) / det_scale, 0.0, float(frame_w))
            y1 = np.clip((c[:, 1] - b[:, 1]) / det_scale, 0.0, float(frame_h))
            x2 = np.clip((c[:, 0] + b[:, 2]) / det_scale, 0.0, float(frame_w))
            y2 = np.clip((c[:, 1] + b[:, 3]) / det_scale, 0.0, float(frame_h))
            boxes = np.stack([x1, y1, x2, y2], axis=-1)

            kp = kps_preds[pos]
            decoded_kps = np.empty((pos.size, 5, 2), dtype=np.float32)
            for p_idx in range(5):
                decoded_kps[:, p_idx, 0] = np.clip(
                    (c[:, 0] + kp[:, p_idx * 2]) / det_scale, 0.0, float(frame_w)
                )
                decoded_kps[:, p_idx, 1] = np.clip(
                    (c[:, 1] + kp[:, p_idx * 2 + 1]) / det_scale, 0.0, float(frame_h)
                )

            scores_list.append(scores[pos])
            bboxes_list.append(boxes)
            kpss_list.append(decoded_kps)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list, axis=0)
        all_boxes = np.concatenate(bboxes_list, axis=0)
        all_kpss = np.concatenate(kpss_list, axis=0)
        keep = _nms_xyxy(all_boxes, all_scores, iou_thresh=self.nms_threshold)

        results: list[FaceDetectionBox] = []
        for k_idx in keep:
            bx1, by1, bx2, by2 = [round(float(v), 2) for v in all_boxes[k_idx]]
            if bx2 <= bx1 or by2 <= by1:
                continue
            pts = tuple(
                (round(float(pt[0]), 2), round(float(pt[1]), 2))
                for pt in all_kpss[k_idx]
            )
            results.append(
                FaceDetectionBox(
                    confidence=round(float(all_scores[k_idx]), 4),
                    bbox_xyxy=(bx1, by1, bx2, by2),
                    landmarks_5pt=pts,
                    model_version=self.version,
                )
            )
        return results

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[FaceDetectionBox]:
        """Detect faces in a BGR image and return normalized boxes + landmarks."""
        if not self.is_ready():
            raise FaceDetectorUnavailableError(self._detail)
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        in_w, in_h = self._INPUT_SIZE
        im_ratio = float(h) / max(float(w), 1.0)
        model_ratio = float(in_h) / float(in_w)
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = in_w
            new_h = max(1, int(new_w * im_ratio))
        det_scale = float(new_h) / max(float(h), 1.0)

        resized = cv2.resize(frame_bgr, (new_w, new_h))
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w, :] = resized
        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )

        started = time.perf_counter()
        with self._lock:
            if not self.is_ready():
                raise FaceDetectorUnavailableError(self._detail)
            assert self._session is not None and self._input_name is not None
            outputs = self._session.run(None, {self._input_name: blob})
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._avg_latency_ms = (
                elapsed_ms
                if self._avg_latency_ms is None
                else (0.8 * self._avg_latency_ms + 0.2 * elapsed_ms)
            )

        thresh = (
            confidence_threshold
            if confidence_threshold is not None
            else self.confidence_threshold
        )
        return self.decode_outputs(outputs, det_scale, w, h, thresh)
