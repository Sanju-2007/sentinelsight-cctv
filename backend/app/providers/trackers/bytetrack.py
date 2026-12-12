"""ByteTrack camera-local person tracker with Kalman motion prediction and occlusion handling."""

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.providers.detectors.base import DetectionBox
from app.providers.trackers.base import TrackedObject, TrackerConfig


def _xyxy_to_cxcyah(bbox: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + w * 0.5
    cy = y1 + h * 0.5
    aspect = w / h
    return np.array([cx, cy, aspect, h], dtype=np.float64)


def _cxcyah_to_xyxy(state: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, aspect, h = state[:4]
    h = max(2.0, float(h))
    w = max(2.0, float(aspect) * h)
    return (
        round(float(cx - w * 0.5), 2),
        round(float(cy - h * 0.5), 2),
        round(float(cx + w * 0.5), 2),
        round(float(cy + h * 0.5), 2),
    )


def _compute_iou_matrix(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(1e-6, (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))
    area_b = np.maximum(1e-6, (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


class _KalmanTrack:
    """Internal constant-velocity 8D Kalman track state."""

    def __init__(
        self,
        track_number: int,
        class_name: str,
        bbox_xyxy: tuple[float, float, float, float],
        confidence: float,
        max_history: int = 64,
    ) -> None:
        self.track_number = track_number
        self.local_track_label = f"Person #{track_number}"
        self.class_name = class_name
        self.confidence = confidence

        # 8-state: [cx, cy, a, h, vx, vy, va, vh]
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = _xyxy_to_cxcyah(bbox_xyxy)
        self.cov = np.diag([10.0, 10.0, 1.0, 10.0, 25.0, 25.0, 1.0, 25.0])

        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)
        self._Q = np.diag([1.0, 1.0, 0.05, 1.0, 4.0, 4.0, 0.05, 4.0])
        self._R = np.diag([4.0, 4.0, 0.1, 4.0])

        self.time_since_update = 0
        self.hits = 1
        self.interruption_count = 0
        self.is_recovered = False
        self.trajectory: deque[tuple[float, float]] = deque(maxlen=max_history)
        self.trajectory.append((round(float(self.mean[0]), 2), round(float(self.mean[1]), 2)))

    def predict(self) -> tuple[float, float, float, float]:
        if self.time_since_update > 0:
            # Dampen velocity slightly during occlusion so predictions don't drift off-screen
            self.mean[4:8] *= 0.85
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + self._Q
        return _cxcyah_to_xyxy(self.mean)

    def current_bbox(self) -> tuple[float, float, float, float]:
        return _cxcyah_to_xyxy(self.mean)

    def update(self, bbox_xyxy: tuple[float, float, float, float], confidence: float) -> None:
        was_lost = self.time_since_update > 0
        z = _xyxy_to_cxcyah(bbox_xyxy)
        y = z - (self._H @ self.mean)
        S = self._H @ self.cov @ self._H.T + self._R
        K = self.cov @ self._H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ y
        self.cov = (np.eye(8) - K @ self._H) @ self.cov

        self.confidence = confidence
        self.hits += 1
        if was_lost:
            self.interruption_count += 1
            self.is_recovered = True
        else:
            self.is_recovered = False
        self.time_since_update = 0
        self.trajectory.append((round(float(self.mean[0]), 2), round(float(self.mean[1]), 2)))


class ByteTrackProvider:
    """Two-stage ByteTrack tracker assigning camera-local temporary IDs (Person #101+)."""

    name = "ByteTrack"
    version = "bytetrack-kalman-1.0"
    license_name = "MIT"

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._next_number = self.config.starting_track_number
        self._tracks: list[_KalmanTrack] = []

    def reset(self) -> None:
        self._next_number = self.config.starting_track_number
        self._tracks.clear()

    def _associate(
        self,
        tracks: list[_KalmanTrack],
        detections: list[DetectionBox],
        iou_threshold: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        track_boxes = [t.current_bbox() for t in tracks]
        det_boxes = [d.bbox_xyxy for d in detections]
        iou_matrix = _compute_iou_matrix(track_boxes, det_boxes)
        cost_matrix = 1.0 - iou_matrix

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            if iou_matrix[r, c] >= iou_threshold:
                matches.append((r, c))
                matched_t.add(r)
                matched_d.add(c)

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(detections)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(
        self, detections: list[DetectionBox], frame_timestamp_sec: float = 0.0
    ) -> list[TrackedObject]:
        """Update tracker state for one frame and return currently matched active tracks."""
        del frame_timestamp_sec  # interface compatibility for time-aware trackers

        target_set = {c.upper() for c in self.config.target_classes}
        relevant = [
            d
            for d in detections
            if not target_set or d.class_name.upper() in target_set
        ]

        # Predict all existing tracks forward
        for track in self._tracks:
            track.predict()

        high_dets = [d for d in relevant if d.confidence >= self.config.track_high_thresh]
        low_dets = [
            d
            for d in relevant
            if self.config.track_low_thresh <= d.confidence < self.config.track_high_thresh
        ]

        # Stage 1: Associate existing tracks with high-confidence detections
        matches_1, unmatched_track_idx, unmatched_high_idx = self._associate(
            self._tracks, high_dets, self.config.match_thresh
        )
        matched_this_frame: list[_KalmanTrack] = []
        for t_idx, d_idx in matches_1:
            trk = self._tracks[t_idx]
            det = high_dets[d_idx]
            trk.update(det.bbox_xyxy, det.confidence)
            matched_this_frame.append(trk)

        # Stage 2: Associate remaining tracks with low-confidence detections (occlusion recovery)
        rem_tracks = [self._tracks[i] for i in unmatched_track_idx]
        matches_2, unmatched_rem_idx, _ = self._associate(
            rem_tracks, low_dets, max(0.15, self.config.match_thresh - 0.05)
        )
        for r_idx, d_idx in matches_2:
            trk = rem_tracks[r_idx]
            det = low_dets[d_idx]
            trk.update(det.bbox_xyxy, det.confidence)
            matched_this_frame.append(trk)

        # Increment missed counter for unmatched tracks and prune expired ones
        still_alive: list[_KalmanTrack] = list(matched_this_frame)
        for r_idx in unmatched_rem_idx:
            trk = rem_tracks[r_idx]
            trk.time_since_update += 1
            trk.is_recovered = False
            if trk.time_since_update <= self.config.track_buffer:
                still_alive.append(trk)

        # Initialize new tracks for unmatched high-confidence detections
        for d_idx in unmatched_high_idx:
            det = high_dets[d_idx]
            if det.confidence < self.config.new_track_thresh:
                continue
            new_trk = _KalmanTrack(
                track_number=self._next_number,
                class_name=det.class_name,
                bbox_xyxy=det.bbox_xyxy,
                confidence=det.confidence,
            )
            self._next_number += 1
            still_alive.append(new_trk)
            matched_this_frame.append(new_trk)

        self._tracks = still_alive

        return [
            TrackedObject(
                track_number=t.track_number,
                local_track_label=t.local_track_label,
                class_name=t.class_name,
                confidence=round(float(t.confidence), 4),
                bbox_xyxy=t.current_bbox(),
                center_xy=t.trajectory[-1],
                trajectory=tuple(t.trajectory),
                interruption_count=t.interruption_count,
                is_recovered=t.is_recovered,
            )
            for t in sorted(matched_this_frame, key=lambda item: item.track_number)
        ]
