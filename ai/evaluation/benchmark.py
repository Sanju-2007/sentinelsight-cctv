"""Benchmarking utility comparing detector and tracker latency/throughput (Phase 9)."""

from dataclasses import asdict, dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from app.providers.detectors.base import ObjectDetectorProvider
from app.providers.trackers.base import ObjectTrackerProvider


@dataclass(frozen=True)
class BenchmarkReport:
    """Measured throughput and latency across recorded or synthetic test frames."""

    detector_name: str
    detector_version: str
    tracker_name: str
    tracker_version: str
    device: str
    frames_evaluated: int
    total_detections: int
    tracks_assigned: int
    avg_detector_latency_ms: float
    avg_tracker_latency_ms: float
    end_to_end_fps: float
    source_type: str

    def to_dict(self) -> dict:
        return asdict(self)


def run_pipeline_benchmark(
    detector: ObjectDetectorProvider,
    tracker: ObjectTrackerProvider,
    video_path: Path | None = None,
    max_frames: int = 12,
) -> BenchmarkReport:
    """Measure real detector + tracker inference timings on video frames or synthetic frames."""
    frames: list[np.ndarray] = []
    source_type = "synthetic_benchmark_frames"

    if video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            source_type = f"recorded_video:{video_path.name}"
            try:
                while len(frames) < max_frames:
                    ret, bgr = cap.read()
                    if not ret or bgr is None:
                        break
                    frames.append(bgr)
            finally:
                cap.release()

    if not frames:
        for idx in range(max_frames):
            canvas = np.full((360, 640, 3), 255, dtype=np.uint8)
            cv2.rectangle(canvas, (60 + idx * 12, 80), (140 + idx * 12, 280), (216, 78, 29), -1)
            frames.append(canvas)

    tracker.reset()
    det_times_ms: list[float] = []
    trk_times_ms: list[float] = []
    total_dets = 0
    seen_labels: set[str] = set()

    overall_start = time.perf_counter()
    for idx, frame in enumerate(frames):
        t0 = time.perf_counter()
        boxes = detector.detect(frame)
        det_times_ms.append((time.perf_counter() - t0) * 1000.0)
        total_dets += len(boxes)

        t1 = time.perf_counter()
        tracked = tracker.update(boxes, frame_timestamp_sec=float(idx) * 0.2)
        trk_times_ms.append((time.perf_counter() - t1) * 1000.0)
        for trk in tracked:
            seen_labels.add(trk.local_track_label)

    total_sec = max(time.perf_counter() - overall_start, 1e-6)
    h = detector.health()
    return BenchmarkReport(
        detector_name=h.name,
        detector_version=h.version,
        tracker_name=tracker.name,
        tracker_version=tracker.version,
        device=h.device,
        frames_evaluated=len(frames),
        total_detections=total_dets,
        tracks_assigned=len(seen_labels),
        avg_detector_latency_ms=round(sum(det_times_ms) / len(det_times_ms), 2),
        avg_tracker_latency_ms=round(sum(trk_times_ms) / len(trk_times_ms), 2),
        end_to_end_fps=round(len(frames) / total_sec, 2),
        source_type=source_type,
    )
