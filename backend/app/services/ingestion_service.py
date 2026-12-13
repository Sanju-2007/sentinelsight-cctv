"""Bounded CCTV video ingestion service with FPS sampling and stream reconnection (Phase 2)."""

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, UTC
import logging
import threading
import time
from uuid import UUID

import cv2

from app.core.config import get_settings
from app.core.security import mask_stream_url
from app.providers.detectors import DetectionBox
from app.providers.trackers import TrackedObject
from app.schemas.camera import (
    CameraConnectionTestResponse,
    CameraIngestionStatusResponse,
)
from app.services.detection_service import detection_manager, draw_detections_on_frame
from app.services.storage_service import is_remote_uri, storage_manager
from app.services.tracking_service import create_tracker_instance, draw_tracks_on_frame


@contextmanager
def _resolve_capture_source(source: str) -> Iterator[str]:
    """Yield a cv2.VideoCapture-compatible source string (materializing s3:// objects)."""
    if is_remote_uri(source):
        with storage_manager.get_backend().local_file_path(source) as local_path:
            yield str(local_path)
    else:
        yield source

logger = logging.getLogger("sentinelsight.ingestion")


@dataclass(frozen=True)
class IngestedFrame:
    """Single decoded frame stored in a camera's bounded ring buffer."""

    sequence: int
    captured_at_utc: datetime
    source_pts_seconds: float
    width: int
    height: int
    jpeg_bytes: bytes
    detections: tuple[DetectionBox, ...] = ()
    tracks: tuple[TrackedObject, ...] = ()


def _sanitize_error(message: str, raw_source: str | None = None) -> str:
    """Strip any embedded credentials from error text."""
    cleaned = message
    if raw_source:
        masked = mask_stream_url(raw_source) or ""
        cleaned = cleaned.replace(raw_source, masked)
    return cleaned[:300]


def probe_camera_source(
    camera_id: UUID,
    camera_code: str,
    source: str | None,
) -> CameraConnectionTestResponse:
    """Probe an RTSP URL or local video source synchronously (run in worker thread)."""
    if not source:
        return CameraConnectionTestResponse(
            camera_id=camera_id,
            camera_code=camera_code,
            reachable=False,
            status="disconnected",
            detail="No stream URL or attached video path configured for this camera.",
        )

    started = time.perf_counter()
    try:
        with _resolve_capture_source(source) as capture_src:
            cap = cv2.VideoCapture(capture_src)
            if not cap.isOpened():
                cap.release()
                return CameraConnectionTestResponse(
                    camera_id=camera_id,
                    camera_code=camera_code,
                    reachable=False,
                    status="error",
                    detail=_sanitize_error(
                        f"Failed to open stream source {mask_stream_url(source)}.", source
                    ),
                )

            try:
                ret, frame = cap.read()
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                if not ret or frame is None:
                    return CameraConnectionTestResponse(
                        camera_id=camera_id,
                        camera_code=camera_code,
                        reachable=False,
                        status="error",
                        latency_ms=elapsed_ms,
                        detail="Stream opened, but failed to decode an initial frame.",
                    )

                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
                fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                fps = round(fps_raw, 2) if fps_raw > 0 else None

                return CameraConnectionTestResponse(
                    camera_id=camera_id,
                    camera_code=camera_code,
                    reachable=True,
                    status="connected",
                    latency_ms=elapsed_ms,
                    resolution_width=width,
                    resolution_height=height,
                    fps=fps,
                    detail=f"Stream reachable ({width}x{height}).",
                )
            finally:
                cap.release()
    except Exception as exc:
        return CameraConnectionTestResponse(
            camera_id=camera_id,
            camera_code=camera_code,
            reachable=False,
            status="error",
            detail=_sanitize_error(f"Failed to probe source: {exc}", source),
        )


class CameraIngestionWorker:
    """Background frame-grabbing worker with bounded queue and exponential backoff."""

    def __init__(
        self,
        camera_id: UUID,
        camera_code: str,
        source: str,
        fps_target: int,
        queue_capacity: int,
        max_reconnect_delay_sec: int,
        loop_video: bool = True,
        is_file_source: bool = False,
        detect_objects: bool = False,
        track_people: bool = False,
    ) -> None:
        self.camera_id = camera_id
        self.camera_code = camera_code
        self.source = source
        self.fps_target = max(1, min(fps_target, 30))
        self.queue_capacity = max(2, queue_capacity)
        self.max_reconnect_delay_sec = max(1, max_reconnect_delay_sec)
        self.loop_video = loop_video
        self.is_file_source = is_file_source
        self.detect_objects = detect_objects or track_people
        self.track_people = track_people
        self._tracker = create_tracker_instance() if track_people else None

        self.frames: deque[IngestedFrame] = deque(maxlen=self.queue_capacity)
        self._stop_event = threading.Event()
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None

        self.status: str = "connecting"
        self.frames_ingested: int = 0
        self.frames_dropped: int = 0
        self.reconnect_attempts: int = 0
        self.actual_fps: float = 0.0
        self.last_detections_count: int = 0
        self.active_tracks_count: int = 0
        self.last_frame_at_utc: datetime | None = None
        self.last_error: str | None = None
        self._fps_window_start = time.monotonic()
        self._fps_window_count = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"ingest-{self.camera_code}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self.status = "disconnected"

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def latest_frame(self) -> IngestedFrame | None:
        with self._condition:
            return self.frames[-1] if self.frames else None

    def wait_for_next_frame(self, last_seq: int, timeout: float = 2.0) -> IngestedFrame | None:
        """Block up to timeout seconds until a frame newer than last_seq arrives."""
        with self._condition:
            deadline = time.monotonic() + timeout
            while not self._stop_event.is_set():
                if self.frames and self.frames[-1].sequence > last_seq:
                    return self.frames[-1]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=remaining)
            return None

    def snapshot_status(self) -> CameraIngestionStatusResponse:
        with self._condition:
            queue_depth = len(self.frames)
        return CameraIngestionStatusResponse(
            camera_id=self.camera_id,
            camera_code=self.camera_code,
            is_running=self.is_running,
            status=self.status,
            detect_objects=self.detect_objects,
            track_people=self.track_people,
            last_detections_count=self.last_detections_count,
            active_tracks_count=self.active_tracks_count,
            frames_ingested=self.frames_ingested,
            frames_dropped=self.frames_dropped,
            queue_depth=queue_depth,
            queue_capacity=self.queue_capacity,
            reconnect_attempts=self.reconnect_attempts,
            actual_fps=round(self.actual_fps, 2),
            last_frame_at_utc=self.last_frame_at_utc,
            last_error=self.last_error,
        )

    def _run(self) -> None:
        sample_interval = 1.0 / float(self.fps_target)
        backoff_attempt = 0

        while not self._stop_event.is_set():
            try:
                with _resolve_capture_source(self.source) as capture_src:
                    cap = cv2.VideoCapture(capture_src)
            except Exception as exc:
                backoff_attempt += 1
                self.reconnect_attempts += 1
                self.status = "reconnecting"
                self.last_error = _sanitize_error(
                    f"Stream unavailable ({exc}). Retrying...",
                    self.source,
                )
                delay = min(2 ** min(backoff_attempt - 1, 4), self.max_reconnect_delay_sec)
                self._stop_event.wait(timeout=delay)
                continue
            if not cap.isOpened():
                cap.release()
                backoff_attempt += 1
                self.reconnect_attempts += 1
                self.status = "reconnecting"
                self.last_error = _sanitize_error(
                    f"Stream unavailable ({mask_stream_url(self.source)}). Retrying...",
                    self.source,
                )
                delay = min(2 ** min(backoff_attempt - 1, 4), self.max_reconnect_delay_sec)
                self._stop_event.wait(timeout=delay)
                continue

            backoff_attempt = 0
            self.status = "connected"
            self.last_error = None
            last_emit_time = 0.0
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_pace = (1.0 / source_fps) if (self.is_file_source and source_fps > 0) else 0.0

            try:
                while not self._stop_event.is_set():
                    loop_started = time.monotonic()
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        if self.is_file_source and self.loop_video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, frame = cap.read()
                        if not ret or frame is None:
                            if self.is_file_source and not self.loop_video:
                                self.status = "disconnected"
                                self._stop_event.set()
                                break
                            self.reconnect_attempts += 1
                            self.status = "reconnecting"
                            self.last_error = "Stream read interrupted; attempting reconnection."
                            break

                    now_mono = time.monotonic()
                    if now_mono - last_emit_time < sample_interval:
                        self.frames_dropped += 1
                    else:
                        detected_boxes: list[DetectionBox] = []
                        tracked_people: list[TrackedObject] = []
                        render_frame = frame
                        if self.detect_objects and detection_manager.is_ready():
                            try:
                                detected_boxes = detection_manager.detect(frame)
                                if self.track_people and self._tracker is not None:
                                    pts_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
                                    tracked_people = self._tracker.update(
                                        detected_boxes, frame_timestamp_sec=pts_sec
                                    )
                                    render_frame = draw_tracks_on_frame(
                                        frame, tracked_people, detected_boxes
                                    )
                                elif detected_boxes:
                                    render_frame = draw_detections_on_frame(
                                        frame, detected_boxes
                                    )
                            except Exception as exc:
                                logger.warning(
                                    "Detection/tracking failed on camera %s frame: %s",
                                    self.camera_code,
                                    exc,
                                )
                                detected_boxes = []
                                tracked_people = []
                        self.last_detections_count = len(detected_boxes)
                        self.active_tracks_count = len(tracked_people)

                        ok_enc, buf = cv2.imencode(
                            ".jpg", render_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                        )
                        if ok_enc:
                            last_emit_time = now_mono
                            self.frames_ingested += 1
                            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                            now_utc = datetime.now(UTC)
                            self.last_frame_at_utc = now_utc

                            self._fps_window_count += 1
                            elapsed_win = now_mono - self._fps_window_start
                            if elapsed_win >= 1.0:
                                self.actual_fps = self._fps_window_count / elapsed_win
                                self._fps_window_start = now_mono
                                self._fps_window_count = 0

                            ingested = IngestedFrame(
                                sequence=self.frames_ingested,
                                captured_at_utc=now_utc,
                                source_pts_seconds=round(pts_ms / 1000.0, 3),
                                width=frame.shape[1],
                                height=frame.shape[0],
                                jpeg_bytes=buf.tobytes(),
                                detections=tuple(detected_boxes),
                                tracks=tuple(tracked_people),
                            )
                            with self._condition:
                                if len(self.frames) == self.queue_capacity:
                                    self.frames_dropped += 1
                                self.frames.append(ingested)
                                self._condition.notify_all()

                    if frame_pace > 0:
                        sleep_for = frame_pace - (time.monotonic() - loop_started)
                        if sleep_for > 0:
                            self._stop_event.wait(timeout=sleep_for)
            finally:
                cap.release()

            if not self._stop_event.is_set():
                backoff_attempt += 1
                delay = min(2 ** min(backoff_attempt - 1, 4), self.max_reconnect_delay_sec)
                self._stop_event.wait(timeout=delay)


class CameraIngestionManager:
    """Thread-safe registry of active camera ingestion workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._workers: dict[UUID, CameraIngestionWorker] = {}

    def start_camera(
        self,
        camera_id: UUID,
        camera_code: str,
        source: str,
        fps_target: int,
        loop_video: bool = True,
        is_file_source: bool = False,
        detect_objects: bool = False,
        track_people: bool = False,
    ) -> CameraIngestionStatusResponse:
        settings = get_settings()
        with self._lock:
            existing = self._workers.pop(camera_id, None)
            if existing is not None:
                existing.stop()

            worker = CameraIngestionWorker(
                camera_id=camera_id,
                camera_code=camera_code,
                source=source,
                fps_target=fps_target,
                queue_capacity=settings.FRAME_QUEUE_MAX_SIZE,
                max_reconnect_delay_sec=settings.RTSP_RECONNECT_MAX_DELAY_SEC,
                loop_video=loop_video,
                is_file_source=is_file_source,
                detect_objects=detect_objects,
                track_people=track_people,
            )
            self._workers[camera_id] = worker
            worker.start()
            return worker.snapshot_status()

    def stop_camera(self, camera_id: UUID, camera_code: str) -> CameraIngestionStatusResponse:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker is not None:
            worker.stop()
            return worker.snapshot_status()
        settings = get_settings()
        return CameraIngestionStatusResponse(
            camera_id=camera_id,
            camera_code=camera_code,
            is_running=False,
            status="disconnected",
            frames_ingested=0,
            frames_dropped=0,
            queue_depth=0,
            queue_capacity=settings.FRAME_QUEUE_MAX_SIZE,
            reconnect_attempts=0,
            actual_fps=0.0,
        )

    def get_worker(self, camera_id: UUID) -> CameraIngestionWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def get_status(self, camera_id: UUID, camera_code: str, db_status: str) -> CameraIngestionStatusResponse:
        worker = self.get_worker(camera_id)
        if worker is not None:
            return worker.snapshot_status()
        settings = get_settings()
        return CameraIngestionStatusResponse(
            camera_id=camera_id,
            camera_code=camera_code,
            is_running=False,
            status=db_status,
            frames_ingested=0,
            frames_dropped=0,
            queue_depth=0,
            queue_capacity=settings.FRAME_QUEUE_MAX_SIZE,
            reconnect_attempts=0,
            actual_fps=0.0,
        )

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for w in self._workers.values() if w.is_running)

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.stop()


ingestion_manager = CameraIngestionManager()
