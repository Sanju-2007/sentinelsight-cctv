"""Object detection orchestration, bounding-box rendering, and DB persistence (Phase 3)."""

import asyncio
from datetime import timedelta, UTC
from pathlib import Path
import time
from uuid import UUID

import cv2
import numpy as np
from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import get_settings
from app.database.base import utc_now
from app.models import AuditLog, Detection, ModelRegistry, UploadedVideo
from app.providers.detectors import (
    DetectionBox,
    DetectorHealth,
    ObjectDetectorProvider,
    RTDetrV2Detector,
)
from app.schemas.detection import DetectionRecordResponse, VideoDetectResponse
from app.services.storage_service import storage_manager
from app.services.video_service import get_video_or_404


def draw_detections_on_frame(
    frame_bgr: np.ndarray, detections: list[DetectionBox]
) -> np.ndarray:
    """Render White/Blue/Black bounding boxes and confidence labels onto a frame."""
    annotated = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        is_person = det.class_name == "PERSON"
        # BGR colors: Royal Blue (#1D4ED8 -> 216,78,29) for people, Deep Black (#0A0A0A) for objects
        box_color = (216, 78, 29) if is_person else (10, 10, 10)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        label = f"{det.class_name} {int(round(det.confidence * 100))}%"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        tag_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(
            annotated, (x1, tag_top), (x1 + tw + 8, tag_top + th + baseline + 6), box_color, -1
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, tag_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


class DetectionManager:
    """Manages the active pluggable ObjectDetectorProvider."""

    def __init__(self) -> None:
        settings = get_settings()
        self._provider: ObjectDetectorProvider = RTDetrV2Detector(
            model_id=settings.DETECTOR_MODEL_ID,
            device=settings.COMPUTE_DEVICE,
            confidence_threshold=settings.DETECTOR_CONFIDENCE_THRESHOLD,
            custom_classes_path=settings.DETECTOR_CUSTOM_CLASSES_PATH,
            model_revision=settings.DETECTOR_MODEL_REVISION,
        )

    def set_provider(self, provider: ObjectDetectorProvider) -> None:
        """Swap active detector provider (for runtime configuration or testing)."""
        self._provider = provider

    def get_provider(self) -> ObjectDetectorProvider:
        return self._provider

    def health(self) -> DetectorHealth:
        return self._provider.health()

    def is_ready(self) -> bool:
        return self._provider.is_ready()

    def load(self) -> DetectorHealth:
        return self._provider.load()

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        return self._provider.detect(frame_bgr, confidence_threshold=confidence_threshold)


detection_manager = DetectionManager()


async def sync_detector_registry(db: AsyncSession) -> ModelRegistry:
    """Upsert active detector status and latency into PostgreSQL model_registry."""
    h = detection_manager.health()
    result = await db.execute(
        select(ModelRegistry).where(
            ModelRegistry.task_type == "detection",
            ModelRegistry.version == h.version,
        )
    )
    row = result.scalar_one_or_none()
    if row is None:
        row = ModelRegistry(
            name=h.name,
            task_type="detection",
            provider=h.provider,
            version=h.version,
            device=h.device,
            status=h.status,
            is_experimental=False,
            license_name=h.license_name,
            avg_latency_ms=h.avg_latency_ms,
            notes=h.detail,
        )
        db.add(row)
    else:
        row.name = h.name
        row.provider = h.provider
        row.device = h.device
        row.status = h.status
        row.license_name = h.license_name
        row.avg_latency_ms = h.avg_latency_ms
        row.notes = h.detail
    await db.commit()
    await db.refresh(row)
    return row


def run_video_frames_inference(
    video_path: Path | str,
    indices: list[int],
    confidence_threshold: float | None,
) -> tuple[list[tuple[int, float, list[DetectionBox]]], float]:
    """Synchronously decode sampled frames and run detector inference in a worker thread."""
    with storage_manager.get_backend().local_file_path(str(video_path)) as local_path:
        cap = cv2.VideoCapture(str(local_path))
        if not cap.isOpened():
            cap.release()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to open video file for object detection.",
            )

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        results: list[tuple[int, float, list[DetectionBox]]] = []
        started_all = time.perf_counter()

        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue
                ts_sec = (idx / fps) if fps > 0 else 0.0
                boxes = detection_manager.detect(
                    frame, confidence_threshold=confidence_threshold
                )
                results.append((idx, ts_sec, boxes))
        finally:
            cap.release()

        avg_ms = (
            round(((time.perf_counter() - started_all) * 1000.0) / max(len(results), 1), 2)
        )
        return results, avg_ms


async def detect_objects_in_video(
    db: AsyncSession,
    video_id: UUID,
    sample_count: int = 8,
    confidence_threshold: float | None = None,
    actor: AuthenticatedActor | None = None,
) -> VideoDetectResponse:
    """Run real object detection across sampled frames of an uploaded video and persist rows."""
    if not detection_manager.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Object detector is not loaded. "
                "Initialize weights via POST /api/v1/models/detector/load before running detection."
            ),
        )

    video: UploadedVideo = await get_video_or_404(db, video_id)
    total = max(video.frame_count or 1, 1)
    count = min(max(sample_count, 1), total, 24)
    if count == 1 or total == 1:
        indices = [0]
    else:
        step = (total - 1) / (count - 1)
        indices = sorted({round(i * step) for i in range(count)})

    inferred, avg_ms = await asyncio.to_thread(
        run_video_frames_inference,
        video.storage_path,
        indices,
        confidence_threshold,
    )

    base_ts = video.recorded_at or video.uploaded_at or utc_now()
    if base_ts.tzinfo is None:
        base_ts = base_ts.replace(tzinfo=UTC)

    await db.execute(delete(Detection).where(Detection.video_id == video.id))

    saved_rows: list[Detection] = []
    for frame_idx, offset_sec, boxes in inferred:
        frame_ts = base_ts + timedelta(seconds=offset_sec)
        for box in boxes:
            row = Detection(
                camera_id=video.camera_id,
                video_id=video.id,
                frame_index=frame_idx,
                frame_timestamp=frame_ts,
                class_name=box.class_name,
                confidence=box.confidence,
                bbox=list(box.bbox_xyxy),
                model_version=box.model_version,
            )
            db.add(row)
            saved_rows.append(row)

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="video.detection_executed",
            resource_type="video",
            resource_id=str(video.id),
            details={
                "frames_analyzed": len(inferred),
                "detections_saved": len(saved_rows),
                "model_version": detection_manager.health().version,
            },
        )
    )
    await db.commit()
    for row in saved_rows:
        await db.refresh(row)

    await sync_detector_registry(db)

    return VideoDetectResponse(
        video_id=video.id,
        frames_analyzed=len(inferred),
        detections_saved=len(saved_rows),
        model_version=detection_manager.health().version,
        avg_frame_latency_ms=avg_ms,
        detections=[DetectionRecordResponse.model_validate(r) for r in saved_rows],
    )


async def list_detections(
    db: AsyncSession,
    camera_id: UUID | None = None,
    video_id: UUID | None = None,
    class_name: str | None = None,
    min_confidence: float | None = None,
    frame_index: int | None = None,
    limit: int = 200,
) -> list[Detection]:
    """Query persisted detections from PostgreSQL."""
    stmt = select(Detection).order_by(Detection.frame_timestamp.asc())
    if camera_id is not None:
        stmt = stmt.where(Detection.camera_id == camera_id)
    if video_id is not None:
        stmt = stmt.where(Detection.video_id == video_id)
    if class_name is not None:
        stmt = stmt.where(Detection.class_name == class_name.upper())
    if min_confidence is not None:
        stmt = stmt.where(Detection.confidence >= min_confidence)
    if frame_index is not None:
        stmt = stmt.where(Detection.frame_index == frame_index)
    stmt = stmt.limit(min(max(limit, 1), 1000))
    res = await db.execute(stmt)
    return list(res.scalars().all())
