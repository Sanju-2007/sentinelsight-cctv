"""Person tracking orchestration, trajectory overlay rendering, and persistence (Phase 4)."""

import asyncio
from datetime import datetime, timedelta, UTC
from uuid import UUID

import cv2
import numpy as np
from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import get_settings
from app.database.base import utc_now
from app.models import AuditLog, Detection, ModelRegistry, Track, UploadedVideo
from app.providers.detectors import DetectionBox
from app.providers.trackers import ByteTrackProvider, TrackedObject, TrackerConfig
from app.schemas.tracking import TrackResponse, VideoTrackResponse
from app.services.detection_service import (
    detection_manager,
    run_video_frames_inference,
    sync_detector_registry,
)
from app.services.video_service import get_video_or_404


def build_tracker_config() -> TrackerConfig:
    """Build TrackerConfig from application settings (cross-camera matching disabled)."""
    settings = get_settings()
    return TrackerConfig(
        track_high_thresh=settings.TRACKER_HIGH_THRESH,
        track_low_thresh=settings.TRACKER_LOW_THRESH,
        new_track_thresh=settings.TRACKER_NEW_THRESH,
        match_thresh=settings.TRACKER_MATCH_THRESH,
        track_buffer=settings.TRACKER_BUFFER_FRAMES,
        cross_camera_matching=settings.TRACKER_CROSS_CAMERA_MATCHING,
    )


def create_tracker_instance() -> ByteTrackProvider:
    """Create a fresh camera-local ByteTrack provider instance."""
    return ByteTrackProvider(config=build_tracker_config())


def draw_tracks_on_frame(
    frame_bgr: np.ndarray,
    tracks: list[TrackedObject],
    non_person_detections: list[DetectionBox] | None = None,
) -> np.ndarray:
    """Render anonymous track IDs, bounding boxes, and movement trajectories (White/Blue/Black)."""
    annotated = frame_bgr.copy()

    # Draw non-person objects in crisp Black first so person tracks stand out in Royal Blue
    if non_person_detections:
        for det in non_person_detections:
            if det.class_name == "PERSON":
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (10, 10, 10), 2)
            lbl = f"{det.class_name} {int(round(det.confidence * 100))}%"
            (tw, th), baseline = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            top = max(0, y1 - th - baseline - 5)
            cv2.rectangle(annotated, (x1, top), (x1 + tw + 8, top + th + baseline + 5), (10, 10, 10), -1)
            cv2.putText(
                annotated,
                lbl,
                (x1 + 4, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    for trk in tracks:
        box_color = (216, 78, 29)  # Royal Blue (#1D4ED8 in BGR)
        pts = [(int(round(px)), int(round(py))) for px, py in trk.trajectory]
        if len(pts) >= 2:
            poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [poly], isClosed=False, color=box_color, thickness=2)
            for px, py in pts[:-1]:
                cv2.circle(annotated, (px, py), 2, (255, 255, 255), -1)
        if pts:
            cv2.circle(annotated, pts[-1], 4, box_color, -1)

        x1, y1, x2, y2 = [int(round(v)) for v in trk.bbox_xyxy]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        suffix = " [RECOVERED]" if trk.is_recovered else ""
        label = f"{trk.local_track_label} {int(round(trk.confidence * 100))}%{suffix}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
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


async def sync_tracker_registry(db: AsyncSession) -> ModelRegistry:
    """Upsert active ByteTrack configuration into PostgreSQL model_registry."""
    tracker = create_tracker_instance()
    result = await db.execute(
        select(ModelRegistry).where(
            ModelRegistry.task_type == "tracking",
            ModelRegistry.version == tracker.version,
        )
    )
    row = result.scalar_one_or_none()
    notes = (
        "Camera-local temporary anonymous IDs (Person #101+); "
        "cross-camera matching disabled by default."
    )
    if row is None:
        row = ModelRegistry(
            name=tracker.name,
            task_type="tracking",
            provider="internal_kalman_scipy",
            version=tracker.version,
            device="cpu",
            status="ready",
            is_experimental=False,
            license_name=tracker.license_name,
            notes=notes,
        )
        db.add(row)
    else:
        row.name = tracker.name
        row.status = "ready"
        row.license_name = tracker.license_name
        row.notes = notes
    await db.commit()
    await db.refresh(row)
    return row


def _iou_xyxy(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-6)


async def track_objects_in_video(
    db: AsyncSession,
    video_id: UUID,
    sample_count: int = 12,
    confidence_threshold: float | None = None,
    actor: AuthenticatedActor | None = None,
) -> VideoTrackResponse:
    """Run detection + ByteTrack over sampled video frames and persist tracks & linked detections."""
    if not detection_manager.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Object detector is not loaded. "
                "Initialize weights via POST /api/v1/models/detector/load before running tracking."
            ),
        )

    video: UploadedVideo = await get_video_or_404(db, video_id)
    total = max(video.frame_count or 1, 1)
    count = min(max(sample_count, 2), total, 48)
    if total == 1:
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

    tracker = create_tracker_instance()
    track_accum: dict[str, dict] = {}
    frame_assignments: list[tuple[int, datetime, list[DetectionBox], dict[int, str]]] = []

    for frame_idx, offset_sec, boxes in inferred:
        frame_ts = base_ts + timedelta(seconds=offset_sec)
        tracked = tracker.update(boxes, frame_timestamp_sec=offset_sec)

        # Map each person detection index in this frame to its assigned local_track_label
        det_to_label: dict[int, str] = {}
        for trk in tracked:
            entry = track_accum.get(trk.local_track_label)
            pt = {
                "frame_index": frame_idx,
                "timestamp_sec": round(offset_sec, 3),
                "cx": trk.center_xy[0],
                "cy": trk.center_xy[1],
                "bbox": list(trk.bbox_xyxy),
            }
            if entry is None:
                track_accum[trk.local_track_label] = {
                    "first_seen_at": frame_ts,
                    "last_seen_at": frame_ts,
                    "trajectory_points": [pt],
                    "confidences": [trk.confidence],
                    "interruption_count": trk.interruption_count,
                }
            else:
                entry["last_seen_at"] = frame_ts
                entry["trajectory_points"].append(pt)
                entry["confidences"].append(trk.confidence)
                entry["interruption_count"] = max(
                    entry["interruption_count"], trk.interruption_count
                )

            best_idx = -1
            best_iou = 0.2
            for d_idx, box in enumerate(boxes):
                if box.class_name != "PERSON" or d_idx in det_to_label:
                    continue
                iou = _iou_xyxy(box.bbox_xyxy, trk.bbox_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = d_idx
            if best_idx >= 0:
                det_to_label[best_idx] = trk.local_track_label

        frame_assignments.append((frame_idx, frame_ts, boxes, det_to_label))

    # Replace prior tracks & detections for this video cleanly
    await db.execute(delete(Detection).where(Detection.video_id == video.id))
    await db.execute(delete(Track).where(Track.video_id == video.id))

    track_models: dict[str, Track] = {}
    for label, acc in track_accum.items():
        confs = acc["confidences"]
        avg_conf = round(sum(confs) / len(confs), 4) if confs else None
        trk_row = Track(
            camera_id=video.camera_id,
            video_id=video.id,
            local_track_label=label,
            first_seen_at=acc["first_seen_at"],
            last_seen_at=acc["last_seen_at"],
            trajectory_points=acc["trajectory_points"],
            confidence_avg=avg_conf,
            interruption_count=acc["interruption_count"],
            is_active=False,
        )
        db.add(trk_row)
        track_models[label] = trk_row

    await db.flush()

    det_count = 0
    for frame_idx, frame_ts, boxes, det_to_label in frame_assignments:
        for d_idx, box in enumerate(boxes):
            trk_label = det_to_label.get(d_idx)
            trk_uuid = (
                track_models[trk_label].id
                if trk_label and trk_label in track_models
                else None
            )
            db.add(
                Detection(
                    camera_id=video.camera_id,
                    video_id=video.id,
                    track_id=trk_uuid,
                    frame_index=frame_idx,
                    frame_timestamp=frame_ts,
                    class_name=box.class_name,
                    confidence=box.confidence,
                    bbox=list(box.bbox_xyxy),
                    model_version=box.model_version,
                )
            )
            det_count += 1

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="video.tracking_executed",
            resource_type="video",
            resource_id=str(video.id),
            details={
                "frames_analyzed": len(inferred),
                "tracks_created": len(track_models),
                "detections_saved": det_count,
                "tracker_version": tracker.version,
            },
        )
    )
    await db.commit()

    ordered_tracks = list(track_models.values())
    for row in ordered_tracks:
        await db.refresh(row)

    await sync_detector_registry(db)
    await sync_tracker_registry(db)

    return VideoTrackResponse(
        video_id=video.id,
        frames_analyzed=len(inferred),
        tracks_created=len(ordered_tracks),
        detections_saved=det_count,
        tracker_version=tracker.version,
        detector_version=detection_manager.health().version,
        avg_frame_latency_ms=avg_ms,
        tracks=[TrackResponse.model_validate(t) for t in ordered_tracks],
    )


async def list_tracks(
    db: AsyncSession,
    camera_id: UUID | None = None,
    video_id: UUID | None = None,
    is_active: bool | None = None,
    limit: int = 200,
) -> list[Track]:
    """Query persisted anonymous tracks from PostgreSQL."""
    stmt = select(Track).order_by(Track.first_seen_at.asc())
    if camera_id is not None:
        stmt = stmt.where(Track.camera_id == camera_id)
    if video_id is not None:
        stmt = stmt.where(Track.video_id == video_id)
    if is_active is not None:
        stmt = stmt.where(Track.is_active.is_(is_active))
    stmt = stmt.limit(min(max(limit, 1), 1000))
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def get_track_or_404(db: AsyncSession, track_id: UUID) -> Track:
    """Fetch a single track or raise 404."""
    res = await db.execute(select(Track).where(Track.id == track_id))
    trk = res.scalar_one_or_none()
    if trk is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Track {track_id} not found.",
        )
    return trk
