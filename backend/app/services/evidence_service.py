"""Evidence capture: face-blurred snapshots, pre/post video clips, and retention cleanup (Phase 6)."""

from datetime import datetime, timedelta, UTC
import logging
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import Settings
from app.models import AuditLog, EvidenceAsset
from app.services.storage_service import storage_manager
from app.services.video_service import resolve_storage_dir

logger = logging.getLogger("sentinelsight.evidence")


def blur_faces_in_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Blur detected frontal faces in dashboard thumbnails (no biometric identification).

    Uses OpenCV's local Haar cascade solely for privacy redaction.
    """
    out = frame_bgr.copy()
    try:
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        if not haar_dir:
            return out, False
        cascade_path = Path(haar_dir) / "haarcascade_frontalface_default.xml"
        if not cascade_path.exists():
            return out, False
        cascade_cls = cv2.CascadeClassifier  # type: ignore[attr-defined]
        detector = cascade_cls(str(cascade_path))
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
        for (x, y, w, h) in faces:
            roi = out[y : y + h, x : x + w]
            if roi.size > 0:
                k = max(15, (min(w, h) // 3) | 1)
                out[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (k, k), 0)
        return out, True
    except Exception as exc:
        logger.warning("Face redaction Haar cascade failed: %s", exc)
        return out, False


def _open_clip_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open H.264 (avc1) VideoWriter with mp4v fallback."""
    fourcc_fn = cv2.VideoWriter_fourcc  # type: ignore[attr-defined]
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), fourcc_fn(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("OpenCV failed to initialize VideoWriter for evidence clip.")


def save_event_snapshot_from_video(
    video_path: Path,
    frame_index: int,
    event_id: UUID,
    settings: Settings,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
    label: str | None = None,
) -> tuple[Path, bool]:
    """Extract a snapshot JPEG from a video frame, overlay box, and blur faces if enabled."""
    snapshot_dir = resolve_storage_dir(settings.SNAPSHOT_DIR)
    out_path = snapshot_dir / f"event_{event_id}.jpg"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video {video_path} for snapshot.")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(max(0, frame_index)))
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError("No readable frame available for event snapshot.")

        blurred_applied = False
        if settings.FACE_BLUR_THUMBNAILS:
            frame, blurred_applied = blur_faces_in_frame(frame)

        if bbox_xyxy is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (216, 78, 29), 2)
            if label:
                cv2.putText(
                    frame,
                    label,
                    (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (216, 78, 29),
                    2,
                    cv2.LINE_AA,
                )

        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("Failed to encode snapshot JPEG.")
        out_path.write_bytes(buf.tobytes())
        return out_path, blurred_applied
    finally:
        cap.release()


def extract_event_clip_from_video(
    video_path: Path,
    event_start_sec: float,
    event_end_sec: float,
    event_id: UUID,
    settings: Settings,
) -> tuple[Path, float]:
    """Slice pre-event and post-event MP4 clip around the incident window."""
    clip_dir = resolve_storage_dir(settings.CLIP_DIR)
    out_path = clip_dir / f"event_{event_id}_clip.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video {video_path} for clip extraction.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 5.0)
        if fps <= 0:
            fps = 5.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        clip_start_sec = max(0.0, event_start_sec - settings.PRE_EVENT_SECONDS)
        clip_end_sec = event_end_sec + settings.POST_EVENT_SECONDS

        start_idx = max(0, int(clip_start_sec * fps))
        end_idx = min(max(total_frames - 1, 0), max(start_idx, int(clip_end_sec * fps)))

        writer = _open_clip_writer(out_path, min(fps, 15.0), (width, height))
        written = 0
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_idx))
            for _ in range(start_idx, end_idx + 1):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
                written += 1
        finally:
            writer.release()

        duration = round(written / min(fps, 15.0), 2)
        return out_path, duration
    finally:
        cap.release()


def compute_retention_deadline(settings: Settings) -> datetime:
    """Compute UTC expiration timestamp from EVIDENCE_RETENTION_DAYS."""
    return datetime.now(UTC) + timedelta(days=settings.EVIDENCE_RETENTION_DAYS)


async def purge_expired_evidence(
    db: AsyncSession, actor: AuthenticatedActor | None = None
) -> int:
    """Delete expired evidence asset files and database records."""
    now = datetime.now(UTC)
    res = await db.execute(
        select(EvidenceAsset).where(
            EvidenceAsset.retention_until.is_not(None),
            EvidenceAsset.retention_until < now,
        )
    )
    expired = list(res.scalars().all())
    backend = storage_manager.get_backend()
    for asset in expired:
        backend.delete_object(asset.storage_uri)
        await db.delete(asset)

    if expired:
        db.add(
            AuditLog(
                **audit_actor_fields(actor),
                action="evidence.retention_purged",
                resource_type="evidence_asset",
                details={"purged_count": len(expired)},
            )
        )
        await db.commit()
    return len(expired)
