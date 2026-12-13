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
from app.services.face_service import face_detector_manager
from app.services.storage_service import storage_manager

logger = logging.getLogger("sentinelsight.evidence")


def blur_faces_in_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Blur detected frontal faces in dashboard thumbnails (no biometric identification).

    Uses InsightFace SCRFD when loaded, falling back to OpenCV Haar cascade if present.
    """
    out = frame_bgr.copy()
    if face_detector_manager.is_ready():
        try:
            faces = face_detector_manager.detect(out)
            h_img, w_img = out.shape[:2]
            for f in faces:
                x1 = max(0, int(round(f.bbox_xyxy[0])))
                y1 = max(0, int(round(f.bbox_xyxy[1])))
                x2 = min(w_img, int(round(f.bbox_xyxy[2])))
                y2 = min(h_img, int(round(f.bbox_xyxy[3])))
                roi = out[y1:y2, x1:x2]
                if roi.size > 0:
                    k = max(15, (min(x2 - x1, y2 - y1) // 3) | 1)
                    out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
            return out, bool(faces)
        except Exception as exc:
            logger.warning("SCRFD face redaction failed: %s", exc)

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
        faces_rects = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)
        )
        for (x, y, w, h) in faces_rects:
            roi = out[y : y + h, x : x + w]
            if roi.size > 0:
                k = max(15, (min(w, h) // 3) | 1)
                out[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (k, k), 0)
        return out, True
    except Exception as exc:
        logger.warning("Face redaction Haar cascade failed: %s", exc)
        return out, False


def _read_video_frame(video_path: Path | str, frame_index: int) -> np.ndarray:
    """Decode a single frame at frame_index with fallback to frame 0."""
    with storage_manager.get_backend().local_file_path(str(video_path)) as local_path:
        cap = cv2.VideoCapture(str(local_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Unable to open video {video_path} for frame capture.")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(max(0, frame_index)))
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError("No readable frame available for evidence capture.")
            return frame
        finally:
            cap.release()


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
    video_path: Path | str,
    frame_index: int,
    event_id: UUID,
    settings: Settings,
    bbox_xyxy: tuple[float, float, float, float] | None = None,
    label: str | None = None,
) -> tuple[str, bool]:
    """Extract a snapshot JPEG from a video frame, overlay box, and blur faces if enabled."""
    backend = storage_manager.get_backend(settings)
    frame = _read_video_frame(video_path, frame_index)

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
    uri = backend.write_bytes(
        f"snapshots/event_{event_id}.jpg", buf.tobytes(), content_type="image/jpeg"
    )
    return uri, blurred_applied


def save_person_face_crop_from_video(
    video_path: Path | str,
    frame_index: int,
    event_id: UUID,
    settings: Settings,
    person_bbox_xyxy: tuple[float, float, float, float],
) -> tuple[str, dict]:
    """Extract a clear portrait crop for an alerted person using SCRFD face detection.

    Detection-only: never computes biometric embeddings or stores identity vectors.
    Falls back honestly to the person's upper-head box if SCRFD finds no face or is unloaded.
    """
    backend = storage_manager.get_backend(settings)
    frame = _read_video_frame(video_path, frame_index)
    img_h, img_w = frame.shape[:2]

    px1, py1, px2, py2 = [float(v) for v in person_bbox_xyxy]
    pw = max(16.0, px2 - px1)
    ph = max(16.0, py2 - py1)
    roi_x1 = max(0, int(round(px1 - 0.12 * pw)))
    roi_y1 = max(0, int(round(py1 - 0.10 * ph)))
    roi_x2 = min(img_w, int(round(px2 + 0.12 * pw)))
    roi_y2 = min(img_h, int(round(py2 + 0.05 * ph)))

    person_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
    meta: dict = {
        "face_crop_method": "upper_body_head_fallback",
        "face_detector_version": (
            face_detector_manager.health().version
            if face_detector_manager.is_ready()
            else "not_loaded"
        ),
        "face_confidence": None,
        "faces_detected": 0,
    }

    crop_x1 = max(0, int(round(px1)))
    crop_y1 = max(0, int(round(py1)))
    crop_x2 = min(img_w, int(round(px2)))
    crop_y2 = min(img_h, int(round(py1 + 0.45 * ph)))

    if face_detector_manager.is_ready() and person_roi.size > 0:
        try:
            faces = face_detector_manager.detect(person_roi)
            meta["faces_detected"] = len(faces)
            if faces:
                best = max(
                    faces,
                    key=lambda f: f.confidence
                    * max(1.0, (f.bbox_xyxy[2] - f.bbox_xyxy[0]) * (f.bbox_xyxy[3] - f.bbox_xyxy[1])) ** 0.25,
                )
                fx1, fy1, fx2, fy2 = best.bbox_xyxy
                fw = max(8.0, fx2 - fx1)
                fh = max(8.0, fy2 - fy1)
                crop_x1 = max(0, int(round(roi_x1 + fx1 - 0.32 * fw)))
                crop_y1 = max(0, int(round(roi_y1 + fy1 - 0.45 * fh)))
                crop_x2 = min(img_w, int(round(roi_x1 + fx2 + 0.32 * fw)))
                crop_y2 = min(img_h, int(round(roi_y1 + fy2 + 0.28 * fh)))
                meta["face_crop_method"] = "scrfd_face_detector"
                meta["face_detector_version"] = best.model_version
                meta["face_confidence"] = best.confidence
        except Exception as exc:
            logger.warning("Face detection crop failed on event %s: %s", event_id, exc)

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        crop = person_roi if person_roi.size > 0 else frame
    else:
        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

    ch, cw = crop.shape[:2]
    if min(cw, ch) > 0 and min(cw, ch) < 160:
        scale = min(4.0, 160.0 / float(min(cw, ch)))
        crop = cv2.resize(
            crop,
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )

    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("Failed to encode face crop JPEG.")
    uri = backend.write_bytes(
        f"snapshots/event_{event_id}_face.jpg", buf.tobytes(), content_type="image/jpeg"
    )
    return uri, meta


def extract_event_clip_from_video(
    video_path: Path | str,
    event_start_sec: float,
    event_end_sec: float,
    event_id: UUID,
    settings: Settings,
) -> tuple[str, float]:
    """Slice pre-event and post-event MP4 clip around the incident window."""
    backend = storage_manager.get_backend(settings)
    clip_key = f"clips/event_{event_id}_clip.mp4"
    temp_out_path = backend.resolve_local_target(clip_key)
    is_remote_backend = backend.backend_name != "local"

    with backend.local_file_path(str(video_path)) as local_video:
        cap = cv2.VideoCapture(str(local_video))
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

            writer = _open_clip_writer(temp_out_path, min(fps, 15.0), (width, height))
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
            clip_uri = backend.write_file(
                clip_key,
                temp_out_path,
                content_type="video/mp4",
                remove_source=is_remote_backend,
            )
            return clip_uri, duration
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
