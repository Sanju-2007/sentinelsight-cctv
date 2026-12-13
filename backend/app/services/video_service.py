"""Video upload, OpenCV decoding, metadata extraction, and frame sampling (Phase 2)."""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import uuid

import cv2
from fastapi import HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import Settings
from app.models import AuditLog, Camera, Event, EvidenceAsset, UploadedVideo
from app.schemas.video import ExtractedFrameInfo, VideoFramesResponse, VideoResponse
from app.services.storage_service import storage_manager

CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB


@dataclass(frozen=True)
class VideoProbeResult:
    """Decoded video properties extracted via OpenCV."""

    ok: bool
    width: int | None
    height: int | None
    fps: float | None
    frame_count: int | None
    duration_seconds: float | None
    codec: str | None
    error_detail: str | None = None


def resolve_storage_dir(raw_path: str) -> Path:
    """Resolve relative storage paths through the active StorageBackend."""
    return storage_manager.get_backend().resolve_dir(raw_path)


def _decode_fourcc(fourcc_int: int) -> str | None:
    if fourcc_int <= 0:
        return None
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    cleaned = "".join(c for c in chars if 32 <= ord(c) < 127).strip()
    return cleaned or None


def probe_video_and_save_thumbnail(
    video_path: Path, thumbnail_path: Path
) -> VideoProbeResult:
    """Open video via OpenCV, verify readability, extract metadata and thumbnail JPEG."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return VideoProbeResult(
            ok=False,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            duration_seconds=None,
            codec=None,
            error_detail="OpenCV failed to open video stream or unsupported container.",
        )

    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            return VideoProbeResult(
                ok=False,
                width=None,
                height=None,
                fps=None,
                frame_count=None,
                duration_seconds=None,
                codec=None,
                error_detail="Video container opened, but no decodable video frames were found.",
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = round(raw_fps, 3) if raw_fps > 0 else None
        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_count = raw_frames if raw_frames > 0 else 1
        duration = round(frame_count / fps, 3) if (fps and frame_count > 0) else None
        codec = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))

        ok_enc, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        )
        if ok_enc:
            thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
            thumbnail_path.write_bytes(buf.tobytes())

        return VideoProbeResult(
            ok=True,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration,
            codec=codec,
        )
    finally:
        cap.release()


def extract_frame_jpeg(video_path: Path | str, frame_index: int) -> tuple[bytes, float]:
    """Seek to a specific frame index and return (jpeg_bytes, timestamp_seconds)."""
    if frame_index < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="frame_index must be non-negative.",
        )

    with storage_manager.get_backend().local_file_path(str(video_path)) as local_path:
        cap = cv2.VideoCapture(str(local_path))
        if not cap.isOpened():
            cap.release()
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to open stored video for frame extraction.",
            )

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames > 0 and frame_index >= total_frames:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Frame index {frame_index} exceeds video frame count ({total_frames}).",
                )

            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
            ret, frame = cap.read()
            if not ret or frame is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Frame {frame_index} could not be decoded.",
                )

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            timestamp_sec = round(frame_index / fps, 3) if fps > 0 else 0.0
            ok_enc, buf = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if not ok_enc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to encode extracted frame as JPEG.",
                )
            return buf.tobytes(), timestamp_sec
        finally:
            cap.release()


def to_video_response(video: UploadedVideo) -> VideoResponse:
    """Convert ORM UploadedVideo into public API response."""
    return VideoResponse(
        id=video.id,
        camera_id=video.camera_id,
        original_filename=video.original_filename,
        mime_type=video.mime_type,
        file_size_bytes=video.file_size_bytes,
        duration_seconds=video.duration_seconds,
        fps=video.fps,
        frame_count=video.frame_count,
        width=video.width,
        height=video.height,
        codec=video.codec,
        recorded_at=video.recorded_at,
        status=video.status,
        error_detail=video.error_detail,
        uploaded_at=video.uploaded_at,
        stream_url=f"/api/v1/videos/{video.id}/stream",
        thumbnail_url=(
            f"/api/v1/videos/{video.id}/thumbnail" if video.thumbnail_path else None
        ),
    )


async def list_videos(
    db: AsyncSession, camera_id: uuid.UUID | None = None
) -> list[UploadedVideo]:
    """List uploaded videos, optionally filtered by camera_id."""
    stmt = select(UploadedVideo).order_by(UploadedVideo.uploaded_at.desc())
    if camera_id is not None:
        stmt = stmt.where(UploadedVideo.camera_id == camera_id)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_video_or_404(db: AsyncSession, video_id: uuid.UUID) -> UploadedVideo:
    """Fetch an UploadedVideo record or raise 404."""
    result = await db.execute(select(UploadedVideo).where(UploadedVideo.id == video_id))
    video = result.scalar_one_or_none()
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video {video_id} not found.",
        )
    return video


async def upload_video(
    db: AsyncSession,
    file: UploadFile,
    settings: Settings,
    camera_id: uuid.UUID | None = None,
    recorded_at: datetime | None = None,
    actor: AuthenticatedActor | None = None,
) -> UploadedVideo:
    """Validate, stream-save, decode metadata, and persist an uploaded CCTV video."""
    original_name = Path(file.filename or "upload.mp4").name
    ext = Path(original_name).suffix.lower()
    if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported video format '{ext or 'unknown'}'. "
                f"Supported formats: {', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}."
            ),
        )

    if camera_id is not None:
        cam_res = await db.execute(select(Camera).where(Camera.id == camera_id))
        if cam_res.scalar_one_or_none() is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Referenced camera {camera_id} not found.",
            )

    video_id = uuid.uuid4()
    backend = storage_manager.get_backend(settings)
    is_remote_backend = backend.backend_name != "local"
    stored_filename = f"{video_id}{ext}"
    video_key = f"uploads/{stored_filename}"
    thumb_key = f"snapshots/video_{video_id}_thumb.jpg"

    target_path = backend.resolve_local_target(video_key)
    thumbnail_path = backend.resolve_local_target(thumb_key)

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_bytes = 0

    try:
        with target_path.open("wb") as out_f:
            while True:
                chunk = await file.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size ({settings.MAX_UPLOAD_SIZE_MB} MB).",
                    )
                out_f.write(chunk)
    except Exception:
        target_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded video file is empty.",
        )

    probe = await asyncio.to_thread(
        probe_video_and_save_thumbnail, target_path, thumbnail_path
    )
    if not probe.ok:
        target_path.unlink(missing_ok=True)
        thumbnail_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=probe.error_detail or "Failed to decode uploaded video.",
        )

    mime_type = file.content_type or "video/mp4"
    stored_video_uri = await asyncio.to_thread(
        backend.write_file,
        video_key,
        target_path,
        mime_type,
        is_remote_backend,
    )
    stored_thumb_uri: str | None = None
    if thumbnail_path.exists():
        stored_thumb_uri = await asyncio.to_thread(
            backend.write_file,
            thumb_key,
            thumbnail_path,
            "image/jpeg",
            is_remote_backend,
        )

    video = UploadedVideo(
        id=video_id,
        camera_id=camera_id,
        original_filename=original_name,
        stored_filename=stored_filename,
        storage_path=stored_video_uri,
        thumbnail_path=stored_thumb_uri,
        mime_type=mime_type,
        file_size_bytes=total_bytes,
        duration_seconds=probe.duration_seconds,
        fps=probe.fps,
        frame_count=probe.frame_count,
        width=probe.width,
        height=probe.height,
        codec=probe.codec,
        recorded_at=recorded_at,
        status="ready",
    )
    db.add(video)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="video.uploaded",
            resource_type="video",
            resource_id=str(video.id),
            details={
                "original_filename": original_name,
                "file_size_bytes": total_bytes,
                "width": probe.width,
                "height": probe.height,
                "fps": probe.fps,
                "camera_id": str(camera_id) if camera_id else None,
                "storage_backend": backend.backend_name,
            },
        )
    )
    try:
        await db.commit()
    except Exception:
        await asyncio.to_thread(backend.delete_object, stored_video_uri)
        if stored_thumb_uri:
            await asyncio.to_thread(backend.delete_object, stored_thumb_uri)
        raise
    await db.refresh(video)
    return video


def build_sampled_frames_timeline(
    video: UploadedVideo, sample_count: int = 8
) -> VideoFramesResponse:
    """Compute evenly spaced frame indices across a decoded video."""
    total = max(video.frame_count or 1, 1)
    fps = video.fps
    count = min(max(sample_count, 1), total, 24)

    if count == 1 or total == 1:
        indices = [0]
    else:
        step = (total - 1) / (count - 1)
        indices = sorted({round(i * step) for i in range(count)})

    frames = [
        ExtractedFrameInfo(
            frame_index=idx,
            timestamp_seconds=round(idx / fps, 3) if (fps and fps > 0) else 0.0,
            image_url=f"/api/v1/videos/{video.id}/frames/{idx}",
        )
        for idx in indices
    ]
    return VideoFramesResponse(
        video_id=video.id,
        total_frames=total,
        fps=fps,
        duration_seconds=video.duration_seconds,
        frames=frames,
    )


def _delete_storage_objects_sync(uris: list[str]) -> None:
    backend = storage_manager.get_backend()
    for uri in uris:
        try:
            backend.delete_object(uri)
        except Exception:
            pass


async def delete_video(
    db: AsyncSession,
    video_id: uuid.UUID,
    actor: AuthenticatedActor | None = None,
) -> None:
    """Delete an uploaded video record, its evidence/media files, and live stream state."""
    from app.services.video_tracking_stream import live_video_registry

    video = await get_video_or_404(db, video_id)
    storage_uri = video.storage_path
    thumb_uri = video.thumbnail_path
    filename = video.original_filename

    ev_assets_res = await db.execute(
        select(EvidenceAsset.storage_uri)
        .join(Event, EvidenceAsset.event_id == Event.id)
        .where(Event.video_id == video_id)
    )
    uris_to_delete = [storage_uri]
    if thumb_uri is not None:
        uris_to_delete.append(thumb_uri)
    uris_to_delete.extend(row[0] for row in ev_assets_res.all() if row[0])

    await db.delete(video)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="video.deleted",
            resource_type="video",
            resource_id=str(video_id),
            details={
                "original_filename": filename,
                "removed_objects_count": len(uris_to_delete),
            },
        )
    )
    await db.commit()

    live_video_registry.remove(video_id)
    await asyncio.to_thread(_delete_storage_objects_sync, uris_to_delete)
