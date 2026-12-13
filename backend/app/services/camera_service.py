"""Camera CRUD, connection probing, and live ingestion lifecycle service."""

import asyncio
from datetime import datetime, UTC
from pathlib import Path
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import REPO_ROOT, get_settings
from app.core.security import (
    decrypt_secret,
    encrypt_secret,
    mask_stream_url,
    validate_stream_url,
)
from app.models import AuditLog, Camera, Detection, UploadedVideo
from app.schemas.camera import (
    CameraConnectionTestResponse,
    CameraCreate,
    CameraIngestionStatusResponse,
    CameraUpdate,
)
from app.schemas.detection import DetectionRecordResponse
from app.services.detection_service import detection_manager, sync_detector_registry
from app.services.ingestion_service import ingestion_manager, probe_camera_source


def _sync_worker_fields(camera: Camera) -> Camera:
    """Reflect live in-memory ingestion worker state onto camera response fields."""
    worker = ingestion_manager.get_worker(camera.id)
    if worker is not None:
        camera.status = worker.status
        camera.last_error = worker.last_error
        if worker.last_frame_at_utc is not None:
            camera.last_heartbeat_at = worker.last_frame_at_utc
    return camera


async def list_cameras(db: AsyncSession) -> list[Camera]:
    """Return all configured cameras ordered by creation time."""
    result = await db.execute(select(Camera).order_by(Camera.created_at.desc()))
    cameras = list(result.scalars().all())
    return [_sync_worker_fields(c) for c in cameras]


async def get_camera_or_404(db: AsyncSession, camera_id: UUID) -> Camera:
    """Fetch a single camera or raise 404."""
    result = await db.execute(select(Camera).where(Camera.id == camera_id))
    camera = result.scalar_one_or_none()
    if camera is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera {camera_id} not found.",
        )
    return _sync_worker_fields(camera)


async def create_camera(
    db: AsyncSession,
    payload: CameraCreate,
    actor: AuthenticatedActor | None = None,
) -> Camera:
    """Register a new authorized camera with masked public stream URL and encrypted secret URL."""
    existing = await db.execute(
        select(Camera).where(Camera.camera_code == payload.camera_code)
    )
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Camera code '{payload.camera_code}' already exists.",
        )

    settings = get_settings()
    masked_url = mask_stream_url(payload.stream_url)
    encrypted_url = encrypt_secret(payload.stream_url, settings.SECRET_KEY)
    camera = Camera(
        camera_code=payload.camera_code,
        name=payload.name,
        location=payload.location,
        stream_type=payload.stream_type,
        stream_url_masked=masked_url,
        stream_url_secret=encrypted_url,
        status="disconnected" if payload.is_enabled else "disabled",
        is_enabled=payload.is_enabled,
        fps_target=payload.fps_target,
        resolution_width=payload.resolution_width,
        resolution_height=payload.resolution_height,
    )
    db.add(camera)
    await db.flush()

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.created",
            resource_type="camera",
            resource_id=str(camera.id),
            details={
                "camera_code": camera.camera_code,
                "stream_type": camera.stream_type,
                "stream_url_masked": masked_url,
            },
        )
    )
    await db.commit()
    await db.refresh(camera)
    return camera


async def update_camera(
    db: AsyncSession,
    camera_id: UUID,
    payload: CameraUpdate,
    actor: AuthenticatedActor | None = None,
) -> Camera:
    """Update camera settings while preserving credential masking and encryption."""
    camera = await get_camera_or_404(db, camera_id)

    update_data = payload.model_dump(exclude_unset=True)
    settings = get_settings()
    raw_root = Path(settings.STORAGE_ROOT)
    allowed_root = raw_root if raw_root.is_absolute() else (REPO_ROOT / raw_root).resolve(strict=False)
    effective_stream_type = update_data.get("stream_type", camera.stream_type)

    if "stream_url" in update_data:
        raw_url = update_data.pop("stream_url")
        try:
            validated_url = validate_stream_url(
                raw_url,
                effective_stream_type,
                allowed_file_root=allowed_root,
                allowed_extensions=settings.ALLOWED_VIDEO_EXTENSIONS,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
        camera.stream_url_secret = encrypt_secret(validated_url, settings.SECRET_KEY)
        camera.stream_url_masked = mask_stream_url(validated_url)
    elif "stream_type" in update_data and camera.stream_url_secret:
        existing_url = decrypt_secret(camera.stream_url_secret, settings.SECRET_KEY)
        try:
            validate_stream_url(
                existing_url,
                effective_stream_type,
                allowed_file_root=allowed_root,
                allowed_extensions=settings.ALLOWED_VIDEO_EXTENSIONS,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    for field, value in update_data.items():
        setattr(camera, field, value)

    if "is_enabled" in update_data:
        if not camera.is_enabled:
            ingestion_manager.stop_camera(camera.id, camera.camera_code)
            camera.status = "disabled"
        else:
            camera.status = "disconnected"

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.updated",
            resource_type="camera",
            resource_id=str(camera.id),
            details={"updated_fields": list(payload.model_dump(exclude_unset=True).keys())},
        )
    )
    await db.commit()
    await db.refresh(camera)
    return _sync_worker_fields(camera)


async def delete_camera(
    db: AsyncSession,
    camera_id: UUID,
    actor: AuthenticatedActor | None = None,
) -> None:
    """Stop any running worker, remove a camera configuration, and log the action."""
    camera = await get_camera_or_404(db, camera_id)
    code = camera.camera_code
    ingestion_manager.stop_camera(camera.id, code)
    await db.delete(camera)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.deleted",
            resource_type="camera",
            resource_id=str(camera_id),
            details={"camera_code": code},
        )
    )
    await db.commit()


async def _resolve_camera_source(
    db: AsyncSession, camera: Camera, video_id: UUID | None = None
) -> tuple[str | None, bool]:
    """Resolve stream source string and whether it is a finite file source."""
    if video_id is not None:
        res = await db.execute(select(UploadedVideo).where(UploadedVideo.id == video_id))
        vid = res.scalar_one_or_none()
        if vid is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Video {video_id} not found.",
            )
        return vid.storage_path, True

    if camera.stream_url_secret:
        cfg = get_settings()
        raw_root = Path(cfg.STORAGE_ROOT)
        allowed_root = raw_root if raw_root.is_absolute() else (REPO_ROOT / raw_root).resolve(strict=False)
        raw = decrypt_secret(camera.stream_url_secret, cfg.SECRET_KEY) or ""
        try:
            validated = validate_stream_url(
                raw,
                camera.stream_type,
                allowed_file_root=allowed_root,
                allowed_extensions=cfg.ALLOWED_VIDEO_EXTENSIONS,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Blocked unsafe camera stream source: {exc}",
            ) from exc
        is_file = camera.stream_type in ("file", "upload")
        return validated, is_file

    # Check latest uploaded video linked to this camera
    res = await db.execute(
        select(UploadedVideo)
        .where(UploadedVideo.camera_id == camera.id)
        .order_by(UploadedVideo.uploaded_at.desc())
        .limit(1)
    )
    linked = res.scalar_one_or_none()
    if linked is not None:
        return linked.storage_path, True

    return None, False


async def test_camera_connection(
    db: AsyncSession,
    camera_id: UUID,
    actor: AuthenticatedActor | None = None,
) -> CameraConnectionTestResponse:
    """Probe camera connectivity via OpenCV and persist metadata/errors."""
    camera = await get_camera_or_404(db, camera_id)
    source, _ = await _resolve_camera_source(db, camera)

    result = await asyncio.to_thread(
        probe_camera_source, camera.id, camera.camera_code, source
    )

    camera.status = result.status if camera.is_enabled else "disabled"
    if result.reachable:
        camera.resolution_width = result.resolution_width
        camera.resolution_height = result.resolution_height
        camera.last_heartbeat_at = datetime.now(UTC)
        camera.last_error = None
    else:
        camera.last_error = result.detail

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.connection_tested",
            resource_type="camera",
            resource_id=str(camera.id),
            details={"reachable": result.reachable, "status": result.status},
        )
    )
    await db.commit()
    return result


async def start_camera_ingestion(
    db: AsyncSession,
    camera_id: UUID,
    video_id: UUID | None = None,
    loop_video: bool = True,
    detect_objects: bool = False,
    track_people: bool = False,
    actor: AuthenticatedActor | None = None,
) -> CameraIngestionStatusResponse:
    """Start bounded frame ingestion for a camera or linked video."""
    camera = await get_camera_or_404(db, camera_id)
    if not camera.is_enabled:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Camera is disabled. Enable it before starting ingestion.",
        )

    source, is_file = await _resolve_camera_source(db, camera, video_id=video_id)
    if not source:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Configure an RTSP stream URL or attach an uploaded video before starting ingestion.",
        )

    worker_status = ingestion_manager.start_camera(
        camera_id=camera.id,
        camera_code=camera.camera_code,
        source=source,
        fps_target=camera.fps_target,
        loop_video=loop_video,
        is_file_source=is_file,
        detect_objects=detect_objects,
        track_people=track_people,
    )

    camera.status = worker_status.status
    camera.last_error = worker_status.last_error
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.ingestion_started",
            resource_type="camera",
            resource_id=str(camera.id),
            details={
                "is_file_source": is_file,
                "fps_target": camera.fps_target,
                "detect_objects": detect_objects,
                "track_people": track_people,
            },
        )
    )
    await db.commit()
    return worker_status


async def detect_latest_camera_frame(
    db: AsyncSession,
    camera_id: UUID,
    actor: AuthenticatedActor | None = None,
) -> list[DetectionRecordResponse]:
    """Run object detection on a camera's latest ingested frame and persist results."""
    import cv2
    import numpy as np

    camera = await get_camera_or_404(db, camera_id)
    if not detection_manager.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Object detector is not loaded. "
                "Initialize weights via POST /api/v1/models/detector/load."
            ),
        )

    worker = ingestion_manager.get_worker(camera.id)
    frame = worker.latest_frame() if worker else None
    if frame is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No ingested frame available for this camera yet.",
        )

    arr = np.frombuffer(frame.jpeg_bytes, dtype=np.uint8)
    bgr = await asyncio.to_thread(cv2.imdecode, arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to decode latest camera frame.",
        )

    boxes = await asyncio.to_thread(detection_manager.detect, bgr)
    saved: list[Detection] = []
    for box in boxes:
        row = Detection(
            camera_id=camera.id,
            frame_index=frame.sequence,
            frame_timestamp=frame.captured_at_utc,
            class_name=box.class_name,
            confidence=box.confidence,
            bbox=list(box.bbox_xyxy),
            model_version=box.model_version,
        )
        db.add(row)
        saved.append(row)

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.snapshot_detected",
            resource_type="camera",
            resource_id=str(camera.id),
            details={"detections_saved": len(saved), "frame_sequence": frame.sequence},
        )
    )
    await db.commit()
    for row in saved:
        await db.refresh(row)
    await sync_detector_registry(db)
    return [DetectionRecordResponse.model_validate(r) for r in saved]


async def stop_camera_ingestion(
    db: AsyncSession,
    camera_id: UUID,
    actor: AuthenticatedActor | None = None,
) -> CameraIngestionStatusResponse:
    """Stop active camera ingestion worker and update PostgreSQL state."""
    camera = await get_camera_or_404(db, camera_id)
    worker_status = ingestion_manager.stop_camera(camera.id, camera.camera_code)
    camera.status = "disconnected" if camera.is_enabled else "disabled"
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera.ingestion_stopped",
            resource_type="camera",
            resource_id=str(camera.id),
            details={},
        )
    )
    await db.commit()
    return worker_status
