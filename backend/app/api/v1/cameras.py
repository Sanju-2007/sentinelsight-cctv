"""Camera configuration, connectivity probe, ingestion control, and MJPEG stream endpoints."""

import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.schemas.activity import CameraZoneCreate, CameraZoneOut
from app.schemas.camera import (
    CameraConnectionTestResponse,
    CameraCreate,
    CameraIngestionStartRequest,
    CameraIngestionStatusResponse,
    CameraResponse,
    CameraUpdate,
)
from app.schemas.detection import DetectionRecordResponse
from app.schemas.tracking import LiveTrackItem
from app.services import activity_service, camera_service
from app.services.ingestion_service import ingestion_manager

router = APIRouter(prefix="/cameras", tags=["cameras"])


@router.get("", response_model=list[CameraResponse])
async def list_cameras(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[CameraResponse]:
    """List all configured cameras with credentials redacted."""
    cameras = await camera_service.list_cameras(db)
    return [CameraResponse.model_validate(c) for c in cameras]


@router.post("", response_model=CameraResponse, status_code=status.HTTP_201_CREATED)
async def create_camera(
    payload: CameraCreate,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> CameraResponse:
    """Register a new authorized camera source."""
    camera = await camera_service.create_camera(db, payload, actor=actor)
    return CameraResponse.model_validate(camera)


@router.get("/{camera_id}", response_model=CameraResponse)
async def get_camera(
    camera_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> CameraResponse:
    """Get a single camera by ID."""
    camera = await camera_service.get_camera_or_404(db, camera_id)
    return CameraResponse.model_validate(camera)


@router.patch("/{camera_id}", response_model=CameraResponse)
async def update_camera(
    camera_id: UUID,
    payload: CameraUpdate,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> CameraResponse:
    """Update camera settings."""
    camera = await camera_service.update_camera(db, camera_id, payload, actor=actor)
    return CameraResponse.model_validate(camera)


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(
    camera_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Delete a camera record."""
    await camera_service.delete_camera(db, camera_id, actor=actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{camera_id}/test-connection", response_model=CameraConnectionTestResponse)
async def test_camera_connection(
    camera_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> CameraConnectionTestResponse:
    """Probe camera stream connectivity and update status/resolution in PostgreSQL."""
    return await camera_service.test_camera_connection(db, camera_id, actor=actor)


@router.post("/{camera_id}/ingestion/start", response_model=CameraIngestionStatusResponse)
async def start_ingestion(
    camera_id: UUID,
    payload: CameraIngestionStartRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> CameraIngestionStatusResponse:
    """Start bounded frame ingestion worker for an authorized camera or attached video."""
    req = payload or CameraIngestionStartRequest()
    return await camera_service.start_camera_ingestion(
        db=db,
        camera_id=camera_id,
        video_id=req.video_id,
        loop_video=req.loop_video,
        detect_objects=req.detect_objects,
        track_people=req.track_people,
        actor=actor,
    )


@router.post("/{camera_id}/ingestion/stop", response_model=CameraIngestionStatusResponse)
async def stop_ingestion(
    camera_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> CameraIngestionStatusResponse:
    """Stop active ingestion worker for a camera."""
    return await camera_service.stop_camera_ingestion(db=db, camera_id=camera_id, actor=actor)


@router.get("/{camera_id}/ingestion/status", response_model=CameraIngestionStatusResponse)
async def get_ingestion_status(
    camera_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> CameraIngestionStatusResponse:
    """Return live bounded-queue and reconnection metrics for a camera."""
    camera = await camera_service.get_camera_or_404(db, camera_id)
    return ingestion_manager.get_status(camera.id, camera.camera_code, camera.status)


@router.get("/{camera_id}/snapshot.jpg")
async def get_latest_snapshot(
    camera_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Return latest ingested JPEG frame for a running camera."""
    await camera_service.get_camera_or_404(db, camera_id)
    worker = ingestion_manager.get_worker(camera_id)
    frame = worker.latest_frame() if worker else None
    if frame is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No live ingested frame available for this camera.",
        )
    return Response(
        content=frame.jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "X-Frame-Sequence": str(frame.sequence),
            "X-Frame-Timestamp-UTC": frame.captured_at_utc.isoformat(),
        },
    )


@router.post("/{camera_id}/detect-snapshot", response_model=list[DetectionRecordResponse])
async def detect_camera_snapshot(
    camera_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> list[DetectionRecordResponse]:
    """Run object detection on the camera's latest ingested frame and persist results."""
    return await camera_service.detect_latest_camera_frame(
        db=db, camera_id=camera_id, actor=actor
    )


@router.get("/{camera_id}/tracks/live", response_model=list[LiveTrackItem])
async def get_live_camera_tracks(
    camera_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[LiveTrackItem]:
    """Return active camera-local temporary tracks from the latest ingested frame."""
    await camera_service.get_camera_or_404(db, camera_id)
    worker = ingestion_manager.get_worker(camera_id)
    frame = worker.latest_frame() if worker else None
    if frame is None:
        return []
    return [
        LiveTrackItem(
            track_number=t.track_number,
            local_track_label=t.local_track_label,
            class_name=t.class_name,
            confidence=t.confidence,
            bbox_xyxy=list(t.bbox_xyxy),
            center_xy=list(t.center_xy),
            trajectory_length=len(t.trajectory),
            interruption_count=t.interruption_count,
            is_recovered=t.is_recovered,
        )
        for t in frame.tracks
    ]


@router.get("/{camera_id}/zones", response_model=list[CameraZoneOut])
async def list_zones(
    camera_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[CameraZoneOut]:
    """List configured polygon zones for a camera."""
    await camera_service.get_camera_or_404(db, camera_id)
    zones = await activity_service.list_camera_zones(db, camera_id)
    return [CameraZoneOut.model_validate(z) for z in zones]


@router.post(
    "/{camera_id}/zones",
    response_model=CameraZoneOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_zone(
    camera_id: UUID,
    payload: CameraZoneCreate,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> CameraZoneOut:
    """Create a configurable ROI zone (shelf, restricted_area, checkout, entrance)."""
    await camera_service.get_camera_or_404(db, camera_id)
    zone = await activity_service.create_camera_zone(
        db, camera_id, payload, actor=actor
    )
    return CameraZoneOut.model_validate(zone)


@router.delete("/{camera_id}/zones/{zone_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_zone(
    camera_id: UUID,
    zone_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Delete a configured camera zone."""
    await camera_service.get_camera_or_404(db, camera_id)
    await activity_service.delete_camera_zone(db, camera_id, zone_id, actor=actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{camera_id}/stream")
async def stream_camera_mjpeg(
    camera_id: UUID,
    request: Request,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Browser-compatible MJPEG stream fed from the bounded ingestion queue."""
    await camera_service.get_camera_or_404(db, camera_id)
    worker = ingestion_manager.get_worker(camera_id)
    if worker is None or not worker.is_running:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Camera ingestion is not currently running.",
        )

    async def mjpeg_generator():
        last_seq = 0
        while worker.is_running:
            if await request.is_disconnected():
                break
            frame = await asyncio.to_thread(worker.wait_for_next_frame, last_seq, 1.5)
            if frame is None:
                continue
            last_seq = frame.sequence
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame.jpeg_bytes)}\r\n\r\n".encode("ascii")
            )
            yield header + frame.jpeg_bytes + b"\r\n"

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
