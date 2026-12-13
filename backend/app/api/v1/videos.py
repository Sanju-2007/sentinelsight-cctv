"""Video upload, playback, thumbnail, and frame extraction endpoints (Phase 2)."""

import asyncio
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.providers.detectors import DetectionBox
from app.providers.trackers import TrackedObject
from app.schemas.activity import VideoActivityAnalyzeRequest, VideoActivityAnalyzeResponse
from app.schemas.detection import VideoDetectRequest, VideoDetectResponse
from app.schemas.incident import (
    VideoDetectIncidentsRequest,
    VideoDetectIncidentsResponse,
)
from app.schemas.tracking import VideoTrackRequest, VideoTrackResponse
from app.schemas.video import VideoFramesResponse, VideoResponse
from app.services import (
    activity_service,
    detection_service,
    event_engine,
    incident_service,
    tracking_service,
    video_service,
    video_tracking_stream,
)
from app.services.storage_service import build_storage_media_response

router = APIRouter(prefix="/videos", tags=["videos"])


@router.post("/upload", response_model=VideoResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    camera_id: UUID | None = Form(default=None),
    recorded_at: datetime | None = Form(default=None),
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> VideoResponse:
    """Upload a recorded CCTV video (MP4/MOV/AVI/MKV/WEBM), decode metadata and thumbnail."""
    video = await video_service.upload_video(
        db=db,
        file=file,
        settings=settings,
        camera_id=camera_id,
        recorded_at=recorded_at,
        actor=actor,
    )
    return video_service.to_video_response(video)


@router.get("", response_model=list[VideoResponse])
async def list_videos(
    camera_id: UUID | None = Query(default=None),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[VideoResponse]:
    """List uploaded CCTV videos."""
    videos = await video_service.list_videos(db, camera_id=camera_id)
    return [video_service.to_video_response(v) for v in videos]


@router.get("/{video_id}", response_model=VideoResponse)
async def get_video(
    video_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> VideoResponse:
    """Retrieve metadata for a single uploaded video."""
    video = await video_service.get_video_or_404(db, video_id)
    return video_service.to_video_response(video)


@router.get("/{video_id}/stream")
async def stream_video(
    video_id: UUID,
    request: Request,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Stream uploaded video file with HTTP Range support for browser playback."""
    video = await video_service.get_video_or_404(db, video_id)
    return build_storage_media_response(
        storage_uri=video.storage_path,
        media_type=video.mime_type or "video/mp4",
        request=request,
        filename=video.original_filename,
        not_found_detail="Stored video file is missing from storage.",
    )


@router.get("/{video_id}/thumbnail")
async def get_video_thumbnail(
    video_id: UUID,
    request: Request,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Serve decoded JPEG thumbnail for an uploaded video."""
    video = await video_service.get_video_or_404(db, video_id)
    if not video.thumbnail_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thumbnail not available for this video.",
        )
    return build_storage_media_response(
        storage_uri=video.thumbnail_path,
        media_type="image/jpeg",
        request=request,
        not_found_detail="Thumbnail not available for this video.",
    )


@router.get("/{video_id}/frames", response_model=VideoFramesResponse)
async def list_sampled_frames(
    video_id: UUID,
    count: int = Query(default=8, ge=1, le=24),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> VideoFramesResponse:
    """Return evenly spaced frame indices and timestamps for timeline inspection."""
    video = await video_service.get_video_or_404(db, video_id)
    return video_service.build_sampled_frames_timeline(video, sample_count=count)


def _render_frame_annotations_sync(
    jpeg_bytes: bytes,
    frame_tracks: list[TrackedObject],
    frame_dets: list[DetectionBox],
) -> bytes:
    """Decode JPEG and render bounding boxes / track trails inside a worker thread."""
    import cv2
    import numpy as np

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jpeg_bytes
    if frame_tracks:
        annotated = tracking_service.draw_tracks_on_frame(img, frame_tracks, frame_dets)
    else:
        annotated = detection_service.draw_detections_on_frame(img, frame_dets)
    ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok_enc else jpeg_bytes


@router.get("/{video_id}/frames/{frame_index}")
async def get_extracted_frame(
    video_id: UUID,
    frame_index: int,
    annotate: bool = Query(default=False),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Extract a decoded frame as JPEG, optionally overlaid with persisted bounding boxes."""
    video = await video_service.get_video_or_404(db, video_id)
    jpeg_bytes, timestamp_sec = await asyncio.to_thread(
        video_service.extract_frame_jpeg, video.storage_path, frame_index
    )
    if annotate:
        detections = await detection_service.list_detections(
            db=db, video_id=video.id, frame_index=frame_index, limit=500
        )
        tracks = await tracking_service.list_tracks(db=db, video_id=video.id)

        frame_dets = [
            DetectionBox(
                class_name=d.class_name,
                raw_label=d.class_name.lower(),
                confidence=d.confidence,
                bbox_xyxy=(d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]),
                model_version=d.model_version,
            )
            for d in detections
            if len(d.bbox) == 4
        ]

        frame_tracks: list[TrackedObject] = []
        for trk in tracks:
            pts_up_to_now = [
                p
                for p in (trk.trajectory_points or [])
                if int(p.get("frame_index", -1)) <= frame_index
            ]
            current_pt = next(
                (p for p in pts_up_to_now if int(p.get("frame_index", -1)) == frame_index),
                None,
            )
            if current_pt is not None and len(current_pt.get("bbox", [])) == 4:
                bbox = current_pt["bbox"]
                traj = tuple(
                    (float(p["cx"]), float(p["cy"]))
                    for p in pts_up_to_now
                    if "cx" in p and "cy" in p
                )
                frame_tracks.append(
                    TrackedObject(
                        track_number=0,
                        local_track_label=trk.local_track_label,
                        class_name="PERSON",
                        confidence=trk.confidence_avg or 0.0,
                        bbox_xyxy=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                        center_xy=(float(current_pt["cx"]), float(current_pt["cy"])),
                        trajectory=traj,
                        interruption_count=trk.interruption_count,
                        is_recovered=False,
                    )
                )

        if frame_tracks or frame_dets:
            jpeg_bytes = await asyncio.to_thread(
                _render_frame_annotations_sync, jpeg_bytes, frame_tracks, frame_dets
            )

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"X-Frame-Timestamp-Sec": str(timestamp_sec)},
    )


@router.post("/{video_id}/detect", response_model=VideoDetectResponse)
async def detect_video_objects(
    video_id: UUID,
    payload: VideoDetectRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> VideoDetectResponse:
    """Run object detection across sampled frames of an uploaded video and persist results."""
    req = payload or VideoDetectRequest()
    return await detection_service.detect_objects_in_video(
        db=db,
        video_id=video_id,
        sample_count=req.sample_count,
        confidence_threshold=req.confidence_threshold,
        actor=actor,
    )


@router.post("/{video_id}/track", response_model=VideoTrackResponse)
async def track_video_people(
    video_id: UUID,
    payload: VideoTrackRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> VideoTrackResponse:
    """Run detection + ByteTrack across sampled frames and persist anonymous trajectories."""
    req = payload or VideoTrackRequest()
    return await tracking_service.track_objects_in_video(
        db=db,
        video_id=video_id,
        sample_count=req.sample_count,
        confidence_threshold=req.confidence_threshold,
        actor=actor,
    )


@router.post("/{video_id}/analyze-activities", response_model=VideoActivityAnalyzeResponse)
async def analyze_video_activities(
    video_id: UUID,
    payload: VideoActivityAnalyzeRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> VideoActivityAnalyzeResponse:
    """Run temporal activity state machine (and optional VideoMAE model) on a recording."""
    req = payload or VideoActivityAnalyzeRequest()
    return await activity_service.analyze_video_activities(
        db=db,
        video_id=video_id,
        sample_count=req.sample_count,
        run_action_model=req.run_action_model,
        actor=actor,
    )


@router.post("/{video_id}/detect-incidents", response_model=VideoDetectIncidentsResponse)
async def detect_video_incidents(
    video_id: UUID,
    payload: VideoDetectIncidentsRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> VideoDetectIncidentsResponse:
    """Run full Phase 3-6 pipeline: detect, track, evaluate rules, and save incident evidence."""
    req = payload or VideoDetectIncidentsRequest()
    frames_cnt, tracks_cnt, created_cnt, dedup_cnt, events = (
        await event_engine.process_video_for_incidents(
            db=db,
            video_id=video_id,
            sample_count=req.sample_count,
            run_action_model=req.run_action_model,
            actor=actor,
        )
    )
    summaries = await incident_service.hydrate_incident_summaries(db, events)
    return VideoDetectIncidentsResponse(
        video_id=video_id,
        frames_analyzed=frames_cnt,
        tracks_created=tracks_cnt,
        incidents_created=created_cnt,
        incidents_deduplicated=dedup_cnt,
        incidents=summaries,
    )


@router.get("/{video_id}/live-tracking-stream")
async def live_tracking_stream(
    video_id: UUID,
    request: Request,
    loop: bool = Query(default=False),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """Stream uploaded video frame-by-frame with live person tracking & movement trails."""
    video = await video_service.get_video_or_404(db, video_id)
    return StreamingResponse(
        video_tracking_stream.stream_live_video_tracking(video=video, request=request, loop=loop),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/{video_id}/live-tracking-status")
async def live_tracking_status(
    video_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Return real-time people count and movement labels for a playing video."""
    await video_service.get_video_or_404(db, video_id)
    return video_tracking_stream.live_video_registry.get(video_id).to_dict()


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(
    video_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Delete an uploaded video and its stored files."""
    await video_service.delete_video(db, video_id, actor=actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
