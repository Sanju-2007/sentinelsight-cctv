"""Activity recognition, pose health, camera zone CRUD, and temporal state machine orchestration (Phase 5)."""

import asyncio
from pathlib import Path
import sys
from uuid import UUID

import cv2
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import REPO_ROOT, get_settings
from app.models import AuditLog, CameraZone, ModelRegistry, UploadedVideo
from app.providers.action_models import (
    ActionModelHealth,
    ActionRecognitionProvider,
    VideoMAEActionProvider,
)
from app.providers.pose import (
    PoseEstimatorProvider,
    PoseHealth,
    RTMPoseOnnxProvider,
    hand_raised_above_shoulder,
    wrist_near_hip_or_pocket,
)
from app.schemas.activity import (
    CameraZoneCreate,
    ObservableActivityItem,
    VideoActivityAnalyzeResponse,
)
from app.services.detection_service import detection_manager, run_video_frames_inference
from app.services.storage_service import storage_manager
from app.services.tracking_service import create_tracker_instance
from app.services.video_service import get_video_or_404

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.event_detection.state_machine import (  # noqa: E402
    FrameObjectInput,
    FrameTrackInput,
    TemporalActivityStateMachine,
    ZoneDef,
)


class ActivityModelManager:
    """Holds pluggable pose and temporal action recognition providers."""

    def __init__(self) -> None:
        settings = get_settings()
        allow_nc = settings.ALLOW_NON_COMMERCIAL_MODELS or (
            settings.APP_ENV.lower() not in {"production", "prod", "staging"}
        )
        self._pose: PoseEstimatorProvider = RTMPoseOnnxProvider(
            model_path=settings.POSE_MODEL_PATH,
            keypoint_threshold=settings.POSE_KEYPOINT_CONF_THRESHOLD,
            device=settings.COMPUTE_DEVICE,
        )
        self._action: ActionRecognitionProvider = VideoMAEActionProvider(
            model_id=settings.ACTION_MODEL_ID,
            device=settings.COMPUTE_DEVICE,
            is_fine_tuned=settings.ACTION_MODEL_FINE_TUNED,
            clip_frames=settings.ACTION_CLIP_FRAMES,
            confidence_threshold=settings.ACTION_CONFIDENCE_THRESHOLD,
            model_revision=settings.ACTION_MODEL_REVISION,
            allow_non_commercial=allow_nc,
        )

    def set_pose_provider(self, provider: PoseEstimatorProvider) -> None:
        self._pose = provider

    def set_action_provider(self, provider: ActionRecognitionProvider) -> None:
        self._action = provider

    def pose_health(self) -> PoseHealth:
        return self._pose.health()

    def load_pose(self) -> PoseHealth:
        return self._pose.load()

    def action_health(self) -> ActionModelHealth:
        return self._action.health()

    def load_action(self) -> ActionModelHealth:
        return self._action.load()

    def is_action_ready(self) -> bool:
        return self._action.is_ready()

    def is_pose_ready(self) -> bool:
        return self._pose.is_ready()

    def predict_clip(self, frames_bgr, top_k: int = 3):
        return self._action.predict_clip(frames_bgr, top_k=top_k)

    def estimate_pose(self, frame_bgr, person_bbox_xyxy):
        return self._pose.estimate(frame_bgr, person_bbox_xyxy)

    def estimate_pose_cues(
        self, frame_bgr, tracked_people
    ) -> dict[str, tuple[bool, bool]]:
        """Run active pose estimator per person and return (wrist_near_hip, hand_raised)."""
        if not self.is_pose_ready():
            return {}
        cues: dict[str, tuple[bool, bool]] = {}
        for trk in tracked_people:
            pose = self._pose.estimate(frame_bgr, trk.bbox_xyxy)
            cues[trk.local_track_label] = (
                wrist_near_hip_or_pocket(pose, trk.bbox_xyxy),
                hand_raised_above_shoulder(pose, trk.bbox_xyxy),
            )
        return cues

    def estimate_wrist_hip_flags(self, frame_bgr, tracked_people) -> dict[str, bool]:
        """Run active pose estimator per tracked person and return wrist-near-hip flags."""
        return {
            label: wrist_hip
            for label, (wrist_hip, _) in self.estimate_pose_cues(
                frame_bgr, tracked_people
            ).items()
        }


activity_manager = ActivityModelManager()


async def sync_activity_models_registry(db: AsyncSession) -> None:
    """Upsert pose and action recognition models in PostgreSQL model_registry."""
    p_h = activity_manager.pose_health()
    a_h = activity_manager.action_health()

    entries = [
        (
            "pose",
            p_h.name,
            p_h.provider,
            p_h.version,
            p_h.device,
            p_h.status,
            False,
            p_h.license_name,
            None,
            p_h.detail,
        ),
        (
            "action_recognition",
            a_h.name,
            a_h.provider,
            a_h.version,
            a_h.device,
            a_h.status,
            a_h.is_experimental,
            a_h.license_name,
            a_h.avg_latency_ms,
            a_h.detail,
        ),
    ]

    for (
        task_type,
        name,
        provider,
        version,
        device,
        st,
        is_exp,
        lic,
        lat,
        notes,
    ) in entries:
        res = await db.execute(
            select(ModelRegistry).where(
                ModelRegistry.task_type == task_type,
                ModelRegistry.version == version,
            )
        )
        row = res.scalar_one_or_none()
        if row is None:
            db.add(
                ModelRegistry(
                    name=name,
                    task_type=task_type,
                    provider=provider,
                    version=version,
                    device=device,
                    status=st,
                    is_experimental=is_exp,
                    license_name=lic,
                    avg_latency_ms=lat,
                    notes=notes,
                )
            )
        else:
            row.name = name
            row.provider = provider
            row.device = device
            row.status = st
            row.is_experimental = is_exp
            row.license_name = lic
            row.avg_latency_ms = lat
            row.notes = notes
    await db.commit()


async def list_camera_zones(db: AsyncSession, camera_id: UUID) -> list[CameraZone]:
    res = await db.execute(
        select(CameraZone)
        .where(CameraZone.camera_id == camera_id)
        .order_by(CameraZone.created_at.asc())
    )
    return list(res.scalars().all())


async def create_camera_zone(
    db: AsyncSession,
    camera_id: UUID,
    payload: CameraZoneCreate,
    actor: AuthenticatedActor | None = None,
) -> CameraZone:
    existing = await db.execute(
        select(CameraZone).where(
            CameraZone.camera_id == camera_id,
            CameraZone.zone_key == payload.zone_key,
        )
    )
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Zone '{payload.zone_key}' already exists for this camera.",
        )

    zone = CameraZone(
        camera_id=camera_id,
        zone_key=payload.zone_key,
        name=payload.name,
        zone_type=payload.zone_type,
        polygon_points=payload.polygon_points,
        is_restricted=payload.is_restricted or payload.zone_type == "restricted_area",
        is_active=payload.is_active,
    )
    db.add(zone)
    await db.flush()
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera_zone.created",
            resource_type="camera_zone",
            resource_id=str(zone.id),
            details={"camera_id": str(camera_id), "zone_key": zone.zone_key},
        )
    )
    await db.commit()
    await db.refresh(zone)
    return zone


async def delete_camera_zone(
    db: AsyncSession,
    camera_id: UUID,
    zone_id: UUID,
    actor: AuthenticatedActor | None = None,
) -> None:
    res = await db.execute(
        select(CameraZone).where(
            CameraZone.id == zone_id, CameraZone.camera_id == camera_id
        )
    )
    zone = res.scalar_one_or_none()
    if zone is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Zone {zone_id} not found for camera {camera_id}.",
        )
    await db.delete(zone)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="camera_zone.deleted",
            resource_type="camera_zone",
            resource_id=str(zone_id),
            details={"camera_id": str(camera_id)},
        )
    )
    await db.commit()


def _extract_bgr_frames(video_path: Path | str, indices: list[int]) -> list:
    with storage_manager.get_backend().local_file_path(str(video_path)) as local_path:
        cap = cv2.VideoCapture(str(local_path))
        frames = []
        try:
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ret, bgr = cap.read()
                if ret and bgr is not None:
                    frames.append(bgr)
        finally:
            cap.release()
        return frames


async def analyze_video_activities(
    db: AsyncSession,
    video_id: UUID,
    sample_count: int = 12,
    run_action_model: bool = False,
    actor: AuthenticatedActor | None = None,
) -> VideoActivityAnalyzeResponse:
    """Evaluate temporal state machines (tracks + objects + zones + optional action model)."""
    if not detection_manager.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Object detector is not loaded. "
                "Load detector weights via POST /api/v1/models/detector/load first."
            ),
        )

    if run_action_model and not activity_manager.is_action_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Action recognition weights are not loaded. "
                "Load via POST /api/v1/models/action/load or set run_action_model=false."
            ),
        )

    video: UploadedVideo = await get_video_or_404(db, video_id)
    total = max(video.frame_count or 1, 1)
    count = min(max(sample_count, 2), total, 48)
    indices = (
        [0]
        if total == 1
        else sorted({round(i * ((total - 1) / (count - 1))) for i in range(count)})
    )

    inferred, _ = await asyncio.to_thread(
        run_video_frames_inference,
        video.storage_path,
        indices,
        None,
    )

    zones: list[ZoneDef] = []
    if video.camera_id is not None:
        db_zones = await list_camera_zones(db, video.camera_id)
        zones = [
            ZoneDef(
                zone_key=z.zone_key,
                name=z.name,
                zone_type=z.zone_type,
                polygon_points=z.polygon_points,
                is_restricted=z.is_restricted,
            )
            for z in db_zones
            if z.is_active
        ]

    tracker = create_tracker_instance()
    settings = get_settings()
    sm = TemporalActivityStateMachine(
        frame_width=video.width or 640,
        frame_height=video.height or 480,
        action_model_fine_tuned=settings.ACTION_MODEL_FINE_TUNED,
    )

    frames_for_models: list = []
    pose_ready = activity_manager.is_pose_ready()
    if pose_ready or (run_action_model and activity_manager.is_action_ready()):
        frames_for_models = await asyncio.to_thread(
            _extract_bgr_frames, video.storage_path, indices
        )

    seen_tracks: set[str] = set()
    for pos_idx, (_frame_idx, offset_sec, boxes) in enumerate(inferred):
        tracked = tracker.update(boxes, frame_timestamp_sec=offset_sec)
        pose_cues = (
            await asyncio.to_thread(
                activity_manager.estimate_pose_cues,
                frames_for_models[pos_idx],
                tracked,
            )
            if pose_ready and pos_idx < len(frames_for_models)
            else {}
        )
        track_inputs = []
        for t in tracked:
            seen_tracks.add(t.local_track_label)
            wrist_hip, hand_up = pose_cues.get(t.local_track_label, (False, False))
            track_inputs.append(
                FrameTrackInput(
                    local_track_label=t.local_track_label,
                    bbox_xyxy=t.bbox_xyxy,
                    confidence=t.confidence,
                    pose_wrist_near_hip=wrist_hip,
                    pose_hand_raised=hand_up,
                )
            )
        object_inputs = [
            FrameObjectInput(
                class_name=b.class_name,
                bbox_xyxy=b.bbox_xyxy,
                confidence=b.confidence,
            )
            for b in boxes
            if b.class_name != "PERSON"
        ]
        sm.process_frame(
            timestamp_sec=offset_sec,
            tracks=track_inputs,
            objects=object_inputs,
            zones=zones,
        )

    action_preds_dicts: list[dict] = []
    if run_action_model and activity_manager.is_action_ready() and frames_for_models:
        preds = await asyncio.to_thread(
            activity_manager.predict_clip, frames_for_models, 3
        )
        action_preds_dicts = [
            {
                "action_label": p.action_label,
                "raw_label": p.raw_label,
                "confidence": p.confidence,
                "is_experimental": p.is_experimental,
                "note": p.note,
            }
            for p in preds
        ]

    outputs = sm.summarize(action_predictions=action_preds_dicts)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="video.activity_analyzed",
            resource_type="video",
            resource_id=str(video.id),
            details={
                "zones_evaluated": len(zones),
                "tracks_analyzed": len(seen_tracks),
                "activities_emitted": len(outputs),
                "action_model_used": run_action_model,
            },
        )
    )
    await db.commit()

    return VideoActivityAnalyzeResponse(
        video_id=video.id,
        camera_id=video.camera_id,
        zones_evaluated=len(zones),
        tracks_analyzed=len(seen_tracks),
        action_model_used=run_action_model,
        pose_model_used=activity_manager.is_pose_ready(),
        activities=[
            ObservableActivityItem(
                activity_label=o.activity_label,
                track_label=o.track_label,
                zone_key=o.zone_key,
                start_sec=o.start_sec,
                end_sec=o.end_sec,
                state=o.state,
                is_normal=o.is_normal,
                is_experimental=o.is_experimental,
                confidence=o.confidence,
                evidence_summary=o.evidence_summary,
                uncertainty_notes=o.uncertainty_notes,
                supporting_stages=list(o.supporting_stages),
            )
            for o in outputs
        ],
    )
