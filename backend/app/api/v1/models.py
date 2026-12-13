"""AI model registry, health, and detector loading endpoints (Phase 3)."""

import asyncio
import sys
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields, require_roles
from app.core.config import REPO_ROOT
from app.database.session import get_db
from app.models import AuditLog, ModelRegistry
from app.schemas.activity import ActionModelHealthResponse, PoseHealthResponse
from app.schemas.detection import (
    DetectorHealthResponse,
    FaceDetectorHealthResponse,
    ModelRegistryItem,
)
from app.services.activity_service import activity_manager, sync_activity_models_registry
from app.services.detection_service import detection_manager, sync_detector_registry
from app.services.face_service import face_detector_manager, sync_face_detector_registry
from app.services.storage_service import storage_manager
from app.services.tracking_service import create_tracker_instance, sync_tracker_registry
from app.services.video_service import get_video_or_404

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.evaluation.benchmark import run_pipeline_benchmark  # noqa: E402

router = APIRouter(prefix="/models", tags=["models"])


class BenchmarkRequest(BaseModel):
    """Parameters for running detector + tracker benchmark."""

    video_id: UUID | None = None
    max_frames: int = Field(default=8, ge=2, le=30)


@router.get("", response_model=list[ModelRegistryItem])
async def list_registered_models(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[ModelRegistryItem]:
    """Ensure active detector, tracker, pose, and action metadata are synced and list model registry."""
    await sync_detector_registry(db)
    await sync_tracker_registry(db)
    await sync_activity_models_registry(db)
    await sync_face_detector_registry(db)
    res = await db.execute(select(ModelRegistry).order_by(ModelRegistry.task_type.asc()))
    return [ModelRegistryItem.model_validate(m) for m in res.scalars().all()]


@router.get("/health", response_model=DetectorHealthResponse)
async def get_detector_health(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
) -> DetectorHealthResponse:
    """Return live status, latency, device, and license of the configured detector."""
    h = detection_manager.health()
    return DetectorHealthResponse(**h.__dict__)


@router.post("/detector/load", response_model=DetectorHealthResponse)
async def load_detector_weights(
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> DetectorHealthResponse:
    """Load configured object detector weights into memory and sync model_registry."""
    h = await asyncio.to_thread(detection_manager.load)
    await sync_detector_registry(db)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="model.detector_loaded",
            resource_type="model_registry",
            resource_id=h.version,
            details={"status": h.status, "device": h.device, "detail": h.detail},
        )
    )
    await db.commit()
    return DetectorHealthResponse(**h.__dict__)


@router.get("/pose/health", response_model=PoseHealthResponse)
async def get_pose_health(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
) -> PoseHealthResponse:
    """Return status of optional RTMPose ONNX estimator."""
    h = activity_manager.pose_health()
    return PoseHealthResponse(**h.__dict__)


@router.post("/pose/load", response_model=PoseHealthResponse)
async def load_pose_weights(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> PoseHealthResponse:
    """Load configured pose ONNX checkpoint and sync model_registry."""
    h = await asyncio.to_thread(activity_manager.load_pose)
    await sync_activity_models_registry(db)
    return PoseHealthResponse(**h.__dict__)


@router.get("/action/health", response_model=ActionModelHealthResponse)
async def get_action_health(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
) -> ActionModelHealthResponse:
    """Return status and experimental flag of temporal action model."""
    h = activity_manager.action_health()
    return ActionModelHealthResponse(**h.__dict__)


@router.post("/action/load", response_model=ActionModelHealthResponse)
async def load_action_weights(
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> ActionModelHealthResponse:
    """Load temporal action recognition weights and sync model_registry."""
    h = await asyncio.to_thread(activity_manager.load_action)
    await sync_activity_models_registry(db)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="model.action_loaded",
            resource_type="model_registry",
            resource_id=h.version,
            details={
                "status": h.status,
                "is_experimental": h.is_experimental,
                "detail": h.detail,
            },
        )
    )
    await db.commit()
    return ActionModelHealthResponse(**h.__dict__)


@router.get("/face/health", response_model=FaceDetectorHealthResponse)
async def get_face_detector_health(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
) -> FaceDetectorHealthResponse:
    """Return status and license of the detection-only SCRFD face detector."""
    h = face_detector_manager.health()
    return FaceDetectorHealthResponse(**h.__dict__)


@router.post("/face/load", response_model=FaceDetectorHealthResponse)
async def load_face_detector_weights(
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> FaceDetectorHealthResponse:
    """Load SCRFD/RetinaFace ONNX face detector (detection-only, no recognition)."""
    h = await asyncio.to_thread(face_detector_manager.load)
    await sync_face_detector_registry(db)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="model.face_detector_loaded",
            resource_type="model_registry",
            resource_id=h.version,
            details={"status": h.status, "device": h.device, "detail": h.detail},
        )
    )
    await db.commit()
    return FaceDetectorHealthResponse(**h.__dict__)


@router.post("/benchmark")
async def benchmark_detector_and_tracker(
    payload: BenchmarkRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Run reproducible detector + ByteTrack benchmark on recorded or synthetic frames."""
    if not detection_manager.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Object detector weights are not loaded. "
                "Load weights via POST /api/v1/models/detector/load before benchmarking."
            ),
        )

    req = payload or BenchmarkRequest()
    video_storage_uri: str | None = None
    if req.video_id is not None:
        vid = await get_video_or_404(db, req.video_id)
        video_storage_uri = vid.storage_path

    tracker = create_tracker_instance()

    def _run_benchmark() -> dict:
        if video_storage_uri is not None:
            with storage_manager.get_backend().local_file_path(video_storage_uri) as local_path:
                return run_pipeline_benchmark(
                    detection_manager.get_provider(),
                    tracker,
                    local_path,
                    req.max_frames,
                ).to_dict()
        return run_pipeline_benchmark(
            detection_manager.get_provider(),
            tracker,
            None,
            req.max_frames,
        ).to_dict()

    report_dict = await asyncio.to_thread(_run_benchmark)
    await sync_detector_registry(db)
    await sync_tracker_registry(db)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="model.benchmark_executed",
            resource_type="model_registry",
            details=report_dict,
        )
    )
    await db.commit()
    return report_dict
