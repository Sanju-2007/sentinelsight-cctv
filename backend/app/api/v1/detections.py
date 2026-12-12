"""Object detection query endpoints (Phase 3)."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.schemas.detection import DetectionRecordResponse
from app.services import detection_service

router = APIRouter(prefix="/detections", tags=["detections"])


@router.get("", response_model=list[DetectionRecordResponse])
async def query_detections(
    camera_id: UUID | None = Query(default=None),
    video_id: UUID | None = Query(default=None),
    class_name: str | None = Query(default=None),
    min_confidence: float | None = Query(default=None, ge=0.0, le=1.0),
    limit: int = Query(default=200, ge=1, le=1000),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[DetectionRecordResponse]:
    """Query persisted object detections filtered by camera, video, class, or confidence."""
    rows = await detection_service.list_detections(
        db=db,
        camera_id=camera_id,
        video_id=video_id,
        class_name=class_name,
        min_confidence=min_confidence,
        limit=limit,
    )
    return [DetectionRecordResponse.model_validate(r) for r in rows]
