"""Temporary anonymous track query endpoints (Phase 4)."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.schemas.tracking import TrackResponse
from app.services import tracking_service

router = APIRouter(prefix="/tracks", tags=["tracks"])


@router.get("", response_model=list[TrackResponse])
async def list_tracks(
    camera_id: UUID | None = Query(default=None),
    video_id: UUID | None = Query(default=None),
    is_active: bool | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[TrackResponse]:
    """Query persisted camera-local anonymous person tracks."""
    rows = await tracking_service.list_tracks(
        db=db,
        camera_id=camera_id,
        video_id=video_id,
        is_active=is_active,
        limit=limit,
    )
    return [TrackResponse.model_validate(r) for r in rows]


@router.get("/{track_id}", response_model=TrackResponse)
async def get_track(
    track_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> TrackResponse:
    """Retrieve a single anonymous track and its trajectory history."""
    trk = await tracking_service.get_track_or_404(db, track_id)
    return TrackResponse.model_validate(trk)
