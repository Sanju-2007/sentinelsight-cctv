"""Candidate incident listing, detail inspection, human review, and dismissal endpoints (Phase 6)."""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.schemas.incident import (
    IncidentDetailOut,
    IncidentDismissRequest,
    IncidentReviewRequest,
    IncidentSummaryOut,
)
from app.services import evidence_service, incident_service

router = APIRouter(prefix="/incidents", tags=["incidents"])


@router.get("", response_model=list[IncidentSummaryOut])
async def list_incidents(
    camera_id: UUID | None = Query(default=None),
    event_category: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    start_time: datetime | None = Query(default=None),
    end_time: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[IncidentSummaryOut]:
    """List candidate incidents with parameterized filters."""
    return await incident_service.list_incidents(
        db=db,
        camera_id=camera_id,
        event_category=event_category,
        review_status=review_status,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
        include_restricted_media=(actor.role != "viewer"),
    )


@router.get("/{incident_id}", response_model=IncidentDetailOut)
async def get_incident(
    incident_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> IncidentDetailOut:
    """Return full incident details, observations, evidence references, and reviews."""
    return await incident_service.get_incident_detail(
        db=db,
        incident_id=incident_id,
        include_restricted_media=(actor.role != "viewer"),
    )


@router.post("/{incident_id}/review", response_model=IncidentDetailOut)
async def review_incident(
    incident_id: UUID,
    payload: IncidentReviewRequest,
    actor: AuthenticatedActor = Depends(require_roles("admin", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> IncidentDetailOut:
    """Record an authorized human reviewer decision (reviewed, escalated, needs_investigation)."""
    return await incident_service.review_incident(
        db=db,
        incident_id=incident_id,
        action=payload.action,
        notes=payload.notes,
        actor=actor,
    )


@router.post("/{incident_id}/dismiss", response_model=IncidentDetailOut)
async def dismiss_incident(
    incident_id: UUID,
    payload: IncidentDismissRequest | None = None,
    actor: AuthenticatedActor = Depends(require_roles("admin", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> IncidentDetailOut:
    """Dismiss a candidate incident as a false alert."""
    return await incident_service.dismiss_incident(
        db=db,
        incident_id=incident_id,
        notes=payload.notes if payload else None,
        actor=actor,
    )


@router.post("/retention/purge")
async def purge_expired_evidence(
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, int]:
    """Delete expired evidence assets past their configured retention deadline."""
    purged = await evidence_service.purge_expired_evidence(db, actor=actor)
    return {"purged_assets": purged}
