"""Incident query, detail assembly, human review, dismissal, and evidence access (Phase 6)."""

from datetime import datetime
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.models import AuditLog, Camera, Event, EvidenceAsset, IncidentReview, Track
from app.schemas.incident import (
    EvidenceAssetOut,
    EventObservationOut,
    IncidentDetailOut,
    IncidentReviewOut,
    IncidentSummaryOut,
)


async def _hydrate_summary(db: AsyncSession, ev: Event) -> IncidentSummaryOut:
    cam_code: str | None = None
    if ev.camera_id is not None:
        cam_res = await db.execute(select(Camera.camera_code).where(Camera.id == ev.camera_id))
        cam_code = cam_res.scalar_one_or_none()

    track_label: str | None = None
    if ev.track_id is not None:
        trk_res = await db.execute(
            select(Track.local_track_label).where(Track.id == ev.track_id)
        )
        track_label = trk_res.scalar_one_or_none()

    assets_res = await db.execute(
        select(EvidenceAsset).where(EvidenceAsset.event_id == ev.id)
    )
    assets = list(assets_res.scalars().all())
    thumb_id = next((a.id for a in assets if a.asset_type == "snapshot"), None)
    clip_id = next((a.id for a in assets if a.asset_type in ("full_clip", "pre_clip")), None)
    face_id = next((a.id for a in assets if a.asset_type == "person_face"), None)

    return IncidentSummaryOut(
        id=ev.id,
        incident_code=ev.incident_code,
        event_category=ev.event_category,
        camera_id=ev.camera_id,
        camera_code=cam_code,
        video_id=ev.video_id,
        track_id=ev.track_id,
        local_track_label=track_label,
        rule_id=ev.rule_id,
        rule_version=ev.rule_version,
        model_version=ev.model_version,
        state=ev.state,
        review_status=ev.review_status,
        verification_status=ev.verification_status,
        uncertainty_notes=ev.uncertainty_notes,
        evidence_summary=ev.evidence_summary,
        confidence_breakdown=ev.confidence_breakdown,
        started_at=ev.started_at,
        ended_at=ev.ended_at,
        created_at=ev.created_at,
        thumbnail_url=f"/api/v1/evidence/{thumb_id}" if thumb_id else None,
        clip_url=f"/api/v1/evidence/{clip_id}" if clip_id else None,
        face_url=f"/api/v1/evidence/{face_id}" if face_id else None,
    )


async def list_incidents(
    db: AsyncSession,
    camera_id: UUID | None = None,
    event_category: str | None = None,
    review_status: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
) -> list[IncidentSummaryOut]:
    """Query candidate incidents using parameterized filters."""
    stmt = select(Event).order_by(Event.started_at.desc())
    if camera_id is not None:
        stmt = stmt.where(Event.camera_id == camera_id)
    if event_category is not None:
        stmt = stmt.where(Event.event_category == event_category)
    if review_status is not None:
        stmt = stmt.where(Event.review_status == review_status)
    if start_time is not None:
        stmt = stmt.where(Event.started_at >= start_time)
    if end_time is not None:
        stmt = stmt.where(Event.started_at <= end_time)
    stmt = stmt.limit(min(max(limit, 1), 500))
    res = await db.execute(stmt)
    events = list(res.scalars().all())
    return [await _hydrate_summary(db, ev) for ev in events]


async def get_incident_detail(
    db: AsyncSession, incident_id: UUID
) -> IncidentDetailOut:
    """Return full incident metadata, observations, evidence assets, and review history."""
    res = await db.execute(
        select(Event)
        .options(
            selectinload(Event.observations),
            selectinload(Event.evidence_assets),
            selectinload(Event.reviews),
        )
        .where(Event.id == incident_id)
    )
    ev = res.scalar_one_or_none()
    if ev is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident {incident_id} not found.",
        )

    summary = await _hydrate_summary(db, ev)
    assets_out = [
        EvidenceAssetOut(
            id=a.id,
            asset_type=a.asset_type,
            mime_type=a.mime_type,
            face_blurred=a.face_blurred,
            duration_seconds=a.duration_seconds,
            retention_until=a.retention_until,
            created_at=a.created_at,
            file_url=f"/api/v1/evidence/{a.id}",
        )
        for a in ev.evidence_assets
    ]
    return IncidentDetailOut(
        **summary.model_dump(),
        observations=[EventObservationOut.model_validate(o) for o in ev.observations],
        evidence_assets=assets_out,
        reviews=[IncidentReviewOut.model_validate(r) for r in ev.reviews],
    )


async def review_incident(
    db: AsyncSession,
    incident_id: UUID,
    action: str,
    notes: str | None = None,
    actor: AuthenticatedActor | None = None,
) -> IncidentDetailOut:
    """Record an authorized human reviewer decision on an incident."""
    res = await db.execute(select(Event).where(Event.id == incident_id))
    ev = res.scalar_one_or_none()
    if ev is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Incident {incident_id} not found.",
        )

    ev.review_status = action
    ev.state = "open" if action in ("escalated", "needs_investigation") else "closed"
    db.add(
        IncidentReview(
            event_id=ev.id,
            reviewer_id=actor.user_id if actor else None,
            action=action,
            notes=notes,
        )
    )
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action=f"incident.{action}",
            resource_type="event",
            resource_id=str(ev.id),
            details={"notes": notes},
        )
    )
    await db.commit()
    return await get_incident_detail(db, incident_id)


async def dismiss_incident(
    db: AsyncSession,
    incident_id: UUID,
    notes: str | None = None,
    actor: AuthenticatedActor | None = None,
) -> IncidentDetailOut:
    """Dismiss an incident as a false alert and close it."""
    return await review_incident(
        db=db,
        incident_id=incident_id,
        action="dismissed",
        notes=notes or "Dismissed as false alert by human reviewer.",
        actor=actor,
    )


async def get_evidence_asset_and_log(
    db: AsyncSession,
    asset_id: UUID,
    actor: AuthenticatedActor | None = None,
) -> EvidenceAsset:
    """Retrieve an EvidenceAsset and write an immutable access audit entry."""
    res = await db.execute(select(EvidenceAsset).where(EvidenceAsset.id == asset_id))
    asset = res.scalar_one_or_none()
    if asset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evidence asset {asset_id} not found.",
        )
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="evidence.accessed",
            resource_type="evidence_asset",
            resource_id=str(asset.id),
            details={"asset_type": asset.asset_type, "event_id": str(asset.event_id)},
        )
    )
    await db.commit()
    return asset
