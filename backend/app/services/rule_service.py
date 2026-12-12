"""Monitoring rule CRUD and explicit administrator approval workflow (Phase 7)."""

from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.database.base import utc_now
from app.models import AuditLog, Camera, CameraZone, MonitoringRule
from app.schemas.rule_nlp import MonitoringRuleCreate, MonitoringRuleUpdate


async def list_rules(db: AsyncSession, status_filter: str | None = None) -> list[MonitoringRule]:
    stmt = select(MonitoringRule).order_by(MonitoringRule.created_at.desc())
    if status_filter:
        stmt = stmt.where(MonitoringRule.status == status_filter)
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def get_rule_or_404(db: AsyncSession, rule_id: UUID) -> MonitoringRule:
    res = await db.execute(select(MonitoringRule).where(MonitoringRule.id == rule_id))
    rule = res.scalar_one_or_none()
    if rule is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Monitoring rule {rule_id} not found.",
        )
    return rule


async def create_draft_rule(
    db: AsyncSession,
    payload: MonitoringRuleCreate,
    actor: AuthenticatedActor | None = None,
) -> MonitoringRule:
    """Create a monitoring rule in 'draft' status (never activated automatically)."""
    if payload.camera_id is not None:
        cam = (
            await db.execute(select(Camera).where(Camera.id == payload.camera_id))
        ).scalar_one_or_none()
        if cam is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Camera {payload.camera_id} not found.",
            )

    if payload.zone_id is not None:
        zone = (
            await db.execute(select(CameraZone).where(CameraZone.id == payload.zone_id))
        ).scalar_one_or_none()
        if zone is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"CameraZone {payload.zone_id} not found.",
            )
        if payload.camera_id is not None and zone.camera_id != payload.camera_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="The selected zone does not belong to the selected camera.",
            )

    rule = MonitoringRule(
        rule_name=payload.rule_name,
        description=payload.description,
        event_type=payload.event_type,
        target_class=payload.target_class,
        camera_id=payload.camera_id,
        zone_id=payload.zone_id,
        schedule=payload.schedule.model_dump(),
        conditions=payload.conditions,
        notification_enabled=payload.notification_enabled,
        human_review_required=payload.human_review_required,
        status="draft",
        source_prompt=payload.source_prompt,
        rule_version=1,
    )
    db.add(rule)
    await db.flush()
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="rule.draft_created",
            resource_type="monitoring_rule",
            resource_id=str(rule.id),
            details={"event_type": rule.event_type, "rule_name": rule.rule_name},
        )
    )
    await db.commit()
    await db.refresh(rule)
    return rule


async def activate_rule(
    db: AsyncSession, rule_id: UUID, actor: AuthenticatedActor | None = None
) -> MonitoringRule:
    """Explicit administrator approval required before a rule becomes active."""
    rule = await get_rule_or_404(db, rule_id)
    rule.status = "active"
    rule.approved_at = utc_now()
    rule.approved_by = actor.user_id if actor is not None else None
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="rule.activated",
            resource_type="monitoring_rule",
            resource_id=str(rule.id),
            details={"rule_name": rule.rule_name, "rule_version": rule.rule_version},
        )
    )
    await db.commit()
    await db.refresh(rule)
    return rule


async def update_rule(
    db: AsyncSession,
    rule_id: UUID,
    payload: MonitoringRuleUpdate,
    actor: AuthenticatedActor | None = None,
) -> MonitoringRule:
    rule = await get_rule_or_404(db, rule_id)
    data = payload.model_dump(exclude_unset=True)
    requested_status = data.pop("status", None)
    changed_fields = bool(data)
    if requested_status is not None:
        rule.status = requested_status
    if "schedule" in data and data["schedule"] is not None:
        rule.schedule = payload.schedule.model_dump()  # type: ignore[union-attr]
        data.pop("schedule")
    for k, v in data.items():
        setattr(rule, k, v)
    if changed_fields:
        rule.rule_version += 1
        if rule.status == "active":
            rule.status = "draft"
        rule.approved_at = None
        rule.approved_by = None
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="rule.updated",
            resource_type="monitoring_rule",
            resource_id=str(rule.id),
            details={
                "updated_fields": list(payload.model_dump(exclude_unset=True).keys()),
                "requires_reapproval": changed_fields,
            },
        )
    )
    await db.commit()
    await db.refresh(rule)
    return rule


async def delete_rule(
    db: AsyncSession, rule_id: UUID, actor: AuthenticatedActor | None = None
) -> None:
    rule = await get_rule_or_404(db, rule_id)
    name = rule.rule_name
    await db.delete(rule)
    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="rule.deleted",
            resource_type="monitoring_rule",
            resource_id=str(rule_id),
            details={"rule_name": name},
        )
    )
    await db.commit()
