"""Monitoring rules CRUD and administrator activation endpoints (Phase 7)."""

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.schemas.rule_nlp import (
    MonitoringRuleCreate,
    MonitoringRuleOut,
    MonitoringRuleUpdate,
)
from app.services import rule_service

router = APIRouter(prefix="/rules", tags=["rules"])


@router.get("", response_model=list[MonitoringRuleOut])
async def list_rules(
    status_filter: str | None = Query(default=None, alias="status"),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[MonitoringRuleOut]:
    rows = await rule_service.list_rules(db, status_filter=status_filter)
    return [MonitoringRuleOut.model_validate(r) for r in rows]


@router.post("/draft", response_model=MonitoringRuleOut, status_code=status.HTTP_201_CREATED)
async def create_draft_rule(
    payload: MonitoringRuleCreate,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> MonitoringRuleOut:
    rule = await rule_service.create_draft_rule(db, payload, actor=actor)
    return MonitoringRuleOut.model_validate(rule)


@router.post("/{rule_id}/activate", response_model=MonitoringRuleOut)
async def activate_rule(
    rule_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> MonitoringRuleOut:
    rule = await rule_service.activate_rule(db, rule_id, actor=actor)
    return MonitoringRuleOut.model_validate(rule)


@router.patch("/{rule_id}", response_model=MonitoringRuleOut)
async def update_rule(
    rule_id: UUID,
    payload: MonitoringRuleUpdate,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> MonitoringRuleOut:
    rule = await rule_service.update_rule(db, rule_id, payload, actor=actor)
    return MonitoringRuleOut.model_validate(rule)


@router.delete("/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_rule(
    rule_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await rule_service.delete_rule(db, rule_id, actor=actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
