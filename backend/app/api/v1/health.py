"""Health, system status, and overview endpoints."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.system import (
    AuditLogEntry,
    HealthResponse,
    OverviewMetricsResponse,
    SystemSettingsResponse,
    SystemSettingsUpdate,
    SystemStatusResponse,
)
from app.services import system_service

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Return service, database, and storage health."""
    return await system_service.get_health_status(db=db, settings=settings)


@router.get("/system/status", response_model=SystemStatusResponse)
async def system_status(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SystemStatusResponse:
    """Return runtime capabilities, subsystem statuses, and phase readiness."""
    return await system_service.get_system_status(db=db, settings=settings)


@router.get("/overview", response_model=OverviewMetricsResponse)
async def dashboard_overview(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> OverviewMetricsResponse:
    """Return live aggregated metrics from PostgreSQL for the overview page."""
    return await system_service.get_overview_metrics(db=db)


def _build_settings_response(settings: Settings) -> SystemSettingsResponse:
    return SystemSettingsResponse(
        detector_confidence_threshold=settings.DETECTOR_CONFIDENCE_THRESHOLD,
        target_inference_fps=settings.TARGET_INFERENCE_FPS,
        event_dedup_window_seconds=settings.EVENT_DEDUP_WINDOW_SECONDS,
        pre_event_seconds=settings.PRE_EVENT_SECONDS,
        post_event_seconds=settings.POST_EVENT_SECONDS,
        evidence_retention_days=settings.EVIDENCE_RETENTION_DAYS,
        face_blur_thumbnails=settings.FACE_BLUR_THUMBNAILS,
        auth_required=settings.AUTH_REQUIRED,
    )


@router.get("/system/settings", response_model=SystemSettingsResponse)
async def get_system_settings(
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SystemSettingsResponse:
    """Return active detection thresholds, retention policy, and privacy settings."""
    await system_service.load_persisted_runtime_settings(db, settings)
    return _build_settings_response(settings)


@router.patch("/system/settings", response_model=SystemSettingsResponse)
async def update_system_settings(
    payload: SystemSettingsUpdate,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SystemSettingsResponse:
    """Update and persist runtime thresholds and retention policy in PostgreSQL (admin-only)."""
    updates = payload.model_dump(exclude_unset=True)
    await system_service.save_runtime_settings(db, settings, updates, actor=actor)
    return _build_settings_response(settings)


@router.get("/system/audit-logs", response_model=list[AuditLogEntry])
async def get_audit_logs(
    action_prefix: str | None = Query(default=None, max_length=64),
    resource_type: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> list[AuditLogEntry]:
    """List immutable security and evidence-access audit logs (admin/reviewer only)."""
    rows = await system_service.list_audit_logs(
        db=db,
        action_prefix=action_prefix,
        resource_type=resource_type,
        limit=limit,
        offset=offset,
    )
    return [AuditLogEntry.model_validate(r) for r in rows]
