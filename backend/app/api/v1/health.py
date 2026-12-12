"""Health, system status, and overview endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.models import AuditLog
from app.schemas.system import (
    HealthResponse,
    OverviewMetricsResponse,
    SystemSettingsResponse,
    SystemSettingsUpdate,
    SystemStatusResponse,
)
from app.services import system_service
from app.services.detection_service import detection_manager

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
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SystemStatusResponse:
    """Return runtime capabilities, subsystem statuses, and phase readiness."""
    return await system_service.get_system_status(db=db, settings=settings)


@router.get("/overview", response_model=OverviewMetricsResponse)
async def dashboard_overview(
    db: AsyncSession = Depends(get_db),
) -> OverviewMetricsResponse:
    """Return live aggregated metrics from PostgreSQL for the overview page."""
    return await system_service.get_overview_metrics(db=db)


@router.get("/system/settings", response_model=SystemSettingsResponse)
async def get_system_settings(
    settings: Settings = Depends(get_settings),
) -> SystemSettingsResponse:
    """Return active detection thresholds, retention policy, and privacy settings."""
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


@router.patch("/system/settings", response_model=SystemSettingsResponse)
async def update_system_settings(
    payload: SystemSettingsUpdate,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SystemSettingsResponse:
    """Update runtime thresholds and retention policy (admin-only)."""
    updates = payload.model_dump(exclude_unset=True)
    if "detector_confidence_threshold" in updates:
        settings.DETECTOR_CONFIDENCE_THRESHOLD = float(updates["detector_confidence_threshold"])
        provider = detection_manager.get_provider()
        if hasattr(provider, "confidence_threshold"):
            provider.confidence_threshold = settings.DETECTOR_CONFIDENCE_THRESHOLD
    if "target_inference_fps" in updates:
        settings.TARGET_INFERENCE_FPS = int(updates["target_inference_fps"])
    if "event_dedup_window_seconds" in updates:
        settings.EVENT_DEDUP_WINDOW_SECONDS = int(updates["event_dedup_window_seconds"])
    if "evidence_retention_days" in updates:
        settings.EVIDENCE_RETENTION_DAYS = int(updates["evidence_retention_days"])
    if "face_blur_thumbnails" in updates:
        settings.FACE_BLUR_THUMBNAILS = bool(updates["face_blur_thumbnails"])

    db.add(
        AuditLog(
            actor_id=actor.user_id,
            actor_label=actor.email,
            action="system.settings_updated",
            resource_type="system_settings",
            details=updates,
        )
    )
    await db.commit()
    return await get_system_settings(settings=settings)
