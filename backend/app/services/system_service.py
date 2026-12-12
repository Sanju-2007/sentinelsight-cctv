"""System health inspection, RBAC role seeding, and overview queries."""

import importlib.util
import os
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import REPO_ROOT, Settings
from app.models import (
    AuditLog,
    Camera,
    Event,
    ModelRegistry,
    MonitoringRule,
    Notification,
    Role,
    Track,
    UploadedVideo,
)
from app.services.activity_service import activity_manager
from app.services.detection_service import detection_manager
from app.services.ingestion_service import ingestion_manager
from app.schemas.system import (
    CameraSummaryItem,
    ComponentHealth,
    HealthResponse,
    OverviewMetricsResponse,
    PhaseReadiness,
    RuntimeCapabilities,
    SystemStatusResponse,
)

DEFAULT_ROLES = [
    {
        "name": "admin",
        "description": "Full platform, camera, rule approval, and system configuration access.",
        "permissions": ["*"],
    },
    {
        "name": "reviewer",
        "description": "Authorized to inspect evidence, review/dismiss incidents, and add notes.",
        "permissions": ["incidents:read", "incidents:review", "evidence:read"],
    },
    {
        "name": "operator",
        "description": "Authorized to monitor live feeds and draft monitoring rules.",
        "permissions": ["cameras:read", "incidents:read", "rules:draft"],
    },
    {
        "name": "viewer",
        "description": "Read-only dashboard access without raw evidence export.",
        "permissions": ["dashboard:read"],
    },
]

PHASE_ROADMAP = [
    PhaseReadiness(
        phase=1,
        name="Foundation",
        status="implemented",
        summary="FastAPI backend, PostgreSQL 14-table schema, Alembic migrations, Docker config, and White/Blue/Black dashboard.",
    ),
    PhaseReadiness(
        phase=2,
        name="CCTV Ingestion",
        status="implemented",
        summary="Video uploads, OpenCV decoding, frame extraction, bounded queues, and RTSP reconnection.",
    ),
    PhaseReadiness(
        phase=3,
        name="Object Detection",
        status="implemented",
        summary="Pluggable RT-DETRv2 (Apache-2.0) detector interface, class mapping, and PostgreSQL detections.",
    ),
    PhaseReadiness(
        phase=4,
        name="Person Tracking",
        status="implemented",
        summary="Pluggable ByteTrack Kalman tracker assigning camera-local temporary IDs (Person #101+) and trajectories.",
    ),
    PhaseReadiness(
        phase=5,
        name="Activity Recognition",
        status="implemented",
        summary="Temporal activity state machine, camera ROI zones, optional RTMPose ONNX & experimental VideoMAE, and CVAT training scripts.",
    ),
    PhaseReadiness(
        phase=6,
        name="Event & Evidence Engine",
        status="implemented",
        summary="Temporal state-machine event rules, deduplication, face-blurred snapshots, MP4 evidence clips, notifications, and human review.",
    ),
    PhaseReadiness(
        phase=7,
        name="NLP Interface",
        status="implemented",
        summary="Schema-validated natural-language rule drafting, admin approval workflow, and parameterized PostgreSQL incident search.",
    ),
    PhaseReadiness(
        phase=8,
        name="Complete Dashboard & Security",
        status="implemented",
        summary="Auth/RBAC sessions, live notification popover, threshold/retention settings, and complete 7-page dashboard.",
    ),
    PhaseReadiness(
        phase=9,
        name="Testing & Optimization",
        status="implemented",
        summary="Detector/tracker benchmarking, Pytest integration suite, Vitest UI tests, and Playwright E2E verification.",
    ),
]


async def ensure_default_roles(db: AsyncSession) -> None:
    """Idempotently seed baseline RBAC roles if absent."""
    existing_result = await db.execute(select(Role.name))
    existing_names = set(existing_result.scalars().all())
    added = False
    for role_def in DEFAULT_ROLES:
        if role_def["name"] not in existing_names:
            db.add(Role(**role_def))
            added = True
    if added:
        await db.commit()


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else REPO_ROOT / path


def check_storage_health(settings: Settings) -> ComponentHealth:
    """Verify local storage directories exist and are writable."""
    try:
        storage_root = _resolve_path(settings.STORAGE_ROOT)
        storage_root.mkdir(parents=True, exist_ok=True)
        if not os.access(storage_root, os.W_OK):
            return ComponentHealth(
                name="storage",
                status="degraded",
                detail=f"Storage directory {storage_root} is not writable.",
            )
        return ComponentHealth(
            name="storage",
            status="healthy",
            detail=f"Local development storage writable at {storage_root}.",
        )
    except OSError as exc:
        return ComponentHealth(
            name="storage",
            status="unavailable",
            detail=f"Storage initialization failed: {exc}",
        )


async def check_database_health(db: AsyncSession) -> ComponentHealth:
    """Run a live SELECT 1 check against PostgreSQL."""
    try:
        await db.execute(text("SELECT 1"))
        return ComponentHealth(
            name="postgresql",
            status="healthy",
            detail="Connected to PostgreSQL and responding to queries.",
        )
    except Exception as exc:  # pragma: no cover - verified via integration error test
        return ComponentHealth(
            name="postgresql",
            status="unavailable",
            detail=f"Database connection error: {type(exc).__name__}",
        )


def inspect_runtime_capabilities(settings: Settings) -> RuntimeCapabilities:
    """Report actual installed libraries and hardware capabilities honestly."""
    torch_spec = importlib.util.find_spec("torch")
    cv2_spec = importlib.util.find_spec("cv2")
    cuda_available = False

    if torch_spec is not None:
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    return RuntimeCapabilities(
        python_version=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        compute_device=settings.COMPUTE_DEVICE,
        cuda_available=cuda_available,
        ffmpeg_available=shutil.which("ffmpeg") is not None,
        opencv_available=cv2_spec is not None,
        torch_available=torch_spec is not None,
        llm_provider=settings.LLM_PROVIDER,
    )


async def get_health_status(db: AsyncSession, settings: Settings) -> HealthResponse:
    """Build health payload for GET /api/v1/health."""
    db_health = await check_database_health(db)
    storage_health = check_storage_health(settings)
    overall = (
        "healthy"
        if db_health.status == "healthy" and storage_health.status == "healthy"
        else "degraded"
    )
    return HealthResponse(
        status=overall,
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.APP_ENV,
        timestamp_utc=datetime.now(timezone.utc),
        database=db_health,
        storage=storage_health,
    )


async def get_system_status(
    db: AsyncSession, settings: Settings
) -> SystemStatusResponse:
    """Build detailed subsystem & hardware readiness payload."""
    db_health = await check_database_health(db)
    storage_health = check_storage_health(settings)
    runtime = inspect_runtime_capabilities(settings)

    active_workers = ingestion_manager.active_count()
    ingestion_health = (
        ComponentHealth(
            name="video_ingestion",
            status="healthy",
            detail=f"OpenCV ingestion ready ({active_workers} active stream worker(s)).",
        )
        if runtime.opencv_available
        else ComponentHealth(
            name="video_ingestion",
            status="unavailable",
            detail="OpenCV is not installed; video decoding unavailable.",
        )
    )

    det_health = detection_manager.health()
    det_component_status = (
        "healthy"
        if det_health.status == "ready"
        else "not_configured"
        if det_health.status == "not_loaded"
        else "unavailable"
    )

    pose_h = activity_manager.pose_health()
    action_h = activity_manager.action_health()
    pose_status = (
        "healthy"
        if pose_h.status == "ready"
        else "not_configured"
        if pose_h.status == "not_loaded"
        else "unavailable"
    )
    action_status = (
        "healthy"
        if action_h.status == "ready"
        else "not_configured"
        if action_h.status == "not_loaded"
        else "unavailable"
    )

    components = [
        db_health,
        storage_health,
        ingestion_health,
        ComponentHealth(
            name="object_detector",
            status=det_component_status,
            detail=f"{det_health.name} ({det_health.license_name}): {det_health.detail}",
        ),
        ComponentHealth(
            name="person_tracker",
            status="healthy",
            detail=(
                "ByteTrack camera-local tracker ready "
                f"(cross-camera matching: {'enabled' if settings.TRACKER_CROSS_CAMERA_MATCHING else 'disabled'})."
            ),
        ),
        ComponentHealth(
            name="pose_estimator",
            status=pose_status,
            detail=f"{pose_h.name}: {pose_h.detail}",
        ),
        ComponentHealth(
            name="action_recognition",
            status=action_status,
            detail=f"{action_h.name} (experimental={action_h.is_experimental}): {action_h.detail}",
        ),
        ComponentHealth(
            name="event_engine",
            status="healthy",
            detail="Temporal event engine and evidence collector active (operates independently of LLM).",
        ),
        ComponentHealth(
            name="nlp_engine",
            status="healthy"
            if (settings.LLM_PROVIDER == "openai_compatible" and settings.LLM_BASE_URL)
            else "degraded",
            detail=(
                f"LLM provider '{settings.LLM_PROVIDER}' active."
                if (settings.LLM_PROVIDER == "openai_compatible" and settings.LLM_BASE_URL)
                else "External LLM not configured; deterministic schema-validated parser active and existing rules run independently."
            ),
        ),
    ]

    overall = "healthy" if db_health.status == "healthy" else "degraded"
    return SystemStatusResponse(
        status=overall,
        timestamp_utc=datetime.now(timezone.utc),
        display_timezone=settings.DISPLAY_TIMEZONE,
        runtime=runtime,
        components=components,
        phases=PHASE_ROADMAP,
    )


async def get_overview_metrics(db: AsyncSession) -> OverviewMetricsResponse:
    """Query live operational metrics from PostgreSQL for the dashboard."""
    cameras_result = await db.execute(
        select(Camera).order_by(Camera.created_at.desc())
    )
    cameras = list(cameras_result.scalars().all())

    for c in cameras:
        worker = ingestion_manager.get_worker(c.id)
        if worker is not None:
            c.status = worker.status
            c.last_error = worker.last_error
            if worker.last_frame_at_utc is not None:
                c.last_heartbeat_at = worker.last_frame_at_utc

    connected_count = sum(1 for c in cameras if c.status == "connected")
    reconnecting_count = sum(1 for c in cameras if c.status == "reconnecting")
    disconnected_count = sum(
        1 for c in cameras if c.status not in ("connected", "reconnecting")
    )
    total_videos = (await db.scalar(select(func.count(UploadedVideo.id)))) or 0

    active_tracks = (
        await db.scalar(select(func.count(Track.id)).where(Track.is_active.is_(True)))
    ) or 0
    pending_events = (
        await db.scalar(
            select(func.count(Event.id)).where(Event.review_status == "pending_review")
        )
    ) or 0
    unread_notifications = (
        await db.scalar(
            select(func.count(Notification.id)).where(Notification.is_read.is_(False))
        )
    ) or 0
    active_rules = (
        await db.scalar(
            select(func.count(MonitoringRule.id)).where(
                MonitoringRule.status == "active"
            )
        )
    ) or 0
    registered_models = (await db.scalar(select(func.count(ModelRegistry.id)))) or 0

    audit_result = await db.execute(
        select(AuditLog).order_by(AuditLog.created_at.desc()).limit(10)
    )
    audits = [
        {
            "id": str(a.id),
            "actor_label": a.actor_label,
            "action": a.action,
            "resource_type": a.resource_type,
            "resource_id": a.resource_id,
            "created_at": a.created_at.isoformat(),
        }
        for a in audit_result.scalars().all()
    ]

    return OverviewMetricsResponse(
        total_cameras=len(cameras),
        connected_cameras=connected_count,
        reconnecting_cameras=reconnecting_count,
        disconnected_cameras=disconnected_count,
        total_videos=total_videos,
        active_tracks=active_tracks,
        events_requiring_review=pending_events,
        unread_notifications=unread_notifications,
        active_rules=active_rules,
        registered_models=registered_models,
        cameras=[
            CameraSummaryItem(
                id=str(c.id),
                camera_code=c.camera_code,
                name=c.name,
                location=c.location,
                stream_type=c.stream_type,
                status=c.status,
                is_enabled=c.is_enabled,
                fps_target=c.fps_target,
                last_heartbeat_at=c.last_heartbeat_at,
                last_error=c.last_error,
            )
            for c in cameras
        ],
        recent_audit_events=audits,
    )
