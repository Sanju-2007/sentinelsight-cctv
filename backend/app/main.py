"""FastAPI application entrypoint for SentinelSight AI CCTV Platform."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import DEFAULT_DEV_SECRET_KEY, get_settings
from app.database.session import async_session_factory, engine
from app.services.activity_service import sync_activity_models_registry
from app.services.detection_service import detection_manager, sync_detector_registry
from app.services.face_service import face_detector_manager, sync_face_detector_registry
from app.services.ingestion_service import ingestion_manager
from app.services.system_service import (
    ensure_default_roles,
    load_persisted_runtime_settings,
)
from app.services.tracking_service import sync_tracker_registry


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize local storage, seed baseline roles, and clean up on shutdown."""
    settings = get_settings()
    sec_log = logging.getLogger("sentinelsight.security")
    if settings.SECRET_KEY == DEFAULT_DEV_SECRET_KEY:
        sec_log.warning(
            "Using default development SECRET_KEY; set a unique SECRET_KEY before production."
        )
    if not settings.AUTH_REQUIRED:
        sec_log.warning(
            "AUTH_REQUIRED=false (development mode); enable AUTH_REQUIRED=true before production."
        )
    settings.ensure_storage_dirs()
    if settings.DETECTOR_AUTO_LOAD:
        detection_manager.load()
    if settings.FACE_DETECTOR_AUTO_LOAD:
        face_detector_manager.load()
    try:
        async with async_session_factory() as session:
            await ensure_default_roles(session)
            await load_persisted_runtime_settings(session, settings)
            await sync_detector_registry(session)
            await sync_tracker_registry(session)
            await sync_activity_models_registry(session)
            await sync_face_detector_registry(session)
    except Exception as exc:
        sec_log.warning("Startup database sync skipped (DB unavailable): %s", exc)
    yield
    ingestion_manager.stop_all()
    await engine.dispose()


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Modular, privacy-first intelligent CCTV surveillance API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(api_router)
    return application


app = create_app()
