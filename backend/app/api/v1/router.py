"""Versioned API v1 router."""

from fastapi import APIRouter

from app.api.v1 import (
    auth,
    cameras,
    detections,
    evidence,
    health,
    incidents,
    models,
    nlp,
    notifications,
    rules,
    tracks,
    videos,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(auth.router)
api_router.include_router(health.router)
api_router.include_router(cameras.router)
api_router.include_router(videos.router)
api_router.include_router(models.router)
api_router.include_router(detections.router)
api_router.include_router(tracks.router)
api_router.include_router(incidents.router)
api_router.include_router(evidence.router)
api_router.include_router(notifications.router)
api_router.include_router(rules.router)
api_router.include_router(nlp.router)
