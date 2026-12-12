"""Export Base and all ORM models for Alembic discovery."""

from app.database.base import Base
from app.models.auth import Role, User
from app.models.camera import Camera, CameraZone
from app.models.incident import (
    AuditLog,
    Event,
    EventObservation,
    EvidenceAsset,
    IncidentReview,
    Notification,
)
from app.models.rule import ModelRegistry, MonitoringRule
from app.models.tracking import Detection, Track
from app.models.video import UploadedVideo

__all__ = [
    "Base",
    "Role",
    "User",
    "Camera",
    "CameraZone",
    "MonitoringRule",
    "ModelRegistry",
    "Track",
    "Detection",
    "UploadedVideo",
    "Event",
    "EventObservation",
    "EvidenceAsset",
    "IncidentReview",
    "Notification",
    "AuditLog",
]
