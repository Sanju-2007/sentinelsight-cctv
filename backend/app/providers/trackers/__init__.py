"""Pluggable object tracker package exports (Phase 4)."""

from app.providers.trackers.base import (
    ObjectTrackerProvider,
    TrackedObject,
    TrackerConfig,
)
from app.providers.trackers.bytetrack import ByteTrackProvider

__all__ = [
    "ByteTrackProvider",
    "ObjectTrackerProvider",
    "TrackedObject",
    "TrackerConfig",
]
