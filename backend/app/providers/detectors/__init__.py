"""Pluggable object detector package exports."""

from app.providers.detectors.base import (
    DetectionBox,
    DetectorHealth,
    DetectorUnavailableError,
    ObjectDetectorProvider,
)
from app.providers.detectors.rtdetrv2 import RTDetrV2Detector

__all__ = [
    "DetectionBox",
    "DetectorHealth",
    "DetectorUnavailableError",
    "ObjectDetectorProvider",
    "RTDetrV2Detector",
]
