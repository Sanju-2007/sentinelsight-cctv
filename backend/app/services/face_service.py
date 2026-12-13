"""Pluggable face detection manager & model_registry sync (detection-only)."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models import ModelRegistry
from app.providers.face_detectors import (
    FaceDetectionBox,
    FaceDetectorHealth,
    FaceDetectorProvider,
    RetinaFaceSCRFDDetector,
)


class FaceDetectorManager:
    """Holds the active SCRFD/RetinaFace detection provider (zero recognition vectors)."""

    def __init__(self) -> None:
        settings = get_settings()
        allow_nc = settings.ALLOW_NON_COMMERCIAL_MODELS or (
            settings.APP_ENV.lower() not in {"production", "prod", "staging"}
        )
        self._provider: FaceDetectorProvider = RetinaFaceSCRFDDetector(
            model_id=settings.FACE_DETECTOR_MODEL_ID,
            model_path=settings.FACE_DETECTOR_MODEL_PATH,
            confidence_threshold=settings.FACE_DETECTOR_CONFIDENCE_THRESHOLD,
            device=settings.COMPUTE_DEVICE,
            model_revision=settings.FACE_DETECTOR_MODEL_REVISION,
            expected_sha256=settings.FACE_DETECTOR_SHA256,
            allow_non_commercial=allow_nc,
        )

    def set_provider(self, provider: FaceDetectorProvider) -> None:
        self._provider = provider

    def get_provider(self) -> FaceDetectorProvider:
        return self._provider

    def is_ready(self) -> bool:
        return self._provider.is_ready()

    def load(self) -> FaceDetectorHealth:
        return self._provider.load()

    def health(self) -> FaceDetectorHealth:
        return self._provider.health()

    def detect(
        self, frame_bgr, confidence_threshold: float | None = None
    ) -> list[FaceDetectionBox]:
        return self._provider.detect(frame_bgr, confidence_threshold=confidence_threshold)


face_detector_manager = FaceDetectorManager()


async def sync_face_detector_registry(db: AsyncSession) -> None:
    """Upsert active face detector metadata in PostgreSQL model_registry."""
    h = face_detector_manager.health()
    res = await db.execute(
        select(ModelRegistry).where(
            ModelRegistry.task_type == "face_detection",
            ModelRegistry.version == h.version,
        )
    )
    row = res.scalar_one_or_none()
    if row is None:
        db.add(
            ModelRegistry(
                name=h.name,
                task_type="face_detection",
                provider=h.provider,
                version=h.version,
                device=h.device,
                status=h.status,
                is_experimental=False,
                license_name=h.license_name,
                avg_latency_ms=h.avg_latency_ms,
                notes=h.detail,
            )
        )
    else:
        row.name = h.name
        row.provider = h.provider
        row.device = h.device
        row.status = h.status
        row.license_name = h.license_name
        row.avg_latency_ms = h.avg_latency_ms
        row.notes = h.detail
    await db.commit()
