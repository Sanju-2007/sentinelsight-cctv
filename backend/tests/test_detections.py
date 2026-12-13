"""Tests for Phase 3 pluggable object detection, model registry, and bounding boxes."""

import asyncio
from pathlib import Path

import cv2
import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.providers.detectors import DetectionBox, DetectorHealth, RTDetrV2Detector
from app.services.detection_service import detection_manager
from app.services.ingestion_service import ingestion_manager


class DeterministicFixtureDetector:
    """Explicit test-fixture detector implementing ObjectDetectorProvider."""

    name = "Fixture Detector"
    provider = "test_fixture"
    version = "fixture-v1"
    license_name = "MIT"

    def __init__(self) -> None:
        self._ready = True

    def load(self) -> DetectorHealth:
        self._ready = True
        return self.health()

    def is_ready(self) -> bool:
        return self._ready

    def health(self) -> DetectorHealth:
        return DetectorHealth(
            name=self.name,
            provider=self.provider,
            version=self.version,
            license_name=self.license_name,
            device="cpu",
            status="ready" if self._ready else "not_loaded",
            avg_latency_ms=4.5,
            detail="Deterministic test fixture detector.",
            supported_classes=["PERSON", "BAG", "PRODUCT"],
        )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        h, w = frame_bgr.shape[:2]
        boxes = [
            DetectionBox(
                class_name="PERSON",
                raw_label="person",
                confidence=0.91,
                bbox_xyxy=(20.0, 20.0, float(w // 2), float(h - 20)),
                model_version=self.version,
            ),
            DetectionBox(
                class_name="BAG",
                raw_label="handbag",
                confidence=0.76,
                bbox_xyxy=(float(w // 2), 60.0, float(w - 20), float(h - 30)),
                model_version=self.version,
            ),
        ]
        if confidence_threshold is not None:
            boxes = [b for b in boxes if b.confidence >= confidence_threshold]
        return boxes


def _create_sample_mp4(path: Path, frames: int = 8) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (320, 240)
    )
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.full((240, 320, 3), 255, dtype=np.uint8)
            cv2.rectangle(img, (30 + idx * 10, 40), (110 + idx * 10, 200), (216, 78, 29), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


@pytest.mark.asyncio
async def test_models_health_and_503_when_detector_not_loaded(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Unloaded detector must report not_loaded and refuse to fabricate detections."""
    original_provider = detection_manager.get_provider()
    unloaded = RTDetrV2Detector(model_id="PekingU/rtdetr_v2_r18vd", device="cpu")
    detection_manager.set_provider(unloaded)

    try:
        health_resp = await client.get("/api/v1/models/health")
        assert health_resp.status_code == 200
        h = health_resp.json()
        assert h["status"] == "not_loaded"
        assert h["license_name"] == "Apache-2.0"

        models_resp = await client.get("/api/v1/models")
        assert models_resp.status_code == 200
        assert len(models_resp.json()) >= 1

        mp4 = _create_sample_mp4(tmp_path / "unloaded_test.mp4")
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("unloaded_test.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        detect_resp = await client.post(
            f"/api/v1/videos/{vid_id}/detect", json={"sample_count": 2}
        )
        assert detect_resp.status_code == 503
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_provider)


@pytest.mark.asyncio
async def test_video_detection_persistence_filtering_and_annotated_frame(
    client: AsyncClient, db_session: AsyncSession, tmp_path: Path
) -> None:
    """Running detection on an uploaded video must persist detections and annotate frames."""
    original_provider = detection_manager.get_provider()
    detection_manager.set_provider(DeterministicFixtureDetector())

    try:
        mp4 = _create_sample_mp4(tmp_path / "detect_test.mp4", frames=8)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("detect_test.mp4", f, "video/mp4")},
            )
        assert up.status_code == 201
        vid_id = up.json()["id"]

        det_resp = await client.post(
            f"/api/v1/videos/{vid_id}/detect",
            json={"sample_count": 3, "confidence_threshold": 0.5},
        )
        assert det_resp.status_code == 200
        data = det_resp.json()
        assert data["frames_analyzed"] == 3
        assert data["detections_saved"] == 6
        assert data["model_version"] == "fixture-v1"

        query_person = await client.get(
            f"/api/v1/detections?video_id={vid_id}&class_name=PERSON&min_confidence=0.85"
        )
        assert query_person.status_code == 200
        assert len(query_person.json()) == 3

        from uuid import UUID
        from app.services import detection_service

        frame0_rows = await detection_service.list_detections(
            db=db_session, video_id=UUID(vid_id), frame_index=0
        )
        assert len(frame0_rows) == 2
        assert all(d.frame_index == 0 for d in frame0_rows)

        annotated = await client.get(f"/api/v1/videos/{vid_id}/frames/0?annotate=true")
        assert annotated.status_code == 200
        assert annotated.headers["content-type"] == "image/jpeg"
        assert len(annotated.content) > 500

        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_provider)


@pytest.mark.asyncio
async def test_camera_live_snapshot_detection(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Detect objects on an active camera's latest ingested frame and persist rows."""
    original_provider = detection_manager.get_provider()
    detection_manager.set_provider(DeterministicFixtureDetector())

    try:
        mp4 = _create_sample_mp4(tmp_path / "cam_detect.mp4", frames=12)
        cam_resp = await client.post(
            "/api/v1/cameras",
            json={
                "camera_code": "CAM-DET-01",
                "name": "Detection Camera",
                "location": "Aisle 2",
                "stream_type": "upload",
                "fps_target": 5,
            },
        )
        cam_id = cam_resp.json()["id"]

        with mp4.open("rb") as f:
            vid_resp = await client.post(
                "/api/v1/videos/upload",
                data={"camera_id": cam_id},
                files={"file": ("cam_detect.mp4", f, "video/mp4")},
            )
        vid_id = vid_resp.json()["id"]

        await client.post(
            f"/api/v1/cameras/{cam_id}/ingestion/start",
            json={"video_id": vid_id, "loop_video": True, "detect_objects": True},
        )

        for _ in range(25):
            st = (await client.get(f"/api/v1/cameras/{cam_id}/ingestion/status")).json()
            if st["frames_ingested"] >= 1:
                break
            await asyncio.sleep(0.1)

        snap_det = await client.post(f"/api/v1/cameras/{cam_id}/detect-snapshot")
        assert snap_det.status_code == 200
        rows = snap_det.json()
        assert len(rows) == 2
        assert {r["class_name"] for r in rows} == {"PERSON", "BAG"}

        await client.post(f"/api/v1/cameras/{cam_id}/ingestion/stop")
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        ingestion_manager.stop_all()
        detection_manager.set_provider(original_provider)


def test_rtdetrv2_handles_invalid_checkpoint_path_gracefully() -> None:
    """Invalid model path must mark detector unavailable rather than raising unhandled errors."""
    detector = RTDetrV2Detector(model_id="/nonexistent/local/rtdetr_checkpoint", device="cpu")
    health = detector.load()
    assert health.status == "unavailable"
    assert not detector.is_ready()
