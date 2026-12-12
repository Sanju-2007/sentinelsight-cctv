"""Tests for Phase 4 ByteTrack person tracking, occlusion recovery, and trajectory persistence."""

import asyncio
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from httpx import AsyncClient

from app.core.config import REPO_ROOT
from app.providers.detectors import DetectionBox, DetectorHealth
from app.providers.trackers import ByteTrackProvider, TrackerConfig
from app.services import video_tracking_stream
from app.services.detection_service import detection_manager
from app.services.ingestion_service import ingestion_manager

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.tracking.evaluation import evaluate_id_switches  # noqa: E402


class MovingPersonDetector:
    """Deterministic fixture detector tracking a moving rectangle across frames."""

    name = "Moving Fixture Detector"
    provider = "test_fixture"
    version = "moving-fixture-v1"
    license_name = "MIT"

    def load(self) -> DetectorHealth:
        return self.health()

    def is_ready(self) -> bool:
        return True

    def health(self) -> DetectorHealth:
        return DetectorHealth(
            name=self.name,
            provider=self.provider,
            version=self.version,
            license_name=self.license_name,
            device="cpu",
            status="ready",
            avg_latency_ms=3.0,
            detail="Deterministic moving person fixture.",
            supported_classes=["PERSON", "BAG"],
        )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        # Locate the blue rectangle drawn by _create_moving_person_mp4
        mask = (frame_bgr[:, :, 0] > 180) & (frame_bgr[:, :, 2] < 80)
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return []
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        return [
            DetectionBox(
                class_name="PERSON",
                raw_label="person",
                confidence=0.92,
                bbox_xyxy=(x1, y1, x2, y2),
                model_version=self.version,
            )
        ]


def _create_moving_person_mp4(path: Path, frames: int = 12) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (320, 240)
    )
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.full((240, 320, 3), 255, dtype=np.uint8)
            x = 20 + idx * 14
            cv2.rectangle(img, (x, 50), (x + 48, 190), (216, 78, 29), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_bytetrack_assigns_101_maintains_id_and_recovers_occlusion() -> None:
    """ByteTrack must start at Person #101, survive brief occlusion/low-conf dip, and count interruptions."""
    tracker = ByteTrackProvider(
        TrackerConfig(
            track_high_thresh=0.50,
            track_low_thresh=0.15,
            new_track_thresh=0.55,
            match_thresh=0.20,
            track_buffer=10,
        )
    )

    # Frame 1 & 2: normal high-confidence person moving right
    t1 = tracker.update(
        [DetectionBox("PERSON", "person", 0.90, (20, 40, 70, 180), "v1")]
    )
    assert len(t1) == 1
    assert t1[0].local_track_label == "Person #101"

    t2 = tracker.update(
        [DetectionBox("PERSON", "person", 0.88, (30, 40, 80, 180), "v1")]
    )
    assert t2[0].local_track_label == "Person #101"

    # Frame 3: full occlusion (0 detections)
    t3 = tracker.update([])
    assert t3 == []

    # Frame 4: partial reappearance with low confidence (0.28) — ByteTrack Stage 2 recovers Person #101!
    t4 = tracker.update(
        [DetectionBox("PERSON", "person", 0.28, (46, 40, 96, 180), "v1")]
    )
    assert len(t4) == 1
    assert t4[0].local_track_label == "Person #101"
    assert t4[0].interruption_count == 1
    assert t4[0].is_recovered is True


def test_evaluate_id_switches_reports_switches_and_fragmentations() -> None:
    """ID-switch evaluation helper accurately counts identity swaps and occlusions."""
    report = evaluate_id_switches(
        [
            {"gt_1": "Person #101", "gt_2": "Person #102"},
            {"gt_1": "Person #101", "gt_2": ""},
            {"gt_1": "Person #101", "gt_2": "Person #103"},
        ]
    )
    assert report.frames_evaluated == 3
    assert report.id_switches == 1
    assert report.fragmentation_events == 1
    assert report.matched_instances == 5


@pytest.mark.asyncio
async def test_video_tracking_persists_trajectories_links_detections_and_annotates(
    client: AsyncClient, tmp_path: Path
) -> None:
    """POST /videos/{id}/track must persist anonymous tracks, link detection.track_id, and annotate frames."""
    original_provider = detection_manager.get_provider()
    detection_manager.set_provider(MovingPersonDetector())

    try:
        mp4 = _create_moving_person_mp4(tmp_path / "walk.mp4", frames=10)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("walk.mp4", f, "video/mp4")},
            )
        assert up.status_code == 201
        vid_id = up.json()["id"]

        track_resp = await client.post(
            f"/api/v1/videos/{vid_id}/track",
            json={"sample_count": 6},
        )
        assert track_resp.status_code == 200
        payload = track_resp.json()
        assert payload["frames_analyzed"] == 6
        assert payload["tracks_created"] == 1
        assert payload["detections_saved"] == 6
        trk = payload["tracks"][0]
        assert trk["local_track_label"] == "Person #101"
        assert len(trk["trajectory_points"]) == 6

        tracks_list = await client.get(f"/api/v1/tracks?video_id={vid_id}")
        assert tracks_list.status_code == 200
        assert len(tracks_list.json()) == 1

        dets_list = await client.get(f"/api/v1/detections?video_id={vid_id}")
        assert dets_list.status_code == 200
        assert all(d["track_id"] == trk["id"] for d in dets_list.json())

        annotated = await client.get(f"/api/v1/videos/{vid_id}/frames/9?annotate=true")
        assert annotated.status_code == 200
        assert annotated.headers["content-type"] == "image/jpeg"

        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_provider)


@pytest.mark.asyncio
async def test_live_camera_tracking_stream_assigns_local_ids(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Live camera worker with track_people=True assigns temporary Person #101 IDs."""
    original_provider = detection_manager.get_provider()
    detection_manager.set_provider(MovingPersonDetector())

    try:
        mp4 = _create_moving_person_mp4(tmp_path / "live_walk.mp4", frames=12)
        cam_resp = await client.post(
            "/api/v1/cameras",
            json={
                "camera_code": "CAM-TRK-01",
                "name": "Tracking Test Cam",
                "location": "Main Aisle",
                "stream_type": "upload",
                "fps_target": 5,
            },
        )
        cam_id = cam_resp.json()["id"]

        with mp4.open("rb") as f:
            vid_resp = await client.post(
                "/api/v1/videos/upload",
                data={"camera_id": cam_id},
                files={"file": ("live_walk.mp4", f, "video/mp4")},
            )
        vid_id = vid_resp.json()["id"]

        await client.post(
            f"/api/v1/cameras/{cam_id}/ingestion/start",
            json={
                "video_id": vid_id,
                "loop_video": True,
                "detect_objects": True,
                "track_people": True,
            },
        )

        live_tracks = []
        for _ in range(25):
            resp = await client.get(f"/api/v1/cameras/{cam_id}/tracks/live")
            live_tracks = resp.json()
            if len(live_tracks) >= 1:
                break
            await asyncio.sleep(0.1)

        assert len(live_tracks) == 1
        assert live_tracks[0]["local_track_label"] == "Person #101"

        await client.post(f"/api/v1/cameras/{cam_id}/ingestion/stop")
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        ingestion_manager.stop_all()
        detection_manager.set_provider(original_provider)


def test_describe_movement_labels() -> None:
    """Movement descriptor converts pixel trajectories into plain-English movement labels."""
    assert video_tracking_stream.describe_movement(((10.0, 10.0),)) == ("Entered View", 0.0)
    label, dist = video_tracking_stream.describe_movement(
        ((50.0, 50.0), (51.0, 50.0), (52.0, 51.0))
    )
    assert label == "Standing"
    assert dist > 0.0

    right_label, right_dist = video_tracking_stream.describe_movement(
        ((10.0, 50.0), (30.0, 50.0), (55.0, 50.0))
    )
    assert right_label == "Moving Right"
    assert right_dist == 45.0

    left_label, _ = video_tracking_stream.describe_movement(
        ((60.0, 50.0), (40.0, 50.0), (15.0, 50.0))
    )
    assert left_label == "Moving Left"

    fwd_label, _ = video_tracking_stream.describe_movement(
        ((50.0, 10.0), (50.0, 30.0), (50.0, 55.0))
    )
    assert fwd_label == "Moving Forward"

    back_label, _ = video_tracking_stream.describe_movement(
        ((50.0, 80.0), (50.0, 50.0), (50.0, 20.0))
    )
    assert back_label == "Moving Back"


@pytest.mark.asyncio
async def test_uploaded_video_live_tracking_stream_and_status(
    client: AsyncClient, tmp_path: Path, db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uploaded video streams MJPEG with live boxes/trails, reports status, and persists tracks."""
    from contextlib import asynccontextmanager

    original_provider = detection_manager.get_provider()
    detection_manager.set_provider(MovingPersonDetector())

    @asynccontextmanager
    async def test_session_ctx():
        yield db_session

    monkeypatch.setattr(video_tracking_stream, "async_session_factory", test_session_ctx)

    try:
        mp4 = _create_moving_person_mp4(tmp_path / "live_upload.mp4", frames=6)
        with mp4.open("rb") as f:
            vid_resp = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("live_upload.mp4", f, "video/mp4")},
            )
        assert vid_resp.status_code == 201
        vid_id = vid_resp.json()["id"]

        stream_resp = await client.get(
            f"/api/v1/videos/{vid_id}/live-tracking-stream?loop=false"
        )
        assert stream_resp.status_code == 200
        assert "multipart/x-mixed-replace" in stream_resp.headers["content-type"]
        assert b"Content-Type: image/jpeg" in stream_resp.content
        assert b"\xff\xd8" in stream_resp.content

        status_resp = await client.get(
            f"/api/v1/videos/{vid_id}/live-tracking-status"
        )
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["completed"] is True
        assert status_data["frames_processed"] >= 1
        assert status_data["people_count"] == 1
        assert status_data["people"][0]["track_label"] == "Person #101"
        assert status_data["people"][0]["movement"] == "Moving Right"

        tracks_resp = await client.get(f"/api/v1/tracks?video_id={vid_id}")
        assert tracks_resp.status_code == 200
        tracks = tracks_resp.json()
        assert len(tracks) == 1
        assert tracks[0]["local_track_label"] == "Person #101"

        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_provider)


@pytest.mark.asyncio
async def test_live_video_registry_session_isolation_and_snapshot_copy() -> None:
    """Stale stream sessions cannot overwrite newer ones and get() returns isolated copies."""
    import uuid

    vid = uuid.uuid4()
    registry = video_tracking_stream.VideoLiveTrackingRegistry()
    s1 = registry.start_session(vid)
    s2 = registry.start_session(vid)
    assert registry.is_active_session(vid, s1) is False
    assert registry.is_active_session(vid, s2) is True

    st_active = video_tracking_stream.VideoLiveTrackingStatus(
        video_id=str(vid),
        is_playing=True,
        completed=False,
        current_sec=1.5,
        duration_sec=10.0,
        progress_pct=15.0,
        frames_processed=10,
        processing_fps=24.0,
        people_count=2,
        objects_count=15,
        incidents_saved=1,
    )
    registry.update(vid, st_active, session_id=s2)

    st_stale = video_tracking_stream.VideoLiveTrackingStatus(
        video_id=str(vid),
        is_playing=False,
        completed=True,
        current_sec=9.9,
        duration_sec=10.0,
        progress_pct=99.0,
        frames_processed=99,
        processing_fps=24.0,
        people_count=0,
        objects_count=0,
        incidents_saved=0,
    )
    registry.update(vid, st_stale, session_id=s1)

    snap = registry.get(vid)
    assert snap is not None
    assert snap.is_playing is True
    assert snap.frames_processed == 10

    snap.frames_processed = 999
    assert registry.get(vid).frames_processed == 10

    lock1 = registry.get_persist_lock(vid)
    lock2 = registry.get_persist_lock(vid)
    assert lock1 is lock2

