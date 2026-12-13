"""Tests for Phase 2 video upload, OpenCV decoding, frame extraction, and bounded ingestion."""

import asyncio
from pathlib import Path

import cv2
import numpy as np
import pytest
from httpx import AsyncClient

from app.services.ingestion_service import ingestion_manager


def _create_synthetic_mp4(path: Path, frames: int = 12, fps: float = 6.0) -> Path:
    """Create a real deterministic MP4 file for testing OpenCV decoding."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    assert writer.isOpened(), "OpenCV VideoWriter failed to initialize mp4v"
    try:
        for idx in range(frames):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[:, :] = (255, 255, 255)  # white background
            x = 20 + idx * 15
            cv2.rectangle(frame, (x, 60), (x + 50, 180), (216, 78, 29), -1)
            cv2.putText(
                frame,
                f"F{idx}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (10, 10, 10),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.mark.asyncio
async def test_upload_decode_frame_extract_and_delete_video(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Upload a real MP4, verify metadata, thumbnail, sampled frames, stream, and deletion."""
    sample_mp4 = _create_synthetic_mp4(tmp_path / "aisle_sample.mp4")

    with sample_mp4.open("rb") as f:
        upload_resp = await client.post(
            "/api/v1/videos/upload",
            files={"file": ("aisle_sample.mp4", f, "video/mp4")},
        )

    assert upload_resp.status_code == 201
    vid = upload_resp.json()
    vid_id = vid["id"]
    assert vid["original_filename"] == "aisle_sample.mp4"
    assert vid["width"] == 320
    assert vid["height"] == 240
    assert vid["frame_count"] == 12
    assert vid["fps"] == pytest.approx(6.0, rel=0.1)
    assert vid["status"] == "ready"

    thumb_resp = await client.get(f"/api/v1/videos/{vid_id}/thumbnail")
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/jpeg"
    assert len(thumb_resp.content) > 500

    frames_resp = await client.get(f"/api/v1/videos/{vid_id}/frames?count=4")
    assert frames_resp.status_code == 200
    frames_data = frames_resp.json()
    assert len(frames_data["frames"]) == 4
    assert frames_data["frames"][0]["frame_index"] == 0

    frame_5 = await client.get(f"/api/v1/videos/{vid_id}/frames/5")
    assert frame_5.status_code == 200
    assert frame_5.headers["content-type"] == "image/jpeg"
    assert "x-frame-timestamp-sec" in frame_5.headers

    stream_resp = await client.get(f"/api/v1/videos/{vid_id}/stream")
    assert stream_resp.status_code == 200
    assert len(stream_resp.content) > 500

    del_resp = await client.delete(f"/api/v1/videos/{vid_id}")
    assert del_resp.status_code == 204
    assert (await client.get(f"/api/v1/videos/{vid_id}")).status_code == 404


@pytest.mark.asyncio
async def test_upload_rejects_unsupported_and_corrupt_files(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Reject non-video extensions (415) and corrupted MP4 payloads (422)."""
    txt_resp = await client.post(
        "/api/v1/videos/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert txt_resp.status_code == 415

    corrupt_resp = await client.post(
        "/api/v1/videos/upload",
        files={"file": ("broken.mp4", b"corrupted-mp4-bytes-12345", "video/mp4")},
    )
    assert corrupt_resp.status_code == 422


@pytest.mark.asyncio
async def test_camera_connection_test_and_bounded_ingestion(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Test camera probe, bounded frame ingestion, snapshot retrieval, and clean stop."""
    sample_mp4 = _create_synthetic_mp4(tmp_path / "cam_feed.mp4", frames=24, fps=10.0)

    cam_resp = await client.post(
        "/api/v1/cameras",
        json={
            "camera_code": "CAM-INGEST-01",
            "name": "Staged Upload Feed",
            "location": "Test Bay",
            "stream_type": "upload",
            "fps_target": 5,
        },
    )
    assert cam_resp.status_code == 201
    cam_id = cam_resp.json()["id"]

    with sample_mp4.open("rb") as f:
        vid_resp = await client.post(
            "/api/v1/videos/upload",
            data={"camera_id": cam_id},
            files={"file": ("cam_feed.mp4", f, "video/mp4")},
        )
    assert vid_resp.status_code == 201
    vid_id = vid_resp.json()["id"]

    try:
        probe_resp = await client.post(f"/api/v1/cameras/{cam_id}/test-connection")
        assert probe_resp.status_code == 200
        probe = probe_resp.json()
        assert probe["reachable"] is True
        assert probe["resolution_width"] == 320
        assert probe["resolution_height"] == 240

        start_resp = await client.post(
            f"/api/v1/cameras/{cam_id}/ingestion/start",
            json={"video_id": vid_id, "loop_video": True},
        )
        assert start_resp.status_code == 200

        # Wait briefly for worker thread to decode at least one frame
        status_payload = None
        for _ in range(25):
            st = await client.get(f"/api/v1/cameras/{cam_id}/ingestion/status")
            status_payload = st.json()
            if status_payload["frames_ingested"] >= 1:
                break
            await asyncio.sleep(0.1)

        assert status_payload is not None
        assert status_payload["frames_ingested"] >= 1
        assert status_payload["queue_depth"] <= status_payload["queue_capacity"]

        snap_resp = await client.get(f"/api/v1/cameras/{cam_id}/snapshot.jpg")
        assert snap_resp.status_code == 200
        assert snap_resp.headers["content-type"] == "image/jpeg"
        assert "x-frame-timestamp-utc" in snap_resp.headers

        stop_resp = await client.post(f"/api/v1/cameras/{cam_id}/ingestion/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["is_running"] is False
    finally:
        ingestion_manager.stop_all()
        await client.delete(f"/api/v1/videos/{vid_id}")


@pytest.mark.asyncio
async def test_unreachable_rtsp_triggers_reconnecting_without_leaking_secrets(
    client: AsyncClient,
) -> None:
    """Failed RTSP connection must enter reconnecting state and never leak credentials."""
    cam_resp = await client.post(
        "/api/v1/cameras",
        json={
            "camera_code": "CAM-RTSP-FAIL",
            "name": "Offline RTSP Cam",
            "location": "Loading Dock",
            "stream_type": "rtsp",
            "stream_url": "rtsp://admin:HiddenPass99@127.0.0.1:59999/badstream",
            "fps_target": 5,
        },
    )
    assert cam_resp.status_code == 201
    cam_id = cam_resp.json()["id"]

    try:
        probe_resp = await client.post(f"/api/v1/cameras/{cam_id}/test-connection")
        assert probe_resp.status_code == 200
        probe = probe_resp.json()
        assert probe["reachable"] is False
        assert "HiddenPass99" not in probe["detail"]

        await client.post(f"/api/v1/cameras/{cam_id}/ingestion/start", json={})

        status_payload = None
        for _ in range(25):
            st = await client.get(f"/api/v1/cameras/{cam_id}/ingestion/status")
            status_payload = st.json()
            if status_payload["reconnect_attempts"] >= 1:
                break
            await asyncio.sleep(0.1)

        assert status_payload is not None
        assert status_payload["status"] == "reconnecting"
        assert status_payload["reconnect_attempts"] >= 1
        assert "HiddenPass99" not in (status_payload["last_error"] or "")

        await client.post(f"/api/v1/cameras/{cam_id}/ingestion/stop")
    finally:
        ingestion_manager.stop_all()


@pytest.mark.asyncio
async def test_delete_video_cleans_orphan_evidence_and_live_registry(
    client: AsyncClient, db_session, tmp_path: Path
) -> None:
    """Deleting a video must also remove cascaded evidence files and clear live_video_registry."""
    from uuid import UUID, uuid4
    from app.models import Event, EvidenceAsset
    from app.services.video_tracking_stream import (
        VideoLiveTrackingStatus,
        live_video_registry,
    )

    sample_mp4 = _create_synthetic_mp4(tmp_path / "cleanup_test.mp4", frames=6, fps=5.0)
    with sample_mp4.open("rb") as f:
        up = await client.post(
            "/api/v1/videos/upload",
            files={"file": ("cleanup_test.mp4", f, "video/mp4")},
        )
    assert up.status_code == 201
    vid_id = UUID(up.json()["id"])

    snap_file = tmp_path / "ev_snap.jpg"
    snap_file.write_bytes(b"snap")
    face_file = tmp_path / "ev_face.jpg"
    face_file.write_bytes(b"face")
    clip_file = tmp_path / "ev_clip.mp4"
    clip_file.write_bytes(b"clip")

    ev = Event(
        incident_code=f"INC-CLEAN-{uuid4().hex[:6]}",
        event_category="possible_item_concealment",
        video_id=vid_id,
        state="candidate",
        review_status="pending_review",
    )
    db_session.add(ev)
    await db_session.flush()
    db_session.add_all(
        [
            EvidenceAsset(
                event_id=ev.id,
                asset_type="snapshot",
                storage_uri=str(snap_file),
                mime_type="image/jpeg",
                face_blurred=True,
            ),
            EvidenceAsset(
                event_id=ev.id,
                asset_type="person_face",
                storage_uri=str(face_file),
                mime_type="image/jpeg",
                face_blurred=False,
            ),
            EvidenceAsset(
                event_id=ev.id,
                asset_type="full_clip",
                storage_uri=str(clip_file),
                mime_type="video/mp4",
                face_blurred=False,
            ),
        ]
    )
    await db_session.commit()

    live_video_registry.update(
        vid_id,
        VideoLiveTrackingStatus(video_id=str(vid_id), frames_processed=10, is_playing=False),
    )
    assert live_video_registry.get(vid_id).frames_processed == 10

    del_resp = await client.delete(f"/api/v1/videos/{vid_id}")
    assert del_resp.status_code == 204
    assert not snap_file.exists()
    assert not face_file.exists()
    assert not clip_file.exists()
    assert live_video_registry.get(vid_id).frames_processed == 0
