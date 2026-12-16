"""Tests for Phase 6 incident/evidence management and Phase 7 schema-validated NLP."""

from datetime import datetime, timedelta, UTC
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AuditLog, EvidenceAsset
from app.providers.detectors import DetectionBox, DetectorHealth
from app.services.detection_service import detection_manager
from app.services.event_engine import is_timestamp_in_schedule
from app.services.nlp_service import nlp_manager


class IncidentFixtureDetector:
    """Deterministic detector yielding person + product + bag inside restricted zone."""

    name = "Incident Fixture Detector"
    provider = "test_fixture"
    version = "incident-fixture-v1"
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
            avg_latency_ms=2.0,
            detail="Deterministic incident fixture detector.",
            supported_classes=["PERSON", "PRODUCT", "BAG"],
        )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        return [
            DetectionBox("PERSON", "person", 0.92, (80, 40, 160, 210), self.version),
            DetectionBox("PRODUCT", "bottle", 0.85, (130, 110, 155, 160), self.version),
            DetectionBox("BAG", "handbag", 0.80, (100, 130, 145, 195), self.version),
        ]


class MockLLMProvider:
    """Mock OpenAI-compatible LLM provider verifying strict Pydantic schema validation."""

    name = "mock_qwen3"

    def __init__(self, return_invalid: bool = False) -> None:
        self.return_invalid = return_invalid

    def is_available(self) -> bool:
        return True

    async def interpret_rule_json(
        self, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        if self.return_invalid:
            return {"sql": "DROP TABLE events;", "event_type": "invalid_type"}
        return {
            "rule_name": "LLM Concealment Check",
            "description": prompt,
            "event_type": "possible_item_concealment",
            "target": "person",
            "camera_code": "CAM-INC-01",
            "zone_id": "restricted_storage",
            "schedule": {"start": "09:00", "end": "21:00", "timezone": "Asia/Kolkata"},
            "conditions": {"require_temporal_confirmation": True},
            "notification_enabled": True,
            "human_review_required": True,
        }

    async def interpret_search_json(
        self, query: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "event_category": "possible_item_concealment",
            "camera_code": "CAM-INC-01",
            "review_status": None,
            "start_time_utc": None,
            "end_time_utc": None,
            "keywords": [],
        }


def _create_sample_mp4(path: Path, frames: int = 8) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (320, 240)
    )
    assert writer.isOpened()
    try:
        for _ in range(frames):
            img = np.full((240, 320, 3), 255, dtype=np.uint8)
            cv2.rectangle(img, (80, 40), (160, 210), (216, 78, 29), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_schedule_overnight_window_asia_kolkata() -> None:
    """Overnight schedules (22:00-06:00 Asia/Kolkata) must evaluate local time accurately."""
    schedule = {"start": "22:00", "end": "06:00", "timezone": "Asia/Kolkata"}
    # 17:00 UTC == 22:30 IST -> inside window
    assert is_timestamp_in_schedule(
        datetime(2026, 12, 10, 17, 0, tzinfo=UTC), schedule
    ) is True
    # 08:00 UTC == 13:30 IST -> outside window
    assert is_timestamp_in_schedule(
        datetime(2026, 12, 10, 8, 0, tzinfo=UTC), schedule
    ) is False


@pytest.mark.asyncio
async def test_incident_generation_dedup_evidence_review_and_purge(
    client: AsyncClient, db_session: AsyncSession, tmp_path: Path
) -> None:
    """Full Phase 6 pipeline: create incidents, deduplicate, serve evidence, review/dismiss, purge."""
    original_det = detection_manager.get_provider()
    detection_manager.set_provider(IncidentFixtureDetector())

    try:
        cam_resp = await client.post(
            "/api/v1/cameras",
            json={
                "camera_code": "CAM-INC-01",
                "name": "Aisle Storage Cam",
                "location": "Aisle 1",
                "stream_type": "upload",
            },
        )
        cam_id = cam_resp.json()["id"]

        await client.post(
            f"/api/v1/cameras/{cam_id}/zones",
            json={
                "zone_key": "restricted_storage",
                "name": "Restricted Storage Room",
                "zone_type": "restricted_area",
                "polygon_points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "is_restricted": True,
            },
        )

        mp4 = _create_sample_mp4(tmp_path / "incident_clip.mp4", frames=8)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                data={"camera_id": cam_id},
                files={"file": ("incident_clip.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        # First run creates incidents + snapshots + MP4 clips + notifications
        run1 = await client.post(
            f"/api/v1/videos/{vid_id}/detect-incidents",
            json={"sample_count": 4},
        )
        assert run1.status_code == 200
        d1 = run1.json()
        assert d1["incidents_created"] >= 2
        categories = {i["event_category"] for i in d1["incidents"]}
        assert "possible_restricted_area_entry" in categories
        assert "possible_item_concealment" in categories

        # Second run immediately within cooldown window deduplicates
        run2 = await client.post(
            f"/api/v1/videos/{vid_id}/detect-incidents",
            json={"sample_count": 4},
        )
        assert run2.status_code == 200
        d2 = run2.json()
        assert d2["incidents_created"] == 0
        assert d2["incidents_deduplicated"] >= 2

        # Inspect detail, snapshot, clip, notifications, review, and dismiss
        first_inc = d1["incidents"][0]
        detail_resp = await client.get(f"/api/v1/incidents/{first_inc['id']}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["verification_status"] == "checkout_verification_unavailable"
        assert len(detail["evidence_assets"]) == 3
        assert detail["face_url"] is not None
        assert len(detail["observations"]) >= 1

        snap_asset = next(a for a in detail["evidence_assets"] if a["asset_type"] == "snapshot")
        clip_asset = next(a for a in detail["evidence_assets"] if a["asset_type"] == "full_clip")
        face_asset = next(a for a in detail["evidence_assets"] if a["asset_type"] == "person_face")

        face_file = await client.get(face_asset["file_url"])
        assert face_file.status_code == 200
        assert face_file.headers["content-type"] == "image/jpeg"

        snap_file = await client.get(snap_asset["file_url"])
        assert snap_file.status_code == 200
        assert snap_file.headers["content-type"] == "image/jpeg"

        clip_file = await client.get(clip_asset["file_url"])
        assert clip_file.status_code == 200
        assert len(clip_file.content) > 200

        notifs = (await client.get("/api/v1/notifications?unread_only=true")).json()
        assert len(notifs) >= 2
        read_resp = await client.post(f"/api/v1/notifications/{notifs[0]['id']}/read")
        assert read_resp.status_code == 200
        assert read_resp.json()["is_read"] is True

        # Human review & dismiss
        rev_resp = await client.post(
            f"/api/v1/incidents/{first_inc['id']}/review",
            json={"action": "reviewed", "notes": "Verified by security officer."},
        )
        assert rev_resp.status_code == 200
        assert rev_resp.json()["review_status"] == "reviewed"

        second_inc = d1["incidents"][1]
        dis_resp = await client.post(
            f"/api/v1/incidents/{second_inc['id']}/dismiss",
            json={"notes": "False alert - staff restocking."},
        )
        assert dis_resp.status_code == 200
        assert dis_resp.json()["review_status"] == "dismissed"

        # NLP parameterized search finds concealment event
        nlp_search = await client.post(
            "/api/v1/nlp/search",
            json={"query": "Show all possible concealment events."},
        )
        assert nlp_search.status_code == 200
        assert nlp_search.json()["total_matches"] >= 1

        # Retention purge deletes expired assets
        asset_row = (
            await db_session.execute(
                select(EvidenceAsset).where(EvidenceAsset.id == snap_asset["id"])
            )
        ).scalar_one()
        asset_row.retention_until = datetime.now(UTC) - timedelta(days=1)
        await db_session.commit()

        purge_resp = await client.post("/api/v1/incidents/retention/purge")
        assert purge_resp.status_code == 200
        assert purge_resp.json()["purged_assets"] == 1

        # Clean up remaining evidence & video
        for a in (await db_session.execute(select(EvidenceAsset))).scalars().all():
            Path(a.storage_uri).unlink(missing_ok=True)
        await client.delete(f"/api/v1/videos/{vid_id}")

        audits = (await db_session.execute(select(AuditLog))).scalars().all()
        actions = {a.action for a in audits}
        assert "evidence.accessed" in actions
        assert "incident.dismissed" in actions
    finally:
        detection_manager.set_provider(original_det)


@pytest.mark.asyncio
async def test_nlp_rule_interpretation_validation_and_approval_flow(
    client: AsyncClient,
) -> None:
    """NLP interpreter produces schema-validated drafts that stay inactive until admin approval."""
    nlp_manager.set_provider(None)

    cam_resp = await client.post(
        "/api/v1/cameras",
        json={
            "camera_code": "CAM-INC-01",
            "name": "Warehouse Gate",
            "location": "Warehouse",
            "stream_type": "rtsp",
        },
    )
    cam_id = cam_resp.json()["id"]
    await client.post(
        f"/api/v1/cameras/{cam_id}/zones",
        json={
            "zone_key": "restricted_storage",
            "name": "Restricted Storage Room",
            "zone_type": "restricted_area",
            "polygon_points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]],
            "is_restricted": True,
        },
    )

    interp = await client.post(
        "/api/v1/nlp/interpret",
        json={
            "prompt": "Alert me if someone enters the restricted storage room after 10 PM.",
            "save_as_draft": True,
        },
    )
    assert interp.status_code == 200
    body = interp.json()
    assert body["interpreter_mode"] == "deterministic_fallback"
    assert body["is_valid"] is True
    assert body["proposed_rule"]["event_type"] == "zone_entry"
    assert body["proposed_rule"]["zone_id"] == "restricted_storage"
    assert body["proposed_rule"]["schedule"]["start"] == "22:00"
    assert body["proposed_rule"]["schedule"]["end"] == "06:00"
    assert body["draft_rule"]["status"] == "draft"
    assert body["requires_admin_approval"] is True

    rule_id = body["draft_rule"]["id"]
    act = await client.post(f"/api/v1/rules/{rule_id}/activate")
    assert act.status_code == 200
    assert act.json()["status"] == "active"
    assert act.json()["approved_at"] is not None

    # Test with mocked LLM provider returning valid JSON and invalid SQL-injection JSON
    nlp_manager.set_provider(MockLLMProvider(return_invalid=False))
    try:
        llm_ok = await client.post(
            "/api/v1/nlp/interpret",
            json={
                "prompt": "Alert me whenever someone puts a product inside a bag.",
                "save_as_draft": False,
            },
        )
        assert llm_ok.status_code == 200
        assert llm_ok.json()["interpreter_mode"] == "llm"
        assert llm_ok.json()["proposed_rule"]["event_type"] == "possible_item_concealment"

        # Invalid/unsafe LLM output falls back safely rather than executing arbitrary commands
        nlp_manager.set_provider(MockLLMProvider(return_invalid=True))
        llm_bad = await client.post(
            "/api/v1/nlp/interpret",
            json={"prompt": "Notify me when an object is left unattended.", "save_as_draft": False},
        )
        assert llm_bad.status_code == 200
        assert llm_bad.json()["interpreter_mode"] == "deterministic_fallback"
        assert llm_bad.json()["proposed_rule"]["event_type"] == "unattended_object"
    finally:
        nlp_manager.set_provider(None)


class PocketConcealmentDetector:
    """Fixture where person interacts with a bottle for 2 frames then item vanishes (pocket cue)."""

    name = "Pocket Cue Fixture Detector"
    provider = "test_fixture"
    version = "pocket-fixture-v1"
    license_name = "MIT"

    def __init__(self) -> None:
        self._calls = 0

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
            avg_latency_ms=2.0,
            detail="Pocket cue deterministic detector.",
            supported_classes=["PERSON", "BOTTLE", "PRODUCT"],
        )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        self._calls += 1
        boxes = [DetectionBox("PERSON", "person", 0.94, (80, 40, 160, 210), self.version)]
        if self._calls <= 2:
            boxes.append(
                DetectionBox("BOTTLE", "bottle", 0.86, (115, 110, 140, 155), self.version)
            )
        return boxes


@pytest.mark.asyncio
async def test_custom_nlp_pocket_and_suspicious_rules_trigger_live_video_alerts(
    client: AsyncClient, db_session: AsyncSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """User-defined Smart Rules for 'suspicious' and 'takes an object and puts in pocket' raise automatic alerts."""
    from contextlib import asynccontextmanager
    from app.services import video_tracking_stream

    nlp_manager.set_provider(None)
    original_det = detection_manager.get_provider()
    detection_manager.set_provider(PocketConcealmentDetector())

    @asynccontextmanager
    async def test_session_ctx():
        yield db_session

    monkeypatch.setattr(video_tracking_stream, "async_session_factory", test_session_ctx)

    try:
        # 1. User asks in plain language for 'something suspicious'
        susp_resp = await client.post(
            "/api/v1/nlp/interpret",
            json={"prompt": "Alert me if there is something suspicious.", "save_as_draft": True},
        )
        assert susp_resp.status_code == 200
        assert susp_resp.json()["proposed_rule"]["event_type"] == "suspicious_activity"
        susp_rule_id = susp_resp.json()["draft_rule"]["id"]

        # 2. User asks for 'takes an object and puts it in his pocket'
        pocket_resp = await client.post(
            "/api/v1/nlp/interpret",
            json={
                "prompt": "Alert me if someone takes an object and puts it in his pocket.",
                "save_as_draft": True,
            },
        )
        assert pocket_resp.status_code == 200
        assert pocket_resp.json()["proposed_rule"]["event_type"] == "possible_item_concealment"
        pocket_rule_id = pocket_resp.json()["draft_rule"]["id"]

        # Activate both user-defined rules
        await client.post(f"/api/v1/rules/{susp_rule_id}/activate")
        await client.post(f"/api/v1/rules/{pocket_rule_id}/activate")

        # Upload video and stream live tracking (no manual Check Alerts click!)
        mp4 = _create_sample_mp4(tmp_path / "pocket_clip.mp4", frames=6)
        with mp4.open("rb") as f:
            vid_resp = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("pocket_clip.mp4", f, "video/mp4")},
            )
        vid_id = vid_resp.json()["id"]

        stream_resp = await client.get(
            f"/api/v1/videos/{vid_id}/live-tracking-stream?loop=false"
        )
        assert stream_resp.status_code == 200

        # Live status should show the alert raised in real time with rule linkage
        live_status = (await client.get(f"/api/v1/videos/{vid_id}/live-tracking-status")).json()
        assert live_status["incidents_saved"] >= 1
        assert len(live_status["alerts"]) >= 1
        assert live_status["alerts"][0]["category"] == "possible_item_concealment"
        assert live_status["alerts"][0]["rule_name"] == "Possible Item / Pocket Concealment"

        # Incident & unread Notification automatically created in PostgreSQL
        incidents = (await client.get("/api/v1/incidents")).json()
        assert len(incidents) >= 1
        assert incidents[0]["event_category"] == "possible_item_concealment"
        assert incidents[0]["rule_id"] == pocket_rule_id

        notifs = (await client.get("/api/v1/notifications?unread_only=true")).json()
        assert len(notifs) >= 1
        assert "Possible Item / Pocket Concealment" in notifs[0]["title"]

        # Cleanup generated evidence & video
        for a in (await db_session.execute(select(EvidenceAsset))).scalars().all():
            Path(a.storage_uri).unlink(missing_ok=True)
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_det)


def test_smart_rule_watched_objects_and_keyword_filters() -> None:
    """Fix #12: Smart Rule conditions strictly filter watched_objects and custom keywords."""
    from types import SimpleNamespace
    from app.services.event_engine import select_matching_active_rule

    backpack_rule = SimpleNamespace(
        rule_name="Unattended Backpack Alert",
        event_type="unattended_object",
        camera_id=None,
        zone_id=None,
        schedule=None,
        conditions={"watched_objects": ["BACKPACK"], "keywords": ["object"]},
    )
    now = datetime.now(UTC)

    # Box must NOT match a rule scoped specifically to BACKPACK
    assert (
        select_matching_active_rule(
            [backpack_rule],
            rule_event_type="unattended_object",
            camera_id=None,
            zone_id=None,
            event_ts=now,
            evidence_objects=("BOX",),
            evidence_summary="BOX remained stationary without an adjacent person.",
        )
        is None
    )

    # Backpack DOES match
    matched = select_matching_active_rule(
        [backpack_rule],
        rule_event_type="unattended_object",
        camera_id=None,
        zone_id=None,
        event_ts=now,
        evidence_objects=("BACKPACK",),
        evidence_summary="BACKPACK remained stationary without an adjacent person.",
    )
    assert matched is backpack_rule


@pytest.mark.asyncio
async def test_review_rule_safety_unclear_prompts_reapproval_and_target_class(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """Unclear/unknown NLP prompts are rejected, edits clear approval, and target_class is enforced."""
    from types import SimpleNamespace
    from app.services.event_engine import select_matching_active_rule

    nlp_manager.set_provider(None)

    # 1. Unclear request must be marked invalid and never saved as a draft
    unclear = await client.post(
        "/api/v1/nlp/interpret",
        json={"prompt": "Keep an eye on everything around here.", "save_as_draft": True},
    )
    assert unclear.status_code == 200
    assert unclear.json()["is_valid"] is False
    assert unclear.json()["draft_rule"] is None

    # 2. Unknown camera reference must NOT silently become a global rule
    bad_cam = await client.post(
        "/api/v1/nlp/interpret",
        json={
            "prompt": "Alert me if someone falls near Camera 99.",
            "save_as_draft": True,
        },
    )
    assert bad_cam.status_code == 200
    assert bad_cam.json()["is_valid"] is False
    assert bad_cam.json()["draft_rule"] is None

    # 3. Unknown zone reference must NOT silently become a global rule
    bad_zone = await client.post(
        "/api/v1/nlp/interpret",
        json={
            "prompt": "Alert me if someone enters zone_unknown_vault.",
            "save_as_draft": True,
        },
    )
    assert bad_zone.status_code == 200
    assert bad_zone.json()["is_valid"] is False
    assert bad_zone.json()["draft_rule"] is None

    # 4. Creating a draft -> PATCH status='active' blocked (422); schedule edit reverts active rule to draft
    draft_resp = await client.post(
        "/api/v1/rules/draft",
        json={
            "rule_name": "After Hours Unattended Rule",
            "event_type": "unattended_object",
            "target_class": "object",
            "schedule": {"start": "22:00", "end": "06:00", "timezone": "Asia/Kolkata"},
        },
    )
    assert draft_resp.status_code == 201
    rule_id = draft_resp.json()["id"]

    direct_act = await client.patch(
        f"/api/v1/rules/{rule_id}", json={"status": "active"}
    )
    assert direct_act.status_code == 422

    act_resp = await client.post(f"/api/v1/rules/{rule_id}/activate")
    assert act_resp.status_code == 200
    assert act_resp.json()["status"] == "active"
    assert act_resp.json()["approved_at"] is not None

    # Editing ONLY the schedule must increment rule_version, revert to draft, and clear approval
    edit_sched = await client.patch(
        f"/api/v1/rules/{rule_id}",
        json={"schedule": {"start": "20:00", "end": "07:00", "timezone": "Asia/Kolkata"}},
    )
    assert edit_sched.status_code == 200
    edited = edit_sched.json()
    assert edited["rule_version"] == 2
    assert edited["status"] == "draft"
    assert edited["approved_at"] is None
    from app.models import MonitoringRule
    row = (
        await db_session.execute(
            select(MonitoringRule).where(MonitoringRule.id == rule_id)
        )
    ).scalar_one()
    assert row.approved_by is None

    await client.delete(f"/api/v1/rules/{rule_id}")

    # 5. Target class matching enforces configured target_class
    obj_rule = SimpleNamespace(
        rule_name="Object Target Only",
        event_type="unattended_object",
        camera_id=None,
        zone_id=None,
        schedule=None,
        target_class="object",
        conditions={},
    )
    now = datetime.now(UTC)
    assert (
        select_matching_active_rule(
            [obj_rule],
            rule_event_type="unattended_object",
            camera_id=None,
            zone_id=None,
            event_ts=now,
            target_class="PERSON",
        )
        is None
    )
    assert (
        select_matching_active_rule(
            [obj_rule],
            rule_event_type="unattended_object",
            camera_id=None,
            zone_id=None,
            event_ts=now,
            target_class="OBJECT",
        )
        is obj_rule
    )


@pytest.mark.asyncio
async def test_scrfd_face_detector_capture_and_privacy_controls(
    client: AsyncClient, db_session: AsyncSession, tmp_path: Path
) -> None:
    """Verify SCRFD anchor decoding, face crop capture on alerts, health endpoint, and cleanup."""
    from app.providers.face_detectors import (
        FaceDetectionBox,
        FaceDetectorHealth,
        RetinaFaceSCRFDDetector,
    )
    from app.services.face_service import face_detector_manager

    # 1. Verify multi-stride SCRFD tensor decoding + landmarks + NMS
    scrfd = RetinaFaceSCRFDDetector()
    out_tensors = []
    # 3 strides (8, 16, 32) -> sizes 12800, 3200, 800
    for count in (12800, 3200, 800):
        out_tensors.append(np.zeros((count, 1), dtype=np.float32))
    for count in (12800, 3200, 800):
        out_tensors.append(np.zeros((count, 4), dtype=np.float32))
    for count in (12800, 3200, 800):
        out_tensors.append(np.zeros((count, 10), dtype=np.float32))
    # Place a single confident detection on stride 8, anchor row 0 (center 0,0 -> expanded box)
    out_tensors[0][100, 0] = 0.92
    out_tensors[3][100] = np.array([1.0, 1.0, 5.0, 5.0], dtype=np.float32)
    decoded = scrfd.decode_outputs(
        out_tensors, det_scale=1.0, frame_w=640, frame_h=640, threshold=0.5
    )
    assert len(decoded) == 1
    assert decoded[0].confidence == 0.92
    assert len(decoded[0].landmarks_5pt) == 5

    # 2. Verify /api/v1/models/face/health & SCRFD person_face capture during detect-incidents
    face_health_resp = await client.get("/api/v1/models/face/health")
    assert face_health_resp.status_code == 200
    assert "RetinaFace" in face_health_resp.json()["name"]

    class FixtureSCRFDProvider:
        name = "Fixture SCRFD-10GF"
        provider = "onnxruntime"
        version = "fixture-scrfd-v1"
        license_name = "MIT"

        def load(self) -> FaceDetectorHealth:
            return self.health()

        def is_ready(self) -> bool:
            return True

        def health(self) -> FaceDetectorHealth:
            return FaceDetectorHealth(
                name=self.name,
                provider=self.provider,
                version=self.version,
                license_name=self.license_name,
                device="cpu",
                status="ready",
                avg_latency_ms=8.0,
                detail="Deterministic SCRFD fixture.",
            )

        def detect(self, frame_bgr, confidence_threshold=None) -> list[FaceDetectionBox]:
            h, w = frame_bgr.shape[:2]
            return [
                FaceDetectionBox(
                    confidence=0.94,
                    bbox_xyxy=(w * 0.25, h * 0.1, w * 0.75, h * 0.45),
                    landmarks_5pt=((w * 0.4, h * 0.25),) * 5,
                    model_version=self.version,
                )
            ]

    orig_det = detection_manager.get_provider()
    orig_face = face_detector_manager.get_provider()
    detection_manager.set_provider(PocketConcealmentDetector())
    face_detector_manager.set_provider(FixtureSCRFDProvider())

    try:
        mp4 = _create_sample_mp4(tmp_path / "face_capture.mp4", frames=6)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("face_capture.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        run = await client.post(
            f"/api/v1/videos/{vid_id}/detect-incidents", json={"sample_count": 4}
        )
        assert run.status_code == 200
        assert run.json()["incidents_created"] >= 1
        inc = run.json()["incidents"][0]
        assert inc["face_url"] is not None

        detail = (await client.get(f"/api/v1/incidents/{inc['id']}")).json()
        assert detail["confidence_breakdown"]["face_crop_method"] == "scrfd_face_detector"
        assert detail["confidence_breakdown"]["face_confidence"] == 0.94

        face_bytes = await client.get(detail["face_url"])
        assert face_bytes.status_code == 200
        assert face_bytes.headers["content-type"] == "image/jpeg"

        for a in (await db_session.execute(select(EvidenceAsset))).scalars().all():
            Path(a.storage_uri).unlink(missing_ok=True)
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(orig_det)
        face_detector_manager.set_provider(orig_face)


@pytest.mark.asyncio
async def test_holding_and_table_placement_only_alert_when_specifically_ruled(
    client: AsyncClient, db_session: AsyncSession, tmp_path: Path
) -> None:
    """Holding an object until video end or putting an object on a table must NOT alert unless explicitly ruled."""

    class HoldingAndTableDetector:
        """Frames 1-3: person holds bottle; Frames 4-6: sets bottle & box visibly on table."""

        name = "Holding & Table Fixture"
        provider = "test_fixture"
        version = "holding-table-v1"
        license_name = "MIT"

        def __init__(self) -> None:
            self._n = 0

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
                avg_latency_ms=2.0,
                detail="Holding and table fixture detector.",
                supported_classes=["PERSON", "BOTTLE", "BOX"],
            )

        def detect(self, frame_bgr, confidence_threshold=None) -> list[DetectionBox]:
            self._n += 1
            if self._n <= 3:
                return [
                    DetectionBox("PERSON", "person", 0.95, (80, 40, 160, 210), self.version),
                    DetectionBox("BOTTLE", "bottle", 0.88, (110, 110, 135, 160), self.version),
                ]
            return [
                DetectionBox("PERSON", "person", 0.94, (40, 40, 115, 210), self.version),
                DetectionBox("BOTTLE", "bottle", 0.87, (230, 140, 255, 195), self.version),
                DetectionBox("BOX", "suitcase", 0.86, (255, 145, 300, 195), self.version),
            ]

    orig_det = detection_manager.get_provider()
    detection_manager.set_provider(HoldingAndTableDetector())
    nlp_manager.set_provider(None)

    try:
        mp4 = _create_sample_mp4(tmp_path / "hold_and_table.mp4", frames=6)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("hold_and_table.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        # 1. With NO rules defined, holding a bottle + putting bottle/box on a table => 0 alerts!
        no_rule_run = await client.post(
            f"/api/v1/videos/{vid_id}/detect-incidents", json={"sample_count": 6}
        )
        assert no_rule_run.status_code == 200
        assert no_rule_run.json()["incidents_created"] == 0

        # 2. When user SPECIFICALLY defines & activates an object-holding / table rule => alerts raise!
        hold_rule = await client.post(
            "/api/v1/nlp/interpret",
            json={
                "prompt": "Alert me if someone is holding a bottle.",
                "save_as_draft": True,
            },
        )
        assert hold_rule.status_code == 200
        assert hold_rule.json()["is_valid"] is True
        assert hold_rule.json()["proposed_rule"]["event_type"] == "unusual_shelf_interaction"
        hold_rule_id = hold_rule.json()["draft_rule"]["id"]
        await client.post(f"/api/v1/rules/{hold_rule_id}/activate")

        table_rule = await client.post(
            "/api/v1/nlp/interpret",
            json={
                "prompt": "Alert me when a box is left unattended on the table.",
                "save_as_draft": True,
            },
        )
        assert table_rule.status_code == 200
        assert table_rule.json()["is_valid"] is True
        assert table_rule.json()["proposed_rule"]["event_type"] == "unattended_object"
        table_rule_id = table_rule.json()["draft_rule"]["id"]
        await client.post(f"/api/v1/rules/{table_rule_id}/activate")

        detection_manager.set_provider(HoldingAndTableDetector())
        ruled_run = await client.post(
            f"/api/v1/videos/{vid_id}/detect-incidents", json={"sample_count": 6}
        )
        assert ruled_run.status_code == 200
        assert ruled_run.json()["incidents_created"] >= 1

        for a in (await db_session.execute(select(EvidenceAsset))).scalars().all():
            Path(a.storage_uri).unlink(missing_ok=True)
        await client.delete(f"/api/v1/videos/{vid_id}")
        await client.delete(f"/api/v1/rules/{hold_rule_id}")
        await client.delete(f"/api/v1/rules/{table_rule_id}")
    finally:
        detection_manager.set_provider(orig_det)


@pytest.mark.asyncio
async def test_list_incidents_avoids_n_plus_one_queries(db_session: AsyncSession) -> None:
    """list_incidents must batch camera, track, and evidence queries rather than issuing N+1 queries."""
    from uuid import uuid4
    from sqlalchemy import event as sa_event
    from app.models import Camera, Event, EvidenceAsset, Track
    from app.services.incident_service import list_incidents

    cam = Camera(
        camera_code="CAM-BATCH-1",
        name="Batch Query Cam",
        location="Hallway",
        stream_type="upload",
    )
    db_session.add(cam)
    await db_session.flush()

    trk = Track(
        camera_id=cam.id,
        local_track_label="Person #101",
        trajectory_points=[],
        confidence_avg=0.9,
        interruption_count=0,
        is_active=False,
    )
    db_session.add(trk)
    await db_session.flush()

    for idx in range(12):
        ev = Event(
            incident_code=f"INC-BATCH-{idx:02d}-{uuid4().hex[:4]}",
            event_category="possible_restricted_area_entry",
            camera_id=cam.id,
            track_id=trk.id,
            state="candidate",
            review_status="pending_review",
        )
        db_session.add(ev)
        await db_session.flush()
        db_session.add(
            EvidenceAsset(
                event_id=ev.id,
                asset_type="snapshot",
                storage_uri=f"/tmp/fake_snap_{idx}.jpg",
                mime_type="image/jpeg",
                face_blurred=True,
            )
        )
    await db_session.commit()

    query_count = 0
    sync_engine = db_session.bind.sync_engine

    def _count_queries(*_args, **_kwargs) -> None:
        nonlocal query_count
        query_count += 1

    sa_event.listen(sync_engine, "before_cursor_execute", _count_queries)
    try:
        items = await list_incidents(db_session, limit=50)
    finally:
        sa_event.remove(sync_engine, "before_cursor_execute", _count_queries)

    assert len(items) == 12
    assert query_count <= 4, f"Expected constant batched queries (<=4), observed {query_count}"
    assert all(item.camera_code == "CAM-BATCH-1" for item in items)
    assert all(item.local_track_label == "Person #101" for item in items)
    assert all(item.thumbnail_url is not None for item in items)

    page1 = await list_incidents(db_session, limit=5, offset=0)
    page2 = await list_incidents(db_session, limit=5, offset=5)
    assert len(page1) == 5
    assert len(page2) == 5
    assert {i.id for i in page1}.isdisjoint({i.id for i in page2})


@pytest.mark.asyncio
async def test_ws_notifications_broadcast_after_db_commit(
    client: AsyncClient, db_session: AsyncSession, tmp_path: Path
) -> None:
    """WebSocket notifications must fire only AFTER Postgres commits the incident & notification."""
    from uuid import UUID
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.core.config import get_settings
    from app.models import Event, Notification
    from app.services.notification_service import ws_notification_manager

    orig_det = detection_manager.get_provider()
    orig_broadcast = ws_notification_manager.broadcast_json
    observed_visible_in_new_conn: list[bool] = []
    settings = get_settings()

    async def spy_broadcast(payload: dict) -> None:
        verify_engine = create_async_engine(settings.TEST_DATABASE_URL, echo=False)
        try:
            async_maker = async_sessionmaker(bind=verify_engine, expire_on_commit=False)
            async with async_maker() as fresh_db:
                ev_row = (
                    await fresh_db.execute(
                        select(Event).where(Event.id == UUID(payload["event_id"]))
                    )
                ).scalar_one_or_none()
                notif_row = (
                    await fresh_db.execute(
                        select(Notification).where(
                            Notification.id == UUID(payload["notification_id"])
                        )
                    )
                ).scalar_one_or_none()
                observed_visible_in_new_conn.append(
                    ev_row is not None and notif_row is not None
                )
        finally:
            await verify_engine.dispose()

    ws_notification_manager.broadcast_json = spy_broadcast  # type: ignore[method-assign]
    detection_manager.set_provider(IncidentFixtureDetector())

    try:
        cam_resp = await client.post(
            "/api/v1/cameras",
            json={
                "camera_code": "CAM-WS-COMMIT",
                "name": "WS Commit Cam",
                "location": "Vault",
                "stream_type": "upload",
            },
        )
        cam_id = cam_resp.json()["id"]
        await client.post(
            f"/api/v1/cameras/{cam_id}/zones",
            json={
                "zone_key": "vault_zone",
                "name": "Vault Restricted",
                "zone_type": "restricted_area",
                "polygon_points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "is_restricted": True,
            },
        )
        mp4 = _create_sample_mp4(tmp_path / "ws_commit.mp4", frames=6)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                data={"camera_id": cam_id},
                files={"file": ("ws_commit.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        run_resp = await client.post(
            f"/api/v1/videos/{vid_id}/detect-incidents",
            json={"sample_count": 6},
        )
        assert run_resp.status_code == 200
        assert run_resp.json()["incidents_created"] >= 1
        assert observed_visible_in_new_conn, "Expected at least one WS alert broadcast"
        assert all(observed_visible_in_new_conn), (
            "WS notification fired BEFORE Postgres commit became visible to other connections!"
        )

        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        ws_notification_manager.broadcast_json = orig_broadcast  # type: ignore[method-assign]
        detection_manager.set_provider(orig_det)


@pytest.mark.asyncio
async def test_nlp_open_action_rules_hand_raise_jump_run_and_custom(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """Smart Rules interpret lifting a hand, jumping, running, and custom actions cleanly and require activation."""
    from types import SimpleNamespace
    from app.services.event_engine import (
        resolve_activity_incident_mapping,
        select_matching_active_rule,
        should_emit_incident,
    )

    nlp_manager.set_provider(None)

    cases = [
        ("Alert me if someone lifts a hand.", "hand_raised"),
        ("Notify me if anyone is jumping.", "jumping"),
        ("Alert me if someone is running.", "running"),
        ("Alert me if someone starts fighting.", "physical_altercation"),
        ("Alert me if someone is clapping.", "custom_action"),
    ]
    created_rule_ids: list[str] = []
    for prompt_text, expected_type in cases:
        resp = await client.post(
            "/api/v1/nlp/interpret",
            json={"prompt": prompt_text, "save_as_draft": True},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_valid"] is True, f"Expected valid parse for {prompt_text!r}"
        assert body["proposed_rule"]["event_type"] == expected_type
        assert body["draft_rule"] is not None
        created_rule_ids.append(body["draft_rule"]["id"])
        if expected_type == "custom_action":
            assert "clapping" in body["proposed_rule"]["conditions"]["watched_actions"]

    # Verify custom_action matching filters strictly by watched_actions and never catches WALKING
    clap_rule = SimpleNamespace(
        id="r-clap",
        rule_name="Clapping Rule",
        event_type="custom_action",
        target_class="person",
        camera_id=None,
        zone_id=None,
        schedule={"start": "00:00", "end": "23:59", "timezone": "Asia/Kolkata"},
        conditions={"watched_actions": ["clapping"], "keywords": ["clapping"]},
    )
    now = datetime.now(UTC)

    walk_type, _ = resolve_activity_incident_mapping("WALKING")
    assert (
        select_matching_active_rule(
            [clap_rule],
            rule_event_type=walk_type,
            camera_id=None,
            zone_id=None,
            event_ts=now,
            evidence_summary="Person #101 tracked walking.",
            target_class="PERSON",
            activity_label="WALKING",
        )
        is None
    )

    clap_type, clap_cat = resolve_activity_incident_mapping("CLAPPING")
    assert clap_type == "custom_action"
    assert clap_cat == "custom_action_clapping"
    matched_clap = select_matching_active_rule(
        [clap_rule],
        rule_event_type=clap_type,
        camera_id=None,
        zone_id=None,
        event_ts=now,
        evidence_summary="Clip action prediction 'CLAPPING' (raw: clapping hands).",
        target_class="PERSON",
        activity_label="CLAPPING",
    )
    assert matched_clap is clap_rule

    # HAND_RAISED / JUMPING / RUNNING never alert without an active matching rule
    assert should_emit_incident(True, "HAND_RAISED", None) is False
    assert should_emit_incident(True, "JUMPING", None) is False
    assert should_emit_incident(True, "RUNNING", None) is False

    hand_rule = SimpleNamespace(
        id="r-hand",
        rule_name="Hand Raised Rule",
        event_type="hand_raised",
        target_class="person",
        camera_id=None,
        zone_id=None,
        schedule={"start": "00:00", "end": "23:59", "timezone": "Asia/Kolkata"},
        conditions={"watched_actions": [], "keywords": ["hand"]},
    )
    hand_type, hand_cat = resolve_activity_incident_mapping("HAND_RAISED")
    assert hand_type == "hand_raised"
    assert hand_cat == "hand_raised_detected"
    matched_hand = select_matching_active_rule(
        [hand_rule],
        rule_event_type=hand_type,
        camera_id=None,
        zone_id=None,
        event_ts=now,
        evidence_summary="Person #101 raised a hand above shoulder/head level.",
        target_class="PERSON",
        activity_label="HAND_RAISED",
    )
    assert matched_hand is hand_rule
    assert should_emit_incident(True, "HAND_RAISED", matched_hand) is True

    for rid in created_rule_ids:
        await client.delete(f"/api/v1/rules/{rid}")

