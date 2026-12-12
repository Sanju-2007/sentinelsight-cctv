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
        assert len(detail["evidence_assets"]) == 2
        assert len(detail["observations"]) >= 1

        snap_asset = next(a for a in detail["evidence_assets"] if a["asset_type"] == "snapshot")
        clip_asset = next(a for a in detail["evidence_assets"] if a["asset_type"] == "full_clip")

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

