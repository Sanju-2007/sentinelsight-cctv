"""Tests for Phase 8 Auth/RBAC + settings and Phase 9 pipeline benchmarking."""

import numpy as np
import pytest
from httpx import AsyncClient

from app.core.config import Settings, get_settings
from app.models import AuditLog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.providers.detectors import DetectionBox, DetectorHealth, RTDetrV2Detector
from app.services.detection_service import detection_manager


class BenchFixtureDetector:
    name = "Benchmark Fixture Detector"
    provider = "test_fixture"
    version = "bench-v1"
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
            avg_latency_ms=1.5,
            detail="Benchmark test detector.",
            supported_classes=["PERSON"],
        )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        return [
            DetectionBox("PERSON", "person", 0.90, (50.0, 60.0, 140.0, 260.0), self.version)
        ]


@pytest.mark.asyncio
async def test_auth_bootstrap_login_and_rbac_enforcement(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """Enforce 401 when unauthenticated and 403 when viewer attempts privileged actions."""
    settings = get_settings()
    orig_auth = settings.AUTH_REQUIRED
    settings.AUTH_REQUIRED = True

    try:
        # Unauthenticated camera creation -> 401
        unauth = await client.post(
            "/api/v1/cameras",
            json={
                "camera_code": "CAM-AUTH-1",
                "name": "Auth Cam",
                "location": "Gate",
                "stream_type": "rtsp",
            },
        )
        assert unauth.status_code == 401

        # Bootstrap initial admin
        boot = await client.post(
            "/api/v1/auth/bootstrap",
            json={
                "email": "admin@store.local",
                "full_name": "Security Admin",
                "password": "StrongPassword!123",
            },
        )
        assert boot.status_code == 201
        admin_token = boot.json()["access_token"]
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        # Second bootstrap attempt blocked
        boot2 = await client.post(
            "/api/v1/auth/bootstrap",
            json={
                "email": "attacker@store.local",
                "full_name": "Rogue",
                "password": "StrongPassword!123",
            },
        )
        assert boot2.status_code == 403

        # Admin creates a viewer user
        create_viewer = await client.post(
            "/api/v1/auth/users",
            headers=admin_headers,
            json={
                "email": "viewer@store.local",
                "full_name": "ReadOnly Viewer",
                "password": "ViewerPassword!123",
                "role_name": "viewer",
            },
        )
        assert create_viewer.status_code == 201

        # Viewer logs in
        login_resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "viewer@store.local", "password": "ViewerPassword!123"},
        )
        assert login_resp.status_code == 200
        viewer_headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

        # Viewer cannot create camera, update settings, or create draft rule -> 403
        assert (
            await client.post(
                "/api/v1/cameras",
                headers=viewer_headers,
                json={
                    "camera_code": "CAM-VIEWER",
                    "name": "Denied",
                    "location": "Denied",
                    "stream_type": "rtsp",
                },
            )
        ).status_code == 403

        assert (
            await client.patch(
                "/api/v1/system/settings",
                headers=viewer_headers,
                json={"evidence_retention_days": 14},
            )
        ).status_code == 403

        # Admin can update settings and create camera
        upd = await client.patch(
            "/api/v1/system/settings",
            headers=admin_headers,
            json={"evidence_retention_days": 45},
        )
        assert upd.status_code == 200
        assert upd.json()["evidence_retention_days"] == 45

        cam_ok = await client.post(
            "/api/v1/cameras",
            headers=admin_headers,
            json={
                "camera_code": "CAM-AUTH-OK",
                "name": "Authorized Cam",
                "location": "Front Gate",
                "stream_type": "rtsp",
            },
        )
        assert cam_ok.status_code == 201

        # Verify real actor attribution on AuditLog & RBAC on previously open endpoints
        audit_cam = (
            await db_session.execute(
                select(AuditLog).where(AuditLog.action == "camera.created")
            )
        ).scalar_one()
        assert audit_cam.actor_label == "admin@store.local"
        assert audit_cam.actor_id is not None

        assert (
            await client.post(
                "/api/v1/nlp/interpret",
                headers=viewer_headers,
                json={"prompt": "Alert me if suspicious", "save_as_draft": False},
            )
        ).status_code == 403
        assert (
            await client.post("/api/v1/models/detector/load", headers=viewer_headers)
        ).status_code == 403
        # HttpOnly session cookie set by login authenticates cookie-only requests cleanly and logout clears it
        assert "ss_access_token" in login_resp.cookies
        client.cookies.clear()
        assert (await client.get("/api/v1/videos")).status_code == 401

        login2 = await client.post(
            "/api/v1/auth/login",
            json={"email": "viewer@store.local", "password": "ViewerPassword!123"},
        )
        assert login2.status_code == 200
        assert (await client.get("/api/v1/videos")).status_code == 200

        logout_resp = await client.post("/api/v1/auth/logout")
        assert logout_resp.status_code == 204
        assert "Max-Age=0" in logout_resp.headers.get("set-cookie", "")
        assert (await client.get("/api/v1/videos")).status_code == 401
    finally:
        settings.AUTH_REQUIRED = orig_auth
        settings.EVIDENCE_RETENTION_DAYS = 30


def test_production_config_rejects_insecure_defaults() -> None:
    """Production/staging settings must refuse default SECRET_KEY, disabled auth, or DEBUG=true."""
    with pytest.raises(ValueError, match="SECRET_KEY"):
        Settings(APP_ENV="production", AUTH_REQUIRED=True, DEBUG=False)

    with pytest.raises(ValueError, match="AUTH_REQUIRED"):
        Settings(
            APP_ENV="production",
            SECRET_KEY="A" * 40,
            AUTH_REQUIRED=False,
            DEBUG=False,
        )

    with pytest.raises(ValueError, match="DEBUG"):
        Settings(
            APP_ENV="production",
            SECRET_KEY="A" * 40,
            AUTH_REQUIRED=True,
            DEBUG=True,
        )

    valid_prod = Settings(
        APP_ENV="production",
        SECRET_KEY="S" * 40,
        AUTH_REQUIRED=True,
        DEBUG=False,
    )
    assert valid_prod.AUTH_REQUIRED is True


@pytest.mark.asyncio
async def test_pipeline_benchmark_endpoint_and_503_guard(client: AsyncClient) -> None:
    """Benchmark endpoint returns 503 if detector unloaded and real metrics when loaded."""
    original = detection_manager.get_provider()
    detection_manager.set_provider(RTDetrV2Detector())

    try:
        r503 = await client.post("/api/v1/models/benchmark", json={"max_frames": 4})
        assert r503.status_code == 503

        detection_manager.set_provider(BenchFixtureDetector())
        r200 = await client.post("/api/v1/models/benchmark", json={"max_frames": 5})
        assert r200.status_code == 200
        data = r200.json()
        assert data["frames_evaluated"] == 5
        assert data["total_detections"] == 5
        assert data["tracks_assigned"] == 1
        assert data["end_to_end_fps"] > 0
        assert data["avg_detector_latency_ms"] >= 0
    finally:
        detection_manager.set_provider(original)


@pytest.mark.asyncio
async def test_runtime_settings_persist_to_postgres(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """PATCH /api/v1/system/settings persists to system_settings and hydrates fresh Settings."""
    from app.models import SystemSetting
    from app.services.system_service import load_persisted_runtime_settings

    settings = get_settings()
    orig_retention = settings.EVIDENCE_RETENTION_DAYS
    try:
        patch_resp = await client.patch(
            "/api/v1/system/settings",
            json={"evidence_retention_days": 45},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["evidence_retention_days"] == 45

        row = (
            await db_session.execute(
                select(SystemSetting).where(SystemSetting.setting_key == "runtime_config")
            )
        ).scalar_one_or_none()
        assert row is not None
        assert row.config["evidence_retention_days"] == 45

        fresh_settings = Settings()
        assert fresh_settings.EVIDENCE_RETENTION_DAYS == 30
        loaded = await load_persisted_runtime_settings(db_session, fresh_settings)
        assert loaded == {"evidence_retention_days": 45}
        assert fresh_settings.EVIDENCE_RETENTION_DAYS == 45
    finally:
        settings.EVIDENCE_RETENTION_DAYS = orig_retention


@pytest.mark.asyncio
async def test_jwt_revocation_rate_limit_auth_status_and_viewer_media_rbac(
    client: AsyncClient, db_session: AsyncSession, tmp_path
) -> None:
    """Verify /auth/status works pre-login, logout/deactivation revokes JWTs, login rate limits, and viewer evidence RBAC."""
    from uuid import uuid4
    from app.models import Camera, Event, EvidenceAsset

    settings = get_settings()
    orig_auth = settings.AUTH_REQUIRED
    orig_max = settings.AUTH_LOGIN_MAX_ATTEMPTS
    orig_win = settings.AUTH_LOGIN_WINDOW_SECONDS
    settings.AUTH_REQUIRED = True
    settings.AUTH_LOGIN_MAX_ATTEMPTS = 3
    settings.AUTH_LOGIN_WINDOW_SECONDS = 120

    try:
        # 1. /auth/status must return 200 (not 401) when unauthenticated under AUTH_REQUIRED=true
        st_unauth = await client.get("/api/v1/auth/status")
        assert st_unauth.status_code == 200
        st_body = st_unauth.json()
        assert st_body["auth_required"] is True
        assert st_body["has_users"] is False
        assert st_body["current_user"]["is_authenticated"] is False

        boot = await client.post(
            "/api/v1/auth/bootstrap",
            json={
                "email": "sec-admin@store.local",
                "full_name": "Sec Admin",
                "password": "AdminPassword!123",
            },
        )
        assert boot.status_code == 201
        admin_token = boot.json()["access_token"]
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        client.cookies.clear()

        # Create a viewer user
        v_resp = await client.post(
            "/api/v1/auth/users",
            headers=admin_headers,
            json={
                "email": "sec-viewer@store.local",
                "full_name": "Viewer User",
                "password": "ViewerPassword!123",
                "role_name": "viewer",
            },
        )
        assert v_resp.status_code == 201
        viewer_id = v_resp.json()["id"]

        # 2. Seed camera, event, snapshot asset, and clip asset directly to test viewer RBAC
        snap_file = tmp_path / "snap.jpg"
        snap_file.write_bytes(b"fake-jpg-snapshot")
        clip_file = tmp_path / "clip.mp4"
        clip_file.write_bytes(b"fake-mp4-clip")

        cam = Camera(
            camera_code="CAM-RBAC-1",
            name="RBAC Cam",
            location="Zone 1",
            stream_type="upload",
        )
        db_session.add(cam)
        await db_session.flush()
        ev = Event(
            incident_code=f"INC-RBAC-{uuid4().hex[:6]}",
            event_category="possible_restricted_area_entry",
            camera_id=cam.id,
            state="candidate",
            review_status="pending_review",
        )
        db_session.add(ev)
        await db_session.flush()
        snap_asset = EvidenceAsset(
            event_id=ev.id,
            asset_type="snapshot",
            storage_uri=str(snap_file),
            mime_type="image/jpeg",
            face_blurred=True,
        )
        clip_asset = EvidenceAsset(
            event_id=ev.id,
            asset_type="full_clip",
            storage_uri=str(clip_file),
            mime_type="video/mp4",
            face_blurred=False,
        )
        db_session.add_all([snap_asset, clip_asset])
        await db_session.commit()

        # Viewer logs in
        v_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "sec-viewer@store.local", "password": "ViewerPassword!123"},
        )
        assert v_login.status_code == 200
        viewer_token = v_login.json()["access_token"]
        viewer_headers = {"Authorization": f"Bearer {viewer_token}"}
        client.cookies.clear()

        # Viewer gets snapshot thumbnail URL, NOT restricted clip/face URLs, and 403 on clip download
        inc_list = await client.get("/api/v1/incidents", headers=viewer_headers)
        assert inc_list.status_code == 200
        item = inc_list.json()[0]
        assert item["thumbnail_url"] is not None
        assert item["clip_url"] is None
        assert item["face_url"] is None

        snap_dl = await client.get(
            f"/api/v1/evidence/{snap_asset.id}", headers=viewer_headers
        )
        assert snap_dl.status_code == 200
        clip_dl = await client.get(
            f"/api/v1/evidence/{clip_asset.id}", headers=viewer_headers
        )
        assert clip_dl.status_code == 403

        # 3. Logout revokes Bearer token immediately via JTI blocklist
        logout_resp = await client.post("/api/v1/auth/logout", headers=viewer_headers)
        assert logout_resp.status_code == 204
        after_logout = await client.get("/api/v1/videos", headers=viewer_headers)
        assert after_logout.status_code == 401

        # 4. Re-login then admin role change/deactivation revokes active Bearer JWT
        v_login2 = await client.post(
            "/api/v1/auth/login",
            json={"email": "sec-viewer@store.local", "password": "ViewerPassword!123"},
        )
        assert v_login2.status_code == 200
        viewer_headers2 = {"Authorization": f"Bearer {v_login2.json()['access_token']}"}
        client.cookies.clear()

        patch_user = await client.patch(
            f"/api/v1/auth/users/{viewer_id}",
            headers=admin_headers,
            json={"role_name": "reviewer"},
        )
        assert patch_user.status_code == 200
        assert (await client.get("/api/v1/videos", headers=viewer_headers2)).status_code == 401

        # 5. Rate limiting triggers 429 on repeated invalid logins
        for _ in range(3):
            fail_resp = await client.post(
                "/api/v1/auth/login",
                json={"email": "sec-viewer@store.local", "password": "wrong-password"},
            )
            assert fail_resp.status_code == 401
        locked_resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "sec-viewer@store.local", "password": "wrong-password"},
        )
        assert locked_resp.status_code == 429
        assert "retry-after" in {k.lower(): v for k, v in locked_resp.headers.items()}
    finally:
        settings.AUTH_REQUIRED = orig_auth
        settings.AUTH_LOGIN_MAX_ATTEMPTS = orig_max
        settings.AUTH_LOGIN_WINDOW_SECONDS = orig_win


@pytest.mark.asyncio
async def test_audit_attribution_across_zones_detection_and_audit_log_endpoint(
    client: AsyncClient, db_session: AsyncSession, tmp_path
) -> None:
    """Zones, video detection/tracking/activities, and /system/audit-logs must attribute the real actor."""
    import cv2

    settings = get_settings()
    orig_auth = settings.AUTH_REQUIRED
    orig_det = detection_manager.get_provider()
    settings.AUTH_REQUIRED = True
    detection_manager.set_provider(BenchFixtureDetector())

    try:
        boot = await client.post(
            "/api/v1/auth/bootstrap",
            json={
                "email": "audit-admin@store.local",
                "full_name": "Audit Admin",
                "password": "AdminPassword!123",
            },
        )
        admin_headers = {"Authorization": f"Bearer {boot.json()['access_token']}"}
        client.cookies.clear()

        op_create = await client.post(
            "/api/v1/auth/users",
            headers=admin_headers,
            json={
                "email": "op-user@store.local",
                "full_name": "Operator User",
                "password": "OpPassword!123",
                "role_name": "operator",
            },
        )
        assert op_create.status_code == 201

        v_create = await client.post(
            "/api/v1/auth/users",
            headers=admin_headers,
            json={
                "email": "viewer-audit@store.local",
                "full_name": "Viewer User",
                "password": "ViewerPassword!123",
                "role_name": "viewer",
            },
        )
        assert v_create.status_code == 201

        op_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "op-user@store.local", "password": "OpPassword!123"},
        )
        op_headers = {"Authorization": f"Bearer {op_login.json()['access_token']}"}
        client.cookies.clear()

        v_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "viewer-audit@store.local", "password": "ViewerPassword!123"},
        )
        viewer_headers = {"Authorization": f"Bearer {v_login.json()['access_token']}"}
        client.cookies.clear()

        cam = await client.post(
            "/api/v1/cameras",
            headers=op_headers,
            json={
                "camera_code": "CAM-AUD-1",
                "name": "Audit Cam",
                "location": "Main",
                "stream_type": "upload",
            },
        )
        cam_id = cam.json()["id"]
        zone = await client.post(
            f"/api/v1/cameras/{cam_id}/zones",
            headers=op_headers,
            json={
                "zone_key": "z1",
                "name": "Zone 1",
                "zone_type": "restricted_area",
                "polygon_points": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "is_restricted": True,
            },
        )
        zone_id = zone.json()["id"]

        mp4 = tmp_path / "aud.mp4"
        fourcc_fn = cv2.VideoWriter_fourcc  # type: ignore[attr-defined]
        w = cv2.VideoWriter(str(mp4), fourcc_fn(*"mp4v"), 5.0, (160, 120))
        for _ in range(4):
            w.write(np.zeros((120, 160, 3), dtype=np.uint8))
        w.release()

        with mp4.open("rb") as f:
            vid = await client.post(
                "/api/v1/videos/upload",
                headers=op_headers,
                data={"camera_id": cam_id},
                files={"file": ("aud.mp4", f, "video/mp4")},
            )
        vid_id = vid.json()["id"]

        assert (
            await client.post(
                f"/api/v1/videos/{vid_id}/detect",
                headers=op_headers,
                json={"sample_count": 2},
            )
        ).status_code == 200
        assert (
            await client.post(
                f"/api/v1/videos/{vid_id}/track",
                headers=op_headers,
                json={"sample_count": 2},
            )
        ).status_code == 200
        assert (
            await client.post(
                f"/api/v1/videos/{vid_id}/analyze-activities",
                headers=op_headers,
                json={"sample_count": 2},
            )
        ).status_code == 200
        assert (
            await client.delete(
                f"/api/v1/cameras/{cam_id}/zones/{zone_id}", headers=op_headers
            )
        ).status_code == 204

        # Viewer forbidden from /system/audit-logs -> 403; admin succeeds -> 200
        assert (
            await client.get("/api/v1/system/audit-logs", headers=viewer_headers)
        ).status_code == 403

        logs_resp = await client.get(
            "/api/v1/system/audit-logs?action_prefix=video.", headers=admin_headers
        )
        assert logs_resp.status_code == 200
        logs = logs_resp.json()
        by_action = {entry["action"]: entry for entry in logs}
        for act in (
            "video.detection_executed",
            "video.tracking_executed",
            "video.activity_analyzed",
        ):
            assert by_action[act]["actor_label"] == "op-user@store.local"

        zone_logs = (
            await client.get(
                "/api/v1/system/audit-logs?action_prefix=camera_zone.",
                headers=admin_headers,
            )
        ).json()
        assert all(z["actor_label"] == "op-user@store.local" for z in zone_logs)

        await client.delete(f"/api/v1/videos/{vid_id}", headers=admin_headers)
    finally:
        settings.AUTH_REQUIRED = orig_auth
        detection_manager.set_provider(orig_det)

