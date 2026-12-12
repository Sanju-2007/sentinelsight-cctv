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

