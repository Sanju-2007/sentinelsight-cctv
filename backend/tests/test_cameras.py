"""Tests for camera CRUD, RTSP credential masking, and audit logging."""

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import decrypt_secret
from app.models import AuditLog, Camera


@pytest.mark.asyncio
async def test_create_camera_masks_rtsp_credentials_and_writes_audit(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    """Creating a camera must redact embedded RTSP credentials in responses and audit logs."""
    payload = {
        "camera_code": "CAM-AISLE-01",
        "name": "Aisle 1 North",
        "location": "Supermarket Aisle 1",
        "stream_type": "rtsp",
        "stream_url": "rtsp://operator:SuperSecret99@192.168.1.25:554/h264",
        "fps_target": 5,
    }
    resp = await client.post("/api/v1/cameras", json=payload)
    assert resp.status_code == 201
    body = resp.json()
    assert body["camera_code"] == "CAM-AISLE-01"
    assert body["stream_url_masked"] == "rtsp://***:***@192.168.1.25:554/h264"
    assert "SuperSecret99" not in resp.text
    assert body["status"] == "disconnected"

    audit_rows = (await db_session.execute(select(AuditLog))).scalars().all()
    assert len(audit_rows) == 1
    assert audit_rows[0].action == "camera.created"
    assert "SuperSecret99" not in str(audit_rows[0].details)

    cam_row = (await db_session.execute(select(Camera).where(Camera.camera_code == "CAM-AISLE-01"))).scalar_one()
    assert cam_row.stream_url_secret is not None
    assert cam_row.stream_url_secret.startswith("enc:v1:")
    assert "SuperSecret99" not in cam_row.stream_url_secret
    assert (
        decrypt_secret(cam_row.stream_url_secret, get_settings().SECRET_KEY)
        == "rtsp://operator:SuperSecret99@192.168.1.25:554/h264"
    )


@pytest.mark.asyncio
async def test_duplicate_camera_code_returns_409(client: AsyncClient) -> None:
    """Registering a duplicate camera_code must return 409 Conflict."""
    payload = {
        "camera_code": "CAM-DUP-01",
        "name": "Entrance Cam",
        "location": "Main Gate",
        "stream_type": "upload",
    }
    first = await client.post("/api/v1/cameras", json=payload)
    assert first.status_code == 201
    second = await client.post("/api/v1/cameras", json=payload)
    assert second.status_code == 409


@pytest.mark.asyncio
async def test_update_and_delete_camera_lifecycle(client: AsyncClient) -> None:
    """PATCH and DELETE /api/v1/cameras/{id} should persist updates and remove records."""
    create_resp = await client.post(
        "/api/v1/cameras",
        json={
            "camera_code": "CAM-EXIT-02",
            "name": "Exit Gate",
            "location": "South Exit",
            "stream_type": "rtsp",
            "stream_url": "rtsp://user:pw@10.0.0.12:554/live",
        },
    )
    cam_id = create_resp.json()["id"]

    patch_resp = await client.patch(
        f"/api/v1/cameras/{cam_id}",
        json={"name": "South Exit Primary", "is_enabled": False},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["name"] == "South Exit Primary"
    assert patch_resp.json()["status"] == "disabled"

    del_resp = await client.delete(f"/api/v1/cameras/{cam_id}")
    assert del_resp.status_code == 204

    get_resp = await client.get(f"/api/v1/cameras/{cam_id}")
    assert get_resp.status_code == 404


@pytest.mark.asyncio
async def test_camera_stream_url_rejects_ssrf_and_arbitrary_file_paths(
    client: AsyncClient,
) -> None:
    """Reject metadata SSRF URLs, file:// paths on RTSP, and files outside STORAGE_ROOT."""
    unsafe_cases = [
        {
            "camera_code": "CAM-SSRF-1",
            "name": "Bad File RTSP",
            "location": "Lab",
            "stream_type": "rtsp",
            "stream_url": "file:///etc/passwd",
        },
        {
            "camera_code": "CAM-SSRF-2",
            "name": "Bad Local File",
            "location": "Lab",
            "stream_type": "file",
            "stream_url": "/etc/passwd",
        },
        {
            "camera_code": "CAM-SSRF-3",
            "name": "Bad Metadata IP",
            "location": "Lab",
            "stream_type": "rtsp",
            "stream_url": "http://169.254.169.254/latest/meta-data/",
        },
        {
            "camera_code": "CAM-SSRF-4",
            "name": "Bad Metadata Host",
            "location": "Lab",
            "stream_type": "rtsp",
            "stream_url": "http://metadata.google.internal/computeMetadata/v1/",
        },
        {
            "camera_code": "CAM-SSRF-5",
            "name": "Upload With URL",
            "location": "Lab",
            "stream_type": "upload",
            "stream_url": "rtsp://127.0.0.1:554/stream",
        },
    ]
    for payload in unsafe_cases:
        resp = await client.post("/api/v1/cameras", json=payload)
        assert resp.status_code == 422, f"Expected 422 for {payload['camera_code']}, got {resp.status_code}"

    # Valid upload camera updated with unsafe URL via PATCH must also be rejected
    cam_ok = await client.post(
        "/api/v1/cameras",
        json={
            "camera_code": "CAM-SAFE-1",
            "name": "Safe Upload Cam",
            "location": "Aisle 2",
            "stream_type": "upload",
        },
    )
    assert cam_ok.status_code == 201
    cam_id = cam_ok.json()["id"]
    bad_patch = await client.patch(
        f"/api/v1/cameras/{cam_id}",
        json={"stream_type": "rtsp", "stream_url": "http://169.254.169.254/latest/meta-data/"},
    )
    assert bad_patch.status_code == 422
