"""Tests for health, system status, and dashboard overview endpoints."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint_reports_postgres_and_storage(client: AsyncClient) -> None:
    """GET /api/v1/health should verify live PostgreSQL and local storage."""
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database"]["status"] == "healthy"
    assert data["storage"]["status"] == "healthy"


@pytest.mark.asyncio
async def test_system_status_reports_honest_phase_readiness(client: AsyncClient) -> None:
    """GET /api/v1/system/status should expose phase readiness without faking unbuilt modules."""
    response = await client.get("/api/v1/system/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["display_timezone"] == "Asia/Kolkata"
    assert data["runtime"]["python_version"]
    phase_map = {p["phase"]: p["status"] for p in data["phases"]}
    assert phase_map[1] == "implemented"
    assert phase_map[2] == "implemented"
    assert phase_map[3] == "implemented"
    assert phase_map[4] == "implemented"
    assert phase_map[5] == "implemented"
    assert phase_map[6] == "implemented"
    assert phase_map[7] == "implemented"
    assert phase_map[8] == "implemented"
    assert phase_map[9] == "implemented"


@pytest.mark.asyncio
async def test_overview_endpoint_returns_zero_counts_initially(client: AsyncClient) -> None:
    """GET /api/v1/overview should return zero counts on a clean database."""
    response = await client.get("/api/v1/overview")
    assert response.status_code == 200
    data = response.json()
    assert data["total_cameras"] == 0
    assert data["connected_cameras"] == 0
    assert data["disconnected_cameras"] == 0
    assert data["active_tracks"] == 0
    assert data["events_requiring_review"] == 0
    assert data["cameras"] == []


@pytest.mark.asyncio
async def test_storage_and_cache_abstractions() -> None:
    """StorageManager and TransientStateManager handle local, Redis fallback, and missing MinIO."""
    from app.core.config import Settings
    from app.services.cache_service import InMemoryStateStore
    from app.services.storage_service import storage_manager

    store = InMemoryStateStore()
    store.set_json("k1", {"value": 42}, ttl_seconds=60)
    assert store.get_json("k1") == {"value": 42}
    store.delete("k1")
    assert store.get_json("k1") is None

    store.set_json("soon", {"value": 99}, ttl_seconds=1)
    with store._lock:
        _, payload = store._items["soon"]
        store._items["soon"] = (0.0, payload)
    assert store.get_json("soon") is None

    ok, detail = storage_manager.get_backend(Settings()).health_check()
    assert ok is True
    assert "storage writable" in detail

    with pytest.raises(RuntimeError):
        storage_manager.get_backend(
            Settings(STORAGE_BACKEND="minio", MINIO_ENDPOINT="")
        )


@pytest.mark.asyncio
async def test_minio_backend_read_write_range_and_cache(tmp_path) -> None:
    """MinioS3StorageBackend handles bucket init, streaming bytes/files, HTTP Range, and cache cleanup."""
    from fastapi import HTTPException
    from starlette.requests import Request

    from app.core.config import Settings
    from app.services.storage_service import (
        MinioS3StorageBackend,
        build_storage_media_response,
        storage_manager,
    )

    class FakeS3Body:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._pos = 0

        def read(self, amt: int | None = None) -> bytes:
            if amt is None:
                chunk = self._data[self._pos :]
                self._pos = len(self._data)
                return chunk
            chunk = self._data[self._pos : self._pos + amt]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            return None

    class FakeS3Error(Exception):
        def __init__(self, code: str, status_code: int) -> None:
            super().__init__(code)
            self.response = {
                "Error": {"Code": code},
                "ResponseMetadata": {"HTTPStatusCode": status_code},
            }

    class FakeS3Client:
        def __init__(self) -> None:
            self.buckets: set[str] = set()
            self.objects: dict[tuple[str, str], tuple[bytes, str | None]] = {}

        def head_bucket(self, Bucket: str) -> dict:
            if Bucket not in self.buckets:
                raise FakeS3Error("NoSuchBucket", 404)
            return {}

        def create_bucket(self, Bucket: str) -> dict:
            self.buckets.add(Bucket)
            return {}

        def put_object(
            self, Bucket: str, Key: str, Body: bytes, ContentType: str | None = None
        ) -> dict:
            self.objects[(Bucket, Key)] = (bytes(Body), ContentType)
            return {}

        def head_object(self, Bucket: str, Key: str) -> dict:
            if (Bucket, Key) not in self.objects:
                raise FakeS3Error("NoSuchKey", 404)
            data, ctype = self.objects[(Bucket, Key)]
            return {"ContentLength": len(data), "ContentType": ctype}

        def get_object(
            self, Bucket: str, Key: str, Range: str | None = None
        ) -> dict:
            if (Bucket, Key) not in self.objects:
                raise FakeS3Error("NoSuchKey", 404)
            data, ctype = self.objects[(Bucket, Key)]
            if Range and Range.startswith("bytes="):
                start_s, end_s = Range[len("bytes=") :].split("-", 1)
                start = int(start_s)
                end = int(end_s) if end_s else len(data) - 1
                data = data[start : end + 1]
            return {"Body": FakeS3Body(data), "ContentType": ctype}

        def delete_object(self, Bucket: str, Key: str) -> dict:
            self.objects.pop((Bucket, Key), None)
            return {}

    cfg = Settings(
        STORAGE_BACKEND="minio",
        STORAGE_ROOT=str(tmp_path),
        MINIO_ENDPOINT="http://127.0.0.1:9000",
        MINIO_ACCESS_KEY="minioadmin",
        MINIO_SECRET_KEY="change_me_minio",
        MINIO_BUCKET="test-bucket",
    )
    fake_client = FakeS3Client()
    backend = MinioS3StorageBackend(cfg, client=fake_client)

    ok, detail = backend.health_check()
    assert ok is True
    assert "test-bucket" in detail
    assert "test-bucket" in fake_client.buckets

    uri = backend.write_bytes("snapshots/test.jpg", b"0123456789", content_type="image/jpeg")
    assert uri == "s3://test-bucket/snapshots/test.jpg"
    assert backend.object_exists(uri) is True
    assert backend.read_bytes(uri) == b"0123456789"
    assert backend.stat_object(uri) == (10, "image/jpeg")
    assert b"".join(backend.iter_range(uri, start=2, end=5)) == b"2345"

    src_file = tmp_path / "staging.mp4"
    src_file.write_bytes(b"video-bytes")
    file_uri = backend.write_file(
        "uploads/clip.mp4", src_file, content_type="video/mp4", remove_source=True
    )
    assert not src_file.exists()
    assert file_uri == "s3://test-bucket/uploads/clip.mp4"

    with backend.local_file_path(file_uri) as cached_path:
        assert cached_path.exists()
        assert cached_path.read_bytes() == b"video-bytes"

    # Wire backend into manager briefly to test build_storage_media_response
    prev_key = storage_manager._cached_key
    prev_backend = storage_manager._cached_backend
    try:
        storage_manager._cached_key = (
            "minio",
            cfg.MINIO_ENDPOINT,
            cfg.MINIO_ACCESS_KEY,
            cfg.MINIO_SECRET_KEY,
            cfg.MINIO_BUCKET,
        )
        storage_manager._cached_backend = backend

        req_full = Request({"type": "http", "headers": []})
        resp_full = build_storage_media_response(
            uri, "image/jpeg", request=req_full, settings=cfg
        )
        assert resp_full.status_code == 200
        assert resp_full.headers["content-length"] == "10"

        req_range = Request({"type": "http", "headers": [(b"range", b"bytes=2-5")]})
        resp_range = build_storage_media_response(
            uri, "image/jpeg", request=req_range, settings=cfg
        )
        assert resp_range.status_code == 206
        assert resp_range.headers["content-range"] == "bytes 2-5/10"

        req_bad = Request({"type": "http", "headers": [(b"range", b"bytes=50-99")]})
        with pytest.raises(HTTPException) as exc_info:
            build_storage_media_response(uri, "image/jpeg", request=req_bad, settings=cfg)
        assert exc_info.value.status_code == 416
    finally:
        storage_manager._cached_key = prev_key
        storage_manager._cached_backend = prev_backend

    assert backend.delete_object(file_uri) is True
    assert backend.object_exists(file_uri) is False
    assert not cached_path.exists()

