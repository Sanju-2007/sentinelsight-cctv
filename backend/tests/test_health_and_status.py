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

