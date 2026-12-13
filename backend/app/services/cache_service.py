"""Transient state store supporting single-process memory and optional Redis."""

import json
import logging
import threading
import time
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger("sentinelsight.cache")


class InMemoryStateStore:
    """Thread-safe TTL key-value store for single-worker development."""

    backend_name = "in_memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, tuple[float | None, str]] = {}

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int = 300) -> None:
        expires_at = time.monotonic() + ttl_seconds if ttl_seconds > 0 else None
        payload = json.dumps(value)
        with self._lock:
            self._items[key] = (expires_at, payload)

    def get_json(self, key: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            expires_at, payload = entry
            if expires_at is not None and now >= expires_at:
                self._items.pop(key, None)
                return None
        return json.loads(payload)

    def delete(self, key: str) -> None:
        with self._lock:
            self._items.pop(key, None)

    def health_check(self) -> tuple[bool, str]:
        return True, "In-memory transient state store active."


class TransientStateManager:
    """Provides transient state caching with optional Redis backend when installed & configured."""

    def __init__(self) -> None:
        self._memory = InMemoryStateStore()
        self._redis_client = None
        self._redis_checked = False

    def _get_redis(self):
        if self._redis_checked:
            return self._redis_client
        self._redis_checked = True
        settings = get_settings()
        if not settings.REDIS_URL:
            return None
        try:
            import redis
        except ImportError:
            logger.info(
                "REDIS_URL is configured (%s) but 'redis' Python package is not installed; using in-memory store.",
                settings.REDIS_URL,
            )
            return None
        try:
            client = redis.Redis.from_url(
                settings.REDIS_URL, decode_responses=True, socket_connect_timeout=1.0
            )
            client.ping()
            self._redis_client = client
            logger.info("Connected to Redis transient state store.")
        except Exception as exc:
            logger.warning(
                "Redis unavailable (%s); falling back to in-memory state store.", exc
            )
            self._redis_client = None
        return self._redis_client

    def set_json(self, key: str, value: dict[str, Any], ttl_seconds: int = 300) -> None:
        self._memory.set_json(key, value, ttl_seconds=ttl_seconds)
        rc = self._get_redis()
        if rc is not None:
            try:
                rc.setex(key, max(1, ttl_seconds), json.dumps(value))
            except Exception as exc:
                logger.warning("Failed to mirror state key '%s' to Redis: %s", key, exc)

    def get_json(self, key: str) -> dict[str, Any] | None:
        rc = self._get_redis()
        if rc is not None:
            try:
                raw = rc.get(key)
                if raw:
                    return json.loads(raw)
            except Exception as exc:
                logger.warning("Failed to read state key '%s' from Redis: %s", key, exc)
        return self._memory.get_json(key)

    def delete(self, key: str) -> None:
        self._memory.delete(key)
        rc = self._get_redis()
        if rc is not None:
            try:
                rc.delete(key)
            except Exception as exc:
                logger.warning("Failed to delete state key '%s' from Redis: %s", key, exc)

    def backend_summary(self) -> str:
        if self._get_redis() is not None:
            return "redis"
        return "in_memory"


state_store = TransientStateManager()
