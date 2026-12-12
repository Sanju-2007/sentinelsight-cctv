"""Pluggable object storage abstraction supporting local development disk and MinIO/S3."""

import logging
from pathlib import Path
from typing import Protocol

from app.core.config import REPO_ROOT, Settings, get_settings

logger = logging.getLogger("sentinelsight.storage")


class StorageBackend(Protocol):
    """Interface for storing and checking evidence snapshots, clips, and video uploads."""

    backend_name: str

    def resolve_dir(self, raw_path: str) -> Path: ...
    def write_bytes(self, relative_key: str, data: bytes) -> str: ...
    def delete_object(self, storage_uri: str) -> bool: ...
    def health_check(self) -> tuple[bool, str]: ...


class LocalStorageBackend:
    """Local filesystem storage backend for development and single-node installs."""

    backend_name = "local"

    def resolve_dir(self, raw_path: str) -> Path:
        path = Path(raw_path)
        resolved = path if path.is_absolute() else REPO_ROOT / path
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def write_bytes(self, relative_key: str, data: bytes) -> str:
        settings = get_settings()
        root = self.resolve_dir(settings.STORAGE_ROOT)
        target = root / relative_key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return str(target)

    def delete_object(self, storage_uri: str) -> bool:
        path = Path(storage_uri)
        existed = path.exists()
        path.unlink(missing_ok=True)
        return existed

    def health_check(self) -> tuple[bool, str]:
        settings = get_settings()
        root = self.resolve_dir(settings.STORAGE_ROOT)
        probe = root / ".healthcheck"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, f"Local development storage writable at {root}."


class MinioS3StorageBackend:
    """MinIO / S3-compatible object storage backend (uses boto3 when configured)."""

    backend_name = "minio"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._local_cache = LocalStorageBackend()
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "STORAGE_BACKEND=minio configured, but 'boto3' is not installed."
            ) from exc

        self._client = boto3.client(
            "s3",
            endpoint_url=settings.MINIO_ENDPOINT,
            aws_access_key_id=settings.MINIO_ACCESS_KEY,
            aws_secret_access_key=settings.MINIO_SECRET_KEY,
        )

    def resolve_dir(self, raw_path: str) -> Path:
        return self._local_cache.resolve_dir(raw_path)

    def write_bytes(self, relative_key: str, data: bytes) -> str:
        self._client.put_object(
            Bucket=self._settings.MINIO_BUCKET, Key=relative_key, Body=data
        )
        return f"s3://{self._settings.MINIO_BUCKET}/{relative_key}"

    def delete_object(self, storage_uri: str) -> bool:
        if storage_uri.startswith("s3://"):
            _, rest = storage_uri.split("s3://", 1)
            bucket, key = rest.split("/", 1)
            self._client.delete_object(Bucket=bucket, Key=key)
            return True
        return self._local_cache.delete_object(storage_uri)

    def health_check(self) -> tuple[bool, str]:
        self._client.head_bucket(Bucket=self._settings.MINIO_BUCKET)
        return True, f"MinIO/S3 bucket '{self._settings.MINIO_BUCKET}' reachable."


class StorageManager:
    """Selects and caches the configured storage backend."""

    def get_backend(self, settings: Settings | None = None) -> StorageBackend:
        cfg = settings or get_settings()
        if cfg.STORAGE_BACKEND.lower() == "minio":
            if not cfg.MINIO_ENDPOINT:
                raise RuntimeError(
                    "STORAGE_BACKEND=minio requires MINIO_ENDPOINT to be set."
                )
            return MinioS3StorageBackend(cfg)
        return LocalStorageBackend()


storage_manager = StorageManager()
