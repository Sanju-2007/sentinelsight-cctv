"""Pluggable object storage abstraction supporting local development disk and MinIO/S3."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
import hashlib
import logging
import os
from pathlib import Path
import shutil
import threading
import uuid
from typing import Any, Protocol

from fastapi import HTTPException, Request, Response, status
from fastapi.responses import FileResponse, StreamingResponse

from app.core.config import REPO_ROOT, Settings, get_settings

logger = logging.getLogger("sentinelsight.storage")
STREAM_CHUNK_BYTES = 512 * 1024  # 512 KiB


def is_remote_uri(storage_uri: str) -> bool:
    """Return True when storage_uri references an S3/MinIO object."""
    return storage_uri.startswith("s3://")


def parse_s3_uri(storage_uri: str) -> tuple[str, str]:
    """Parse an s3://<bucket>/<key> URI into (bucket, key)."""
    if not is_remote_uri(storage_uri):
        raise ValueError(f"Not an s3:// URI: {storage_uri}")
    rest = storage_uri[len("s3://") :]
    if "/" not in rest:
        raise ValueError(f"Malformed s3:// URI (missing key): {storage_uri}")
    bucket, key = rest.split("/", 1)
    if not bucket or not key:
        raise ValueError(f"Malformed s3:// URI: {storage_uri}")
    return bucket, key


class StorageBackend(Protocol):
    """Interface for storing, reading, streaming, and deleting media objects."""

    backend_name: str

    def resolve_dir(self, raw_path: str) -> Path: ...
    def resolve_local_target(self, relative_key: str) -> Path: ...
    def write_bytes(
        self, relative_key: str, data: bytes, content_type: str | None = None
    ) -> str: ...
    def write_file(
        self,
        relative_key: str,
        source_path: Path,
        content_type: str | None = None,
        remove_source: bool = False,
    ) -> str: ...
    def read_bytes(self, storage_uri: str) -> bytes: ...
    def object_exists(self, storage_uri: str) -> bool: ...
    def stat_object(self, storage_uri: str) -> tuple[int, str | None]: ...
    def iter_range(
        self,
        storage_uri: str,
        start: int = 0,
        end: int | None = None,
        chunk_size: int = STREAM_CHUNK_BYTES,
    ) -> Iterator[bytes]: ...
    def local_file_path(self, storage_uri: str) -> AbstractContextManager[Path]: ...
    def delete_object(self, storage_uri: str) -> bool: ...
    def health_check(self) -> tuple[bool, str]: ...


class LocalStorageBackend:
    """Local filesystem storage backend for development and single-node installs."""

    backend_name = "local"

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings

    def _cfg(self) -> Settings:
        return self._settings or get_settings()

    def resolve_dir(self, raw_path: str) -> Path:
        path = Path(raw_path)
        resolved = path if path.is_absolute() else REPO_ROOT / path
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def resolve_local_target(self, relative_key: str) -> Path:
        cfg = self._cfg()
        clean_key = relative_key.lstrip("/")
        prefix_map = (
            ("uploads/", cfg.UPLOAD_DIR),
            ("snapshots/", cfg.SNAPSHOT_DIR),
            ("clips/", cfg.CLIP_DIR),
        )
        for prefix, raw_dir in prefix_map:
            if clean_key.startswith(prefix):
                base = self.resolve_dir(raw_dir)
                target = base / clean_key[len(prefix) :]
                target.parent.mkdir(parents=True, exist_ok=True)
                return target
        root = self.resolve_dir(cfg.STORAGE_ROOT)
        target = root / clean_key
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_bytes(
        self, relative_key: str, data: bytes, content_type: str | None = None
    ) -> str:
        _ = content_type
        target = self.resolve_local_target(relative_key)
        target.write_bytes(data)
        return str(target)

    def write_file(
        self,
        relative_key: str,
        source_path: Path,
        content_type: str | None = None,
        remove_source: bool = False,
    ) -> str:
        _ = content_type
        target = self.resolve_local_target(relative_key)
        if source_path.resolve() == target.resolve():
            return str(target)
        if remove_source:
            shutil.move(str(source_path), str(target))
        else:
            shutil.copyfile(str(source_path), str(target))
        return str(target)

    def read_bytes(self, storage_uri: str) -> bytes:
        return Path(storage_uri).read_bytes()

    def object_exists(self, storage_uri: str) -> bool:
        return Path(storage_uri).is_file()

    def stat_object(self, storage_uri: str) -> tuple[int, str | None]:
        return Path(storage_uri).stat().st_size, None

    def iter_range(
        self,
        storage_uri: str,
        start: int = 0,
        end: int | None = None,
        chunk_size: int = STREAM_CHUNK_BYTES,
    ) -> Iterator[bytes]:
        path = Path(storage_uri)
        file_size = path.stat().st_size
        actual_end = file_size - 1 if end is None else min(end, file_size - 1)
        remaining = max(0, actual_end - start + 1)
        with path.open("rb") as fh:
            fh.seek(start)
            while remaining > 0:
                chunk = fh.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    @contextmanager
    def local_file_path(self, storage_uri: str) -> Iterator[Path]:
        yield Path(storage_uri)

    def delete_object(self, storage_uri: str) -> bool:
        path = Path(storage_uri)
        existed = path.exists()
        path.unlink(missing_ok=True)
        return existed

    def health_check(self) -> tuple[bool, str]:
        cfg = self._cfg()
        root = self.resolve_dir(cfg.STORAGE_ROOT)
        probe = root / ".healthcheck"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True, f"Local development storage writable at {root}."


class MinioS3StorageBackend:
    """MinIO / S3-compatible object storage backend with local read-through cache."""

    backend_name = "minio"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._local_cache = LocalStorageBackend(settings)
        self._bucket_lock = threading.Lock()
        self._bucket_ensured = False

        if client is not None:
            self._client = client
            return

        try:
            import boto3  # type: ignore[import-not-found]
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

    def _ensure_bucket(self) -> None:
        if self._bucket_ensured:
            return
        with self._bucket_lock:
            if self._bucket_ensured:
                return
            bucket = self._settings.MINIO_BUCKET
            try:
                self._client.head_bucket(Bucket=bucket)
            except Exception as exc:
                code = str(
                    getattr(exc, "response", {}).get("Error", {}).get("Code", "")
                ).lower()
                status_code = getattr(exc, "response", {}).get("ResponseMetadata", {}).get(
                    "HTTPStatusCode"
                )
                if code in {"404", "nosuchbucket", "notfound"} or status_code == 404:
                    self._client.create_bucket(Bucket=bucket)
                else:
                    raise
            self._bucket_ensured = True

    def _cache_path_for(self, storage_uri: str) -> Path:
        root = self.resolve_dir(self._settings.STORAGE_ROOT)
        cache_dir = root / ".s3_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        _, key = parse_s3_uri(storage_uri)
        suffix = Path(key).suffix
        digest = hashlib.sha256(storage_uri.encode("utf-8")).hexdigest()[:32]
        return cache_dir / f"{digest}{suffix}"

    def resolve_dir(self, raw_path: str) -> Path:
        return self._local_cache.resolve_dir(raw_path)

    def resolve_local_target(self, relative_key: str) -> Path:
        return self._local_cache.resolve_local_target(relative_key)

    def write_bytes(
        self, relative_key: str, data: bytes, content_type: str | None = None
    ) -> str:
        self._ensure_bucket()
        clean_key = relative_key.lstrip("/")
        kwargs: dict[str, Any] = {
            "Bucket": self._settings.MINIO_BUCKET,
            "Key": clean_key,
            "Body": data,
        }
        if content_type:
            kwargs["ContentType"] = content_type
        self._client.put_object(**kwargs)
        return f"s3://{self._settings.MINIO_BUCKET}/{clean_key}"

    def write_file(
        self,
        relative_key: str,
        source_path: Path,
        content_type: str | None = None,
        remove_source: bool = False,
    ) -> str:
        self._ensure_bucket()
        clean_key = relative_key.lstrip("/")
        extra: dict[str, Any] | None = (
            {"ContentType": content_type} if content_type else None
        )
        if hasattr(self._client, "upload_file"):
            self._client.upload_file(
                str(source_path),
                self._settings.MINIO_BUCKET,
                clean_key,
                ExtraArgs=extra,
            )
        else:
            kwargs: dict[str, Any] = {
                "Bucket": self._settings.MINIO_BUCKET,
                "Key": clean_key,
                "Body": source_path.read_bytes(),
            }
            if content_type:
                kwargs["ContentType"] = content_type
            self._client.put_object(**kwargs)
        if remove_source:
            source_path.unlink(missing_ok=True)
        return f"s3://{self._settings.MINIO_BUCKET}/{clean_key}"

    def read_bytes(self, storage_uri: str) -> bytes:
        if not is_remote_uri(storage_uri):
            return self._local_cache.read_bytes(storage_uri)
        bucket, key = parse_s3_uri(storage_uri)
        resp = self._client.get_object(Bucket=bucket, Key=key)
        body = resp["Body"]
        try:
            return body.read()
        finally:
            if hasattr(body, "close"):
                body.close()

    def object_exists(self, storage_uri: str) -> bool:
        if not is_remote_uri(storage_uri):
            return self._local_cache.object_exists(storage_uri)
        bucket, key = parse_s3_uri(storage_uri)
        try:
            self._client.head_object(Bucket=bucket, Key=key)
            return True
        except Exception:
            return False

    def stat_object(self, storage_uri: str) -> tuple[int, str | None]:
        if not is_remote_uri(storage_uri):
            return self._local_cache.stat_object(storage_uri)
        bucket, key = parse_s3_uri(storage_uri)
        resp = self._client.head_object(Bucket=bucket, Key=key)
        return int(resp["ContentLength"]), resp.get("ContentType")

    def iter_range(
        self,
        storage_uri: str,
        start: int = 0,
        end: int | None = None,
        chunk_size: int = STREAM_CHUNK_BYTES,
    ) -> Iterator[bytes]:
        if not is_remote_uri(storage_uri):
            yield from self._local_cache.iter_range(storage_uri, start, end, chunk_size)
            return
        bucket, key = parse_s3_uri(storage_uri)
        range_header = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
        resp = self._client.get_object(Bucket=bucket, Key=key, Range=range_header)
        body = resp["Body"]
        try:
            if hasattr(body, "iter_chunks"):
                for chunk in body.iter_chunks(chunk_size=chunk_size):
                    if chunk:
                        yield chunk
            else:
                while True:
                    chunk = body.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
        finally:
            if hasattr(body, "close"):
                body.close()

    @contextmanager
    def local_file_path(self, storage_uri: str) -> Iterator[Path]:
        if not is_remote_uri(storage_uri):
            yield Path(storage_uri)
            return

        cache_path = self._cache_path_for(storage_uri)
        if not cache_path.is_file():
            bucket, key = parse_s3_uri(storage_uri)
            tmp_path = cache_path.with_name(f"{cache_path.name}.{uuid.uuid4().hex}.tmp")
            try:
                if hasattr(self._client, "download_file"):
                    self._client.download_file(bucket, key, str(tmp_path))
                else:
                    tmp_path.write_bytes(self.read_bytes(storage_uri))
                os.replace(tmp_path, cache_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        yield cache_path

    def delete_object(self, storage_uri: str) -> bool:
        if is_remote_uri(storage_uri):
            bucket, key = parse_s3_uri(storage_uri)
            self._client.delete_object(Bucket=bucket, Key=key)
            cache_path = self._cache_path_for(storage_uri)
            cache_path.unlink(missing_ok=True)
            return True
        return self._local_cache.delete_object(storage_uri)

    def health_check(self) -> tuple[bool, str]:
        self._ensure_bucket()
        return True, f"MinIO/S3 bucket '{self._settings.MINIO_BUCKET}' reachable."


def _parse_http_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse single-byte HTTP Range header like 'bytes=0-1023' or 'bytes=1024-'."""
    header = range_header.strip().lower()
    if not header.startswith("bytes="):
        return None
    spec = header[len("bytes=") :].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    try:
        if start_s == "":
            suffix_len = int(end_s)
            if suffix_len <= 0:
                return None
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
    except ValueError:
        return None
    if start < 0 or start >= file_size or end < start:
        return None
    return start, min(end, file_size - 1)


def build_storage_media_response(
    storage_uri: str,
    media_type: str,
    request: Request | None = None,
    filename: str | None = None,
    not_found_detail: str = "Media file missing from storage.",
    settings: Settings | None = None,
) -> Response:
    """Serve local files or MinIO S3 objects cleanly with HTTP Range support."""
    if not is_remote_uri(storage_uri):
        path = Path(storage_uri)
        if not path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=not_found_detail,
            )
        return FileResponse(path=path, media_type=media_type, filename=filename)

    backend = storage_manager.get_backend(settings)
    if not backend.object_exists(storage_uri):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=not_found_detail,
        )

    total_size, remote_mime = backend.stat_object(storage_uri)
    resolved_mime = media_type or remote_mime or "application/octet-stream"
    headers: dict[str, str] = {"Accept-Ranges": "bytes"}
    if filename:
        safe_name = Path(filename).name.replace('"', "")
        headers["Content-Disposition"] = f'inline; filename="{safe_name}"'

    range_header = request.headers.get("range") if request is not None else None
    if range_header and total_size > 0:
        byte_range = _parse_http_range(range_header, total_size)
        if byte_range is None:
            raise HTTPException(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                detail="Requested byte range is outside object bounds.",
                headers={"Content-Range": f"bytes */{total_size}"},
            )
        start, end = byte_range
        content_len = end - start + 1
        headers["Content-Range"] = f"bytes {start}-{end}/{total_size}"
        headers["Content-Length"] = str(content_len)
        return StreamingResponse(
            backend.iter_range(storage_uri, start=start, end=end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=resolved_mime,
            headers=headers,
        )

    headers["Content-Length"] = str(total_size)
    return StreamingResponse(
        backend.iter_range(storage_uri, start=0, end=max(total_size - 1, 0))
        if total_size > 0
        else iter(()),
        status_code=status.HTTP_200_OK,
        media_type=resolved_mime,
        headers=headers,
    )


class StorageManager:
    """Selects and caches the configured storage backend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_key: tuple[str, str, str, str, str] | None = None
        self._cached_backend: StorageBackend | None = None

    def get_backend(self, settings: Settings | None = None) -> StorageBackend:
        cfg = settings or get_settings()
        if cfg.STORAGE_BACKEND.lower() == "minio":
            if not cfg.MINIO_ENDPOINT:
                raise RuntimeError(
                    "STORAGE_BACKEND=minio requires MINIO_ENDPOINT to be set."
                )
            cache_key = (
                "minio",
                cfg.MINIO_ENDPOINT,
                cfg.MINIO_ACCESS_KEY,
                cfg.MINIO_SECRET_KEY,
                cfg.MINIO_BUCKET,
            )
            with self._lock:
                if self._cached_backend is not None and self._cached_key == cache_key:
                    return self._cached_backend
                backend = MinioS3StorageBackend(cfg)
                self._cached_key = cache_key
                self._cached_backend = backend
                return backend
        return LocalStorageBackend(cfg)


storage_manager = StorageManager()
