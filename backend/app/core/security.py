"""Security, credential-redaction, and at-rest encryption helpers."""

import base64
import hashlib
import hmac
import ipaddress
from pathlib import Path
import secrets
from urllib.parse import urlparse, urlunparse

_ENC_PREFIX = "enc:v1:"
_ALLOWED_REMOTE_SCHEMES = frozenset({"rtsp", "rtsps", "http", "https"})
_BLOCKED_METADATA_HOSTS = frozenset(
    {
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)


def validate_stream_url(
    stream_url: str | None,
    stream_type: str,
    allowed_file_root: Path | None = None,
    allowed_extensions: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm"),
) -> str | None:
    """Validate camera stream URLs against SSRF, metadata probes, and arbitrary file reads."""
    if stream_url is None:
        return None
    cleaned = stream_url.strip()
    if not cleaned:
        return None
    if any(ord(ch) < 32 or ch in "\r\n" for ch in cleaned):
        raise ValueError("Stream URL contains invalid control characters.")

    if stream_type == "upload":
        raise ValueError(
            "Cameras with stream_type='upload' must not define a stream_url."
        )

    if stream_type == "file":
        raw_path = cleaned
        if "://" in cleaned:
            parsed = urlparse(cleaned)
            if parsed.scheme.lower() != "file":
                raise ValueError(
                    "Cameras with stream_type='file' only accept local storage paths or file:// URIs."
                )
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                raise ValueError("Remote UNC/network file hosts are not allowed.")
            raw_path = parsed.path

        root = (allowed_file_root or Path(".").resolve()).resolve(strict=False)
        candidate = Path(raw_path)
        resolved = (
            candidate.resolve(strict=False)
            if candidate.is_absolute()
            else (root / candidate).resolve(strict=False)
        )
        if not resolved.is_relative_to(root):
            raise ValueError(
                "Local file camera sources must reside inside configured storage root."
            )
        if resolved.suffix.lower() not in allowed_extensions:
            raise ValueError(
                f"Local file camera source must use a supported video extension ({', '.join(allowed_extensions)})."
            )
        return str(resolved)

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_REMOTE_SCHEMES:
        raise ValueError(
            "Camera stream_url must use rtsp://, rtsps://, http://, or https://."
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Camera stream_url must include a valid hostname or IP address.")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Host '{host}' is blocked by security policy.")

    try:
        ip_obj = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return cleaned

    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
        raise ValueError("Link-local, multicast, or unspecified IP targets are blocked.")
    if str(ip_obj) == "fd00:ec2::254":
        raise ValueError("Cloud metadata IP addresses are blocked.")
    return cleaned


def mask_stream_url(stream_url: str | None) -> str | None:
    """Redact username and password from RTSP/HTTP camera stream URLs.

    Never expose embedded stream credentials in API responses or logs.
    """
    if not stream_url:
        return stream_url

    parsed = urlparse(stream_url)
    if parsed.username or parsed.password:
        host_port = parsed.hostname or ""
        if parsed.port:
            host_port = f"{host_port}:{parsed.port}"
        netloc = f"***:***@{host_port}"
        return urlunparse(parsed._replace(netloc=netloc))
    return stream_url


def _derive_keys(secret_key: str) -> tuple[bytes, bytes]:
    """Derive independent encryption and MAC subkeys from application SECRET_KEY."""
    root = secret_key.encode("utf-8")
    enc_key = hmac.new(root, b"sentinelsight:rtsp-enc:v1", hashlib.sha256).digest()
    mac_key = hmac.new(root, b"sentinelsight:rtsp-mac:v1", hashlib.sha256).digest()
    return enc_key, mac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    """Generate deterministic CTR-style keystream via HMAC-SHA256."""
    blocks = bytearray()
    counter = 0
    while len(blocks) < length:
        blocks.extend(
            hmac.new(
                enc_key,
                nonce + counter.to_bytes(4, "big"),
                hashlib.sha256,
            ).digest()
        )
        counter += 1
    return bytes(blocks[:length])


def encrypt_secret(plaintext: str | None, secret_key: str) -> str | None:
    """Encrypt a sensitive string using Encrypt-then-MAC (HMAC-SHA256 CTR + HMAC tag)."""
    if plaintext is None or plaintext == "":
        return plaintext
    if plaintext.startswith(_ENC_PREFIX):
        return plaintext

    enc_key, mac_key = _derive_keys(secret_key)
    nonce = secrets.token_bytes(16)
    pt_bytes = plaintext.encode("utf-8")
    stream = _keystream(enc_key, nonce, len(pt_bytes))
    ct_bytes = bytes(a ^ b for a, b in zip(pt_bytes, stream, strict=True))
    tag = hmac.new(mac_key, nonce + ct_bytes, hashlib.sha256).digest()

    n_b64 = base64.urlsafe_b64encode(nonce).decode("ascii")
    c_b64 = base64.urlsafe_b64encode(ct_bytes).decode("ascii")
    t_b64 = base64.urlsafe_b64encode(tag).decode("ascii")
    return f"{_ENC_PREFIX}{n_b64}.{c_b64}.{t_b64}"


def decrypt_secret(stored: str | None, secret_key: str) -> str | None:
    """Decrypt an 'enc:v1:' value; passes through legacy unprefixed strings safely."""
    if stored is None or stored == "" or not stored.startswith(_ENC_PREFIX):
        return stored

    body = stored[len(_ENC_PREFIX) :]
    try:
        n_b64, c_b64, t_b64 = body.split(".", 2)
        nonce = base64.urlsafe_b64decode(n_b64)
        ct_bytes = base64.urlsafe_b64decode(c_b64)
        tag = base64.urlsafe_b64decode(t_b64)
    except Exception as exc:
        raise ValueError("Malformed encrypted credential payload.") from exc

    enc_key, mac_key = _derive_keys(secret_key)
    expected_tag = hmac.new(mac_key, nonce + ct_bytes, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Encrypted credential integrity check failed.")

    stream = _keystream(enc_key, nonce, len(ct_bytes))
    pt_bytes = bytes(a ^ b for a, b in zip(ct_bytes, stream, strict=True))
    return pt_bytes.decode("utf-8")
