"""Security, credential-redaction, and at-rest encryption helpers."""

import base64
import hashlib
import hmac
import secrets
from urllib.parse import urlparse, urlunparse

_ENC_PREFIX = "enc:v1:"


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
