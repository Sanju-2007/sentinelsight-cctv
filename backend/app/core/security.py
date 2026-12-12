"""Security and credential-redaction helpers."""

from urllib.parse import urlparse, urlunparse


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
