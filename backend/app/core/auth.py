"""PBKDF2 password hashing, HMAC-SHA256 JWT tokens, and RBAC dependencies (Phase 8)."""

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
import hashlib
import hmac
import json
import secrets
from typing import Any
from uuid import UUID

from fastapi import Depends, HTTPException, Request, WebSocket, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.config import get_settings
from app.database.session import get_db
from app.models import User

PBKDF2_ITERATIONS = 200_000
SESSION_COOKIE_NAME = "ss_access_token"


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERATIONS
    ).hex()
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time password verification against a stored PBKDF2 hash."""
    try:
        scheme, iter_s, salt, expected = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            int(iter_s),
        ).hex()
        return hmac.compare_digest(digest, expected)
    except Exception:
        return False


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def create_access_token(user_id: UUID, email: str, role_name: str) -> str:
    """Sign a compact HS256 JWT token."""
    settings = get_settings()
    now = datetime.now(UTC)
    exp = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode("utf-8"))
    payload = _b64url_encode(
        json.dumps(
            {
                "sub": str(user_id),
                "email": email,
                "role": role_name,
                "iat": int(now.timestamp()),
                "exp": int(exp.timestamp()),
            }
        ).encode("utf-8")
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(
        settings.SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256
    ).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> dict:
    """Verify HS256 JWT signature and expiration."""
    settings = get_settings()
    try:
        header_b64, payload_b64, sig_b64 = token.split(".", 2)
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(
            settings.SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256
        ).digest()
        if not hmac.compare_digest(_b64url_decode(sig_b64), expected_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(datetime.now(UTC).timestamp()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired credentials: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@dataclass(frozen=True)
class AuthenticatedActor:
    """Resolved identity and role for the current request."""

    user_id: UUID | None
    email: str
    full_name: str
    role: str
    is_authenticated: bool


def _extract_token(
    headers: Mapping[str, str],
    cookies: Mapping[str, str],
    query_token: str | None = None,
) -> str | None:
    """Resolve JWT from Authorization Bearer header, HttpOnly session cookie, or query fallback."""
    auth_header = headers.get("Authorization") or headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        tok = auth_header[7:].strip()
        if tok:
            return tok
    cookie_tok = cookies.get(SESSION_COOKIE_NAME)
    if cookie_tok:
        return cookie_tok.strip()
    if query_token:
        return query_token.strip()
    return None


async def resolve_actor_from_token(token: str, db: AsyncSession) -> AuthenticatedActor:
    """Decode and validate an active database user from a JWT."""
    claims = decode_access_token(token)
    user_id = UUID(claims["sub"])
    res = await db.execute(
        select(User).options(selectinload(User.role)).where(User.id == user_id)
    )
    user = res.scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account is inactive or not found.",
        )

    return AuthenticatedActor(
        user_id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.name,
        is_authenticated=True,
    )


def _dev_operator_actor() -> AuthenticatedActor:
    return AuthenticatedActor(
        user_id=None,
        email="dev-operator@local",
        full_name="Development Operator",
        role="admin",
        is_authenticated=False,
    )


async def get_optional_actor(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> AuthenticatedActor:
    """Resolve bearer/cookie JWT if provided; enforce AUTH_REQUIRED when configured."""
    settings = get_settings()
    token = _extract_token(request.headers, request.cookies)

    if not token:
        if settings.AUTH_REQUIRED:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return _dev_operator_actor()

    return await resolve_actor_from_token(token, db)


async def get_ws_actor(websocket: WebSocket, db: AsyncSession) -> AuthenticatedActor:
    """Authenticate WebSocket connection via HttpOnly cookie, Authorization header, or token param."""
    settings = get_settings()
    token = _extract_token(
        websocket.headers,
        websocket.cookies,
        websocket.query_params.get("token"),
    )
    if not token:
        if settings.AUTH_REQUIRED:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return _dev_operator_actor()
    return await resolve_actor_from_token(token, db)


def audit_actor_fields(actor: AuthenticatedActor | None) -> dict[str, Any]:
    """Return consistent (actor_id, actor_label) kwargs for AuditLog rows."""
    if actor is None:
        return {"actor_id": None, "actor_label": "system-operator"}
    return {"actor_id": actor.user_id, "actor_label": actor.email}


def require_roles(*allowed_roles: str):
    """FastAPI dependency enforcing role-based access control."""

    async def _checker(
        actor: AuthenticatedActor = Depends(get_optional_actor),
    ) -> AuthenticatedActor:
        if actor.role not in allowed_roles and actor.role != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{actor.role}' is not permitted to perform this action.",
            )
        return actor

    return _checker
