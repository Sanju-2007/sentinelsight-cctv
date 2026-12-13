"""Pydantic schemas for authentication, user creation, and RBAC sessions (Phase 8)."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AuthBootstrapRequest(BaseModel):
    """Initial administrator account setup (allowed only when users table is empty)."""

    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class AuthLoginRequest(BaseModel):
    """Email and password login request."""

    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class UserCreateRequest(BaseModel):
    """Admin-only user creation payload."""

    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)
    role_name: Literal["admin", "reviewer", "operator", "viewer"] = "reviewer"


class UserUpdateRequest(BaseModel):
    """Admin-only update payload for user status, role, or password reset."""

    is_active: bool | None = None
    role_name: Literal["admin", "reviewer", "operator", "viewer"] | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)


class UserOut(BaseModel):
    """Public user profile (never exposes password hashes)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class AuthTokenResponse(BaseModel):
    """Bearer JWT login/bootstrap response."""

    access_token: str
    token_type: str = "bearer"
    user: UserOut


class AuthStatusResponse(BaseModel):
    """Current authentication mode and whether initial bootstrap is available."""

    auth_required: bool
    has_users: bool
    current_user: dict | None = None
