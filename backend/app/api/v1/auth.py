"""Authentication, initial admin bootstrap, and RBAC user management endpoints (Phase 8)."""

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.auth import (
    SESSION_COOKIE_NAME,
    AuthenticatedActor,
    create_access_token,
    get_optional_actor,
    hash_password,
    require_roles,
    verify_password,
)
from app.core.config import get_settings
from app.database.session import get_db
from app.models import AuditLog, Role, User
from app.schemas.auth import (
    AuthBootstrapRequest,
    AuthLoginRequest,
    AuthStatusResponse,
    AuthTokenResponse,
    UserCreateRequest,
    UserOut,
)
from app.services.system_service import ensure_default_roles

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_session_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        path="/",
        secure=settings.APP_ENV.lower() in {"production", "prod", "staging"},
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


def _to_user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role.name,
        is_active=user.is_active,
        created_at=user.created_at,
    )


@router.get("/status", response_model=AuthStatusResponse)
async def auth_status(
    actor: AuthenticatedActor = Depends(get_optional_actor),
    db: AsyncSession = Depends(get_db),
) -> AuthStatusResponse:
    """Return whether authentication is enforced and whether initial setup is needed."""
    settings = get_settings()
    user_count = (await db.scalar(select(func.count(User.id)))) or 0
    return AuthStatusResponse(
        auth_required=settings.AUTH_REQUIRED,
        has_users=user_count > 0,
        current_user={
            "email": actor.email,
            "full_name": actor.full_name,
            "role": actor.role,
            "is_authenticated": actor.is_authenticated,
        },
    )


@router.post("/bootstrap", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def bootstrap_admin(
    payload: AuthBootstrapRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthTokenResponse:
    """Create the initial admin account when zero users exist."""
    await ensure_default_roles(db)
    existing_count = (await db.scalar(select(func.count(User.id)))) or 0
    if existing_count > 0:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bootstrap disabled: users already exist. Sign in with an admin account.",
        )

    admin_role = (
        await db.execute(select(Role).where(Role.name == "admin"))
    ).scalar_one()

    user = User(
        email=payload.email.lower().strip(),
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role_id=admin_role.id,
        is_active=True,
    )
    db.add(user)
    await db.flush()
    db.add(
        AuditLog(
            actor_id=user.id,
            actor_label=user.email,
            action="auth.admin_bootstrapped",
            resource_type="user",
            resource_id=str(user.id),
            details={"role": "admin"},
        )
    )
    await db.commit()

    res = await db.execute(
        select(User).options(selectinload(User.role)).where(User.id == user.id)
    )
    loaded = res.scalar_one()
    token = create_access_token(loaded.id, loaded.email, loaded.role.name)
    _set_session_cookie(response, token)
    return AuthTokenResponse(access_token=token, user=_to_user_out(loaded))


@router.post("/login", response_model=AuthTokenResponse)
async def login(
    payload: AuthLoginRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate with email and password and receive a bearer JWT."""
    res = await db.execute(
        select(User)
        .options(selectinload(User.role))
        .where(User.email == payload.email.lower().strip())
    )
    user = res.scalar_one_or_none()
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is disabled.",
        )

    token = create_access_token(user.id, user.email, user.role.name)
    db.add(
        AuditLog(
            actor_id=user.id,
            actor_label=user.email,
            action="auth.login",
            resource_type="user",
            resource_id=str(user.id),
            details={"role": user.role.name},
        )
    )
    await db.commit()
    _set_session_cookie(response, token)
    return AuthTokenResponse(access_token=token, user=_to_user_out(user))


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(response: Response) -> None:
    """Clear HttpOnly session cookie."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


@router.get("/me", response_model=dict)
async def get_me(
    actor: AuthenticatedActor = Depends(get_optional_actor),
) -> dict:
    """Return current authenticated identity and active RBAC role."""
    return {
        "user_id": str(actor.user_id) if actor.user_id else None,
        "email": actor.email,
        "full_name": actor.full_name,
        "role": actor.role,
        "is_authenticated": actor.is_authenticated,
    }


@router.post("/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
async def create_user(
    payload: UserCreateRequest,
    actor: AuthenticatedActor = Depends(require_roles("admin")),
    db: AsyncSession = Depends(get_db),
) -> UserOut:
    """Admin-only creation of reviewer, operator, viewer, or admin accounts."""
    await ensure_default_roles(db)
    email = payload.email.lower().strip()
    dup = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if dup is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"User '{email}' already exists.",
        )

    role = (
        await db.execute(select(Role).where(Role.name == payload.role_name))
    ).scalar_one()
    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role_id=role.id,
        is_active=True,
    )
    db.add(user)
    await db.flush()
    db.add(
        AuditLog(
            actor_id=actor.user_id,
            actor_label=actor.email,
            action="auth.user_created",
            resource_type="user",
            resource_id=str(user.id),
            details={"created_email": email, "role": payload.role_name},
        )
    )
    await db.commit()
    res = await db.execute(
        select(User).options(selectinload(User.role)).where(User.id == user.id)
    )
    return _to_user_out(res.scalar_one())
