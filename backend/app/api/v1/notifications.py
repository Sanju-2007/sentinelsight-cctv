"""Dashboard notifications REST and WebSocket endpoints (Phase 6)."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, get_ws_actor, require_roles
from app.database.session import async_session_factory, get_db
from app.schemas.incident import NotificationOut
from app.services import notification_service
from app.services.notification_service import ws_notification_manager

router = APIRouter(tags=["notifications"])


@router.get("/notifications", response_model=list[NotificationOut])
async def list_notifications(
    unread_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> list[NotificationOut]:
    rows = await notification_service.list_notifications(
        db=db, unread_only=unread_only, limit=limit
    )
    return [NotificationOut.model_validate(r) for r in rows]


@router.post("/notifications/{notification_id}/read", response_model=NotificationOut)
async def mark_read(
    notification_id: UUID,
    _actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> NotificationOut:
    notif = await notification_service.mark_notification_read(db, notification_id)
    if notif is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Notification {notification_id} not found.",
        )
    return NotificationOut.model_validate(notif)


@router.websocket("/ws/notifications")
async def websocket_notifications(websocket: WebSocket) -> None:
    """Real-time WebSocket channel pushing incident review notifications."""
    try:
        async with async_session_factory() as db:
            await get_ws_actor(websocket, db)
    except HTTPException:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await ws_notification_manager.connect(websocket)
    try:
        while True:
            # Keep socket alive; client may send ping frames
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_notification_manager.disconnect(websocket)
