"""Real-time dashboard notifications and WebSocket broadcast manager (Phase 6)."""

import asyncio
from uuid import UUID

from fastapi import WebSocket
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Notification


class NotificationConnectionManager:
    """Tracks connected WebSocket dashboard clients for real-time alert pushes."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast_json(self, payload: dict) -> None:
        async with self._lock:
            targets = list(self._connections)
        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)


ws_notification_manager = NotificationConnectionManager()


async def create_and_broadcast_notification(
    db: AsyncSession,
    event_id: UUID,
    title: str,
    message: str,
    severity: str = "review_required",
) -> Notification:
    """Persist a Notification in PostgreSQL and push it to connected WebSocket clients."""
    notif = Notification(
        event_id=event_id,
        channel="dashboard",
        title=title,
        message=message,
        severity=severity,
        is_read=False,
    )
    db.add(notif)
    await db.flush()
    await ws_notification_manager.broadcast_json(
        {
            "type": "incident_alert",
            "notification_id": str(notif.id),
            "event_id": str(event_id),
            "title": title,
            "message": message,
            "severity": severity,
        }
    )
    return notif


async def list_notifications(
    db: AsyncSession, unread_only: bool = False, limit: int = 50
) -> list[Notification]:
    stmt = select(Notification).order_by(Notification.created_at.desc())
    if unread_only:
        stmt = stmt.where(Notification.is_read.is_(False))
    stmt = stmt.limit(min(max(limit, 1), 200))
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def mark_notification_read(db: AsyncSession, notification_id: UUID) -> Notification | None:
    res = await db.execute(
        select(Notification).where(Notification.id == notification_id)
    )
    notif = res.scalar_one_or_none()
    if notif is None:
        return None
    notif.is_read = True
    await db.commit()
    await db.refresh(notif)
    return notif
