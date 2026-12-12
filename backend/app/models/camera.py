"""Camera and configurable zone relational models."""

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, utc_now

if TYPE_CHECKING:
    from app.models.incident import Event
    from app.models.tracking import Track
    from app.models.video import UploadedVideo


class Camera(Base):
    """Authorized CCTV camera or recorded video source."""

    __tablename__ = "cameras"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    camera_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    location: Mapped[str] = mapped_column(String(200), nullable=False)
    stream_type: Mapped[str] = mapped_column(
        String(32), default="rtsp", nullable=False
    )  # rtsp | upload | file
    stream_url_masked: Mapped[str | None] = mapped_column(String(512), nullable=True)
    stream_url_secret: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), default="disconnected", nullable=False
    )  # connected | disconnected | error | disabled
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    fps_target: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    resolution_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    resolution_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    zones: Mapped[list["CameraZone"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )
    tracks: Mapped[list["Track"]] = relationship(back_populates="camera")
    events: Mapped[list["Event"]] = relationship(back_populates="camera")
    videos: Mapped[list["UploadedVideo"]] = relationship(back_populates="camera")


class CameraZone(Base):
    """Polygon/ROI zone configured on a camera feed."""

    __tablename__ = "camera_zones"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    camera_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False
    )
    zone_key: Mapped[str] = mapped_column(String(64), nullable=False)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    zone_type: Mapped[str] = mapped_column(
        String(64), default="shelf", nullable=False
    )  # shelf | restricted_area | checkout | entrance | general
    polygon_points: Mapped[list[list[float]]] = mapped_column(
        JSONB, default=list, nullable=False
    )
    is_restricted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    camera: Mapped[Camera] = relationship(back_populates="zones")
