"""SQLAlchemy declarative base with common timestamp helpers."""

from datetime import datetime, UTC

from sqlalchemy.orm import DeclarativeBase


def utc_now() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Base class for all relational ORM models."""
