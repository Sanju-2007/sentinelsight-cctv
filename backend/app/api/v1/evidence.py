"""Audited evidence snapshot and video clip serving endpoints (Phase 6)."""

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.services import incident_service

router = APIRouter(prefix="/evidence", tags=["evidence"])


@router.get("/{asset_id}")
async def get_evidence_file(
    asset_id: UUID,
    actor: AuthenticatedActor = Depends(require_roles("admin", "reviewer", "operator")),
    db: AsyncSession = Depends(get_db),
) -> FileResponse:
    """Serve an authorized snapshot or clip and record access in audit_logs."""
    asset = await incident_service.get_evidence_asset_and_log(db, asset_id, actor=actor)
    path = Path(asset.storage_uri)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence file missing from storage.",
        )
    return FileResponse(path=path, media_type=asset.mime_type)
