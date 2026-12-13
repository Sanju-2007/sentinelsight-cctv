"""Audited evidence snapshot and video clip serving endpoints (Phase 6)."""

from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.services import incident_service
from app.services.storage_service import build_storage_media_response

router = APIRouter(prefix="/evidence", tags=["evidence"])


@router.get("/{asset_id}")
async def get_evidence_file(
    asset_id: UUID,
    request: Request,
    actor: AuthenticatedActor = Depends(require_roles("admin", "reviewer", "operator", "viewer")),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Serve an authorized snapshot or clip and record access in audit_logs."""
    asset = await incident_service.get_evidence_asset_and_log(db, asset_id, actor=actor)
    return build_storage_media_response(
        storage_uri=asset.storage_uri,
        media_type=asset.mime_type,
        request=request,
        not_found_detail="Evidence file missing from storage.",
    )
