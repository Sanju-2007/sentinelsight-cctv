"""Schema-validated NLP rule interpretation and incident search endpoints (Phase 7)."""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, require_roles
from app.database.session import get_db
from app.schemas.rule_nlp import (
    NLPInterpretRequest,
    NLPInterpretResponse,
    NLPSearchRequest,
    NLPSearchResponse,
)
from app.services import nlp_service

router = APIRouter(prefix="/nlp", tags=["nlp"])


@router.post("/interpret", response_model=NLPInterpretResponse)
async def interpret_rule_request(
    payload: NLPInterpretRequest,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator")),
    db: AsyncSession = Depends(get_db),
) -> NLPInterpretResponse:
    """Interpret natural-language monitoring request into a schema-validated draft rule."""
    return await nlp_service.interpret_monitoring_request(
        db=db,
        prompt=payload.prompt,
        save_as_draft=payload.save_as_draft,
        actor=actor,
    )


@router.post("/search", response_model=NLPSearchResponse)
async def search_incidents(
    payload: NLPSearchRequest,
    actor: AuthenticatedActor = Depends(require_roles("admin", "operator", "reviewer")),
    db: AsyncSession = Depends(get_db),
) -> NLPSearchResponse:
    """Convert natural-language incident query into a parameterized PostgreSQL search."""
    return await nlp_service.search_incidents_with_nlp(
        db=db, query=payload.query, actor=actor
    )
