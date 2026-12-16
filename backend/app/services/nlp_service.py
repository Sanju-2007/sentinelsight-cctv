"""NLP surveillance interpretation and parameterized PostgreSQL search service (Phase 7)."""

from typing import Any
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import get_settings
from app.models import AuditLog, Camera, CameraZone
from app.providers.llm import (
    LLMProvider,
    OpenAICompatibleLLMProvider,
    deterministic_parse_rule,
    deterministic_parse_search,
)
from app.schemas.rule_nlp import (
    MonitoringRuleCreate,
    MonitoringRuleOut,
    NLPInterpretResponse,
    NLPSearchQuery,
    NLPSearchResponse,
    NLPValidatedRuleDraft,
)
from app.services import incident_service, rule_service
from app.services.activity_service import activity_manager


class NLPManager:
    """Manages configurable LLM provider without allowing raw SQL or shell execution."""

    def __init__(self) -> None:
        self._custom_provider: LLMProvider | None = None

    def set_provider(self, provider: LLMProvider | None) -> None:
        self._custom_provider = provider

    def get_provider(self) -> LLMProvider | None:
        if self._custom_provider is not None:
            return self._custom_provider
        settings = get_settings()
        if settings.LLM_PROVIDER == "openai_compatible" and settings.LLM_BASE_URL:
            return OpenAICompatibleLLMProvider(
                base_url=settings.LLM_BASE_URL,
                model_name=settings.LLM_MODEL_NAME,
                api_key=settings.LLM_API_KEY,
            )
        return None


nlp_manager = NLPManager()


async def _gather_grounding_context(db: AsyncSession) -> dict[str, Any]:
    settings = get_settings()
    cams = (await db.execute(select(Camera))).scalars().all()
    zones = (await db.execute(select(CameraZone))).scalars().all()
    return {
        "timezone": settings.DISPLAY_TIMEZONE,
        "cameras": [
            {"id": str(c.id), "camera_code": c.camera_code, "name": c.name, "status": c.status}
            for c in cams
        ],
        "zones": [
            {
                "id": str(z.id),
                "camera_id": str(z.camera_id),
                "zone_key": z.zone_key,
                "name": z.name,
                "zone_type": z.zone_type,
                "is_restricted": z.is_restricted,
            }
            for z in zones
        ],
    }


async def interpret_monitoring_request(
    db: AsyncSession,
    prompt: str,
    save_as_draft: bool = True,
    actor: AuthenticatedActor | None = None,
) -> NLPInterpretResponse:
    """Interpret natural-language monitoring rule, validate schema/resources, and optionally draft."""
    context = await _gather_grounding_context(db)
    provider = nlp_manager.get_provider()
    llm_available = provider is not None and provider.is_available()
    mode: str = "deterministic_fallback"
    raw_json: dict[str, Any] | None = None

    proposed: NLPValidatedRuleDraft | None = None
    validation_messages: list[str] = []

    if llm_available and provider is not None:
        try:
            raw_json = await provider.interpret_rule_json(prompt, context)
            proposed = NLPValidatedRuleDraft.model_validate(raw_json)
            mode = "llm"
        except (ValidationError, Exception):
            proposed = None
            mode = "deterministic_fallback"
            validation_messages.append(
                "External LLM response failed schema validation or was unreachable; fell back to deterministic parser."
            )

    if proposed is None:
        raw_json = deterministic_parse_rule(prompt, context)
        proposed = NLPValidatedRuleDraft.model_validate(raw_json)

    is_valid = True
    if mode == "deterministic_fallback" and proposed.event_type == "zone_entry":
        low_prompt = prompt.lower()
        zone_intent = any(
            term in low_prompt
            for term in (
                "restricted",
                "zone",
                "area",
                "storage",
                "warehouse",
                "enter",
                "enters",
                "entering",
                "trespass",
            )
        )
        if not zone_intent:
            is_valid = False
            validation_messages.append(
                "The request was too vague to map to an observable action or zone. Describe a concrete action (e.g., lifting a hand, jumping, running, falling, restricted-zone entry, unattended object, concealment, or clapping/crouching)."
            )

    # Validate timezone
    try:
        ZoneInfo(proposed.schedule.timezone)
    except Exception:
        is_valid = False
        validation_messages.append(
            f"Invalid timezone '{proposed.schedule.timezone}'."
        )

    # Validate camera availability if specified
    matched_cam_id = None
    if proposed.camera_code:
        cam_match = next(
            (c for c in context["cameras"] if c["camera_code"] == proposed.camera_code),
            None,
        )
        if cam_match:
            matched_cam_id = cam_match["id"]
            validation_messages.append(
                f"Matched camera {cam_match['camera_code']} ({cam_match['name']})."
            )
        else:
            is_valid = False
            validation_messages.append(
                f"Camera '{proposed.camera_code}' is not registered. The rule was not saved."
            )

    # Validate zone availability if specified
    matched_zone_id = None
    if proposed.zone_id:
        z_match = next(
            (z for z in context["zones"] if z["zone_key"] == proposed.zone_id),
            None,
        )
        if z_match:
            matched_zone_id = z_match["id"]
            if matched_cam_id and matched_cam_id != z_match["camera_id"]:
                is_valid = False
                validation_messages.append(
                    f"Zone '{z_match['zone_key']}' belongs to a different camera than '{proposed.camera_code}'. The rule was not saved."
                )
            elif not matched_cam_id:
                matched_cam_id = z_match["camera_id"]
            validation_messages.append(
                f"Matched configured zone '{z_match['zone_key']}' ({z_match['name']})."
            )
        else:
            is_valid = False
            validation_messages.append(
                f"Zone '{proposed.zone_id}' is not configured. The rule was not saved."
            )

    # Validate model capability honestly
    pose_ready = activity_manager.is_pose_ready()
    action_ready = activity_manager.is_action_ready()
    if proposed.event_type == "possible_item_concealment" and activity_manager.action_health().is_experimental:
        validation_messages.append(
            "Model capability note: 'possible_item_concealment' is experimental until store-specific action weights are fine-tuned; human review remains mandatory."
        )
    elif proposed.event_type == "hand_raised":
        if not pose_ready and not action_ready:
            validation_messages.append(
                "Model capability note: 'hand_raised' needs RTMPose (POSE_MODEL_PATH) or VideoMAE action recognition loaded to detect raised hands during video analysis."
            )
    elif proposed.event_type in {"jumping", "running"}:
        validation_messages.append(
            "Model capability note: evaluated using tracked bounding-box motion/vertical kinematics and VideoMAE action predictions when loaded."
        )
    elif proposed.event_type in {"physical_altercation", "custom_action"}:
        if not action_ready:
            validation_messages.append(
                f"Model capability note: '{proposed.event_type}' matches VideoMAE clip action labels (load via POST /api/v1/models/action/load) and related motion cues."
            )
        else:
            validation_messages.append(
                f"Model capability note: '{proposed.event_type}' will match VideoMAE clip predictions; generic Kinetics weights remain experimental."
            )

    if mode == "deterministic_fallback":
        validation_messages.append(
            "Interpreted using offline deterministic parser (external LLM not configured)."
        )

    draft_out: MonitoringRuleOut | None = None
    if save_as_draft and is_valid:
        from uuid import UUID

        created = await rule_service.create_draft_rule(
            db,
            MonitoringRuleCreate(
                rule_name=proposed.rule_name,
                description=proposed.description,
                event_type=proposed.event_type,
                target_class=proposed.target,
                camera_id=UUID(matched_cam_id) if matched_cam_id else None,
                zone_id=UUID(matched_zone_id) if matched_zone_id else None,
                schedule=proposed.schedule,
                conditions=proposed.conditions,
                notification_enabled=proposed.notification_enabled,
                human_review_required=True,
                source_prompt=prompt,
            ),
            actor=actor,
        )
        draft_out = MonitoringRuleOut.model_validate(created)

    return NLPInterpretResponse(
        original_prompt=prompt,
        intent=f"Monitor '{proposed.event_type}' for target '{proposed.target}'",
        interpreter_mode=mode,  # type: ignore[arg-type]
        llm_available=llm_available,
        proposed_rule=proposed,
        matched_camera_id=matched_cam_id,
        matched_zone_id=matched_zone_id,
        validation_messages=validation_messages,
        is_valid=is_valid,
        requires_admin_approval=True,
        draft_rule=draft_out,
    )


async def search_incidents_with_nlp(
    db: AsyncSession,
    query: str,
    actor: AuthenticatedActor | None = None,
) -> NLPSearchResponse:
    """Convert natural-language incident query into validated parameterized PostgreSQL search."""
    context = await _gather_grounding_context(db)
    provider = nlp_manager.get_provider()
    llm_available = provider is not None and provider.is_available()
    mode: str = "deterministic_fallback"
    raw_json: dict[str, Any] | None = None

    parsed: NLPSearchQuery | None = None

    if llm_available and provider is not None:
        try:
            raw_json = await provider.interpret_search_json(query, context)
            parsed = NLPSearchQuery.model_validate(raw_json)
            mode = "llm"
        except (ValidationError, Exception):
            parsed = None
            mode = "deterministic_fallback"

    if parsed is None:
        raw_json = deterministic_parse_search(query, context)
        parsed = NLPSearchQuery.model_validate(raw_json)

    camera_id = None
    if parsed.camera_code:
        from uuid import UUID

        cam = next(
            (c for c in context["cameras"] if c["camera_code"] == parsed.camera_code),
            None,
        )
        if cam:
            camera_id = UUID(cam["id"])

    matches = await incident_service.list_incidents(
        db=db,
        camera_id=camera_id,
        event_category=parsed.event_category,
        review_status=parsed.review_status,
        start_time=parsed.start_time_utc,
        end_time=parsed.end_time_utc,
        limit=100,
    )

    if parsed.keywords:
        kws = [k.lower() for k in parsed.keywords]
        matches = [
            m
            for m in matches
            if any(
                kw in (m.evidence_summary or "").lower()
                or kw in m.event_category.lower()
                or kw in m.incident_code.lower()
                for kw in kws
            )
        ]

    db.add(
        AuditLog(
            **audit_actor_fields(actor),
            action="nlp.incident_search",
            resource_type="event",
            details={"query": query, "matches": len(matches), "mode": mode},
        )
    )
    await db.commit()

    return NLPSearchResponse(
        original_query=query,
        interpreter_mode=mode,  # type: ignore[arg-type]
        parsed_query=parsed,
        total_matches=len(matches),
        incidents=[m.model_dump(mode="json") for m in matches],
    )
