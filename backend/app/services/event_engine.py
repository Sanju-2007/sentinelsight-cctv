"""Temporal event-processing engine: rules, schedules, deduplication, and incident creation (Phase 6)."""

from datetime import datetime, time, timedelta, tzinfo, UTC
import logging
import sys
import uuid
from zoneinfo import ZoneInfo

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import AuthenticatedActor, audit_actor_fields
from app.core.config import REPO_ROOT, get_settings
from app.database.base import utc_now
from app.models import (
    AuditLog,
    CameraZone,
    Event,
    EventObservation,
    EvidenceAsset,
    MonitoringRule,
    Track,
    UploadedVideo,
)
from app.services.activity_service import _extract_bgr_frames, activity_manager
from app.services.detection_service import detection_manager, run_video_frames_inference
from app.services.evidence_service import (
    compute_retention_deadline,
    extract_event_clip_from_video,
    save_event_snapshot_from_video,
    save_person_face_crop_from_video,
)
from app.services.notification_service import (
    create_notification_record,
    ws_notification_manager,
)
from app.services.tracking_service import create_tracker_instance
from app.services.video_service import get_video_or_404

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.event_detection.state_machine import (  # noqa: E402
    FrameObjectInput,
    FrameTrackInput,
    ObservableActivityOutput,
    TemporalActivityStateMachine,
    ZoneDef,
)

logger = logging.getLogger("sentinelsight.event_engine")

# Maps observable activity labels -> non-accusatory candidate incident categories
ACTIVITY_TO_INCIDENT_CATEGORY: dict[str, tuple[str, str]] = {
    "ENTERING_RESTRICTED_ZONE": ("zone_entry", "possible_restricted_area_entry"),
    "MOVING_ITEM_TOWARDS_BAG": ("possible_item_concealment", "possible_item_concealment"),
    "LEAVING_OBJECT": ("unattended_object", "unattended_object_detected"),
    "FALLING": ("person_fall", "possible_person_fall"),
    "SHELF_INTERACTION": ("unusual_shelf_interaction", "unusual_shelf_interaction"),
    "ZONE_DWELL": ("zone_dwell", "zone_dwell"),
    "HAND_RAISED": ("hand_raised", "hand_raised_detected"),
    "JUMPING": ("jumping", "jumping_detected"),
    "RUNNING": ("running", "running_detected"),
    "PHYSICAL_ALTERCATION": ("physical_altercation", "possible_physical_altercation"),
}


def resolve_activity_incident_mapping(activity_label: str) -> tuple[str, str]:
    """Map built-in or VideoMAE dynamic activity labels to (rule_event_type, incident_category)."""
    norm = activity_label.strip().upper()
    if norm in ACTIVITY_TO_INCIDENT_CATEGORY:
        return ACTIVITY_TO_INCIDENT_CATEGORY[norm]
    slug = norm.lower().replace(" ", "_")
    return ("custom_action", f"custom_action_{slug}"[:96])


def is_timestamp_in_schedule(ts_utc: datetime, schedule: dict | None) -> bool:
    """Check whether a UTC timestamp falls inside a rule's configured local schedule."""
    if not schedule:
        return True
    start_str = schedule.get("start")
    end_str = schedule.get("end")
    if not start_str or not end_str:
        return True

    tz_name = str(schedule.get("timezone", "Asia/Kolkata"))
    tz: tzinfo
    try:
        tz = ZoneInfo(tz_name)
    except Exception as exc:
        logger.warning("Invalid rule timezone '%s', falling back to UTC: %s", tz_name, exc)
        tz = UTC

    local_t = ts_utc.astimezone(tz).time()
    sh, sm = [int(x) for x in start_str.split(":")]
    eh, em = [int(x) for x in end_str.split(":")]
    start_t = time(sh, sm)
    end_t = time(eh, em)

    if start_t <= end_t:
        return start_t <= local_t <= end_t
    # Overnight window (e.g., 22:00 -> 06:00)
    return local_t >= start_t or local_t <= end_t


_SUSPICIOUS_ELIGIBLE_TYPES = frozenset(
    {
        "possible_item_concealment",
        "zone_entry",
        "unattended_object",
        "person_fall",
        "zone_dwell",
    }
)


EXPLICIT_RULE_ONLY_ACTIVITIES = frozenset(
    {
        "WALKING",
        "ZONE_DWELL",
        "SHELF_INTERACTION",
        "LEAVING_OBJECT",
        "HAND_RAISED",
        "JUMPING",
        "RUNNING",
    }
)


def should_emit_incident(
    is_normal: bool, activity_label: str, matched_rule
) -> bool:
    """Only escalate routine, posture/kinematic, or custom action cues when an active Smart Rule matches."""
    if matched_rule is not None:
        return True
    if is_normal or activity_label in EXPLICIT_RULE_ONLY_ACTIVITIES:
        return False
    return True


def candidate_rule_event_types(rule_event_type: str) -> list[str]:
    """Return ordered active rule event_types that match an observed event type."""
    candidates = [rule_event_type]
    if rule_event_type == "unusual_shelf_interaction":
        candidates.append("zone_dwell")
    elif rule_event_type in _SUSPICIOUS_ELIGIBLE_TYPES:
        candidates.append("suspicious_activity")
    if "custom_action" not in candidates:
        candidates.append("custom_action")
    return candidates


_GENERIC_INTENT_KEYWORDS = frozenset(
    {
        "suspicious",
        "object",
        "restricted",
        "fall",
        "pocket",
        "bag",
        "hand",
        "jump",
        "run",
        "fight",
        "altercation",
    }
)


def _action_term_matches(term: str, haystack: str) -> bool:
    """Match an action term or its stripped verb root cleanly against normalized evidence text."""
    t = term.strip().lower().replace("_", " ")
    if not t:
        return False
    if t in haystack:
        return True
    if t.endswith("ing") and len(t) >= 6:
        if t[:-3] in haystack:
            return True
        if len(t) >= 7 and t[-4] == t[-5] and t[:-4] in haystack:
            return True
    elif t.endswith("ed") and len(t) >= 5 and t[:-2] in haystack:
        return True
    elif t.endswith("s") and len(t) >= 4 and t[:-1] in haystack:
        return True
    return False


def rule_matches_conditions(
    conditions: dict | None,
    evidence_objects: tuple[str, ...] | list[str] = (),
    evidence_summary: str = "",
    activity_label: str = "",
    rule_event_type: str = "",
) -> bool:
    """Enforce optional watched_objects, watched_actions, and keyword constraints in rule.conditions."""
    if not conditions or not isinstance(conditions, dict):
        return rule_event_type != "custom_action"

    watched = [
        str(obj).strip().upper()
        for obj in (conditions.get("watched_objects") or [])
        if str(obj).strip()
    ]
    if watched:
        observed = {str(obj).strip().upper() for obj in evidence_objects if str(obj).strip()}
        if not observed or not (observed & set(watched)):
            return False

    haystack = f"{activity_label} {evidence_summary} {' '.join(evidence_objects)}".lower().replace("_", " ")

    watched_actions = [
        str(act).strip().lower()
        for act in (conditions.get("watched_actions") or [])
        if str(act).strip()
    ]
    if watched_actions:
        if not any(_action_term_matches(act, haystack) for act in watched_actions):
            return False

    raw_keywords = [
        str(kw).strip().lower()
        for kw in (conditions.get("keywords") or [])
        if str(kw).strip()
    ]
    specific_keywords = [kw for kw in raw_keywords if kw not in _GENERIC_INTENT_KEYWORDS]
    if specific_keywords:
        if not any(_action_term_matches(kw, haystack) for kw in specific_keywords):
            return False
    elif rule_event_type == "custom_action" and not watched_actions and not watched:
        # Never let an empty custom_action rule match unrelated routine activities
        return False

    return True


def select_matching_active_rule(
    rules: list,
    rule_event_type: str,
    camera_id: uuid.UUID | None,
    zone_id: uuid.UUID | None,
    event_ts: datetime,
    evidence_objects: tuple[str, ...] | list[str] = (),
    evidence_summary: str = "",
    target_class: str | None = None,
    activity_label: str = "",
):
    """Select highest-priority matching rule (exact match first, enforcing rule.conditions)."""
    allowed = set(candidate_rule_event_types(rule_event_type))
    filtered = [r for r in rules if r.event_type in allowed]
    filtered.sort(key=lambda r: (0 if r.event_type == rule_event_type else 1))
    for rule in filtered:
        if rule.camera_id is not None and rule.camera_id != camera_id:
            continue
        if rule.zone_id is not None and rule.zone_id != zone_id:
            continue
        configured_target = str(getattr(rule, "target_class", "") or "").strip().upper()
        observed_target = str(target_class or "").strip().upper()
        observed_targets = {observed_target, *(str(obj).strip().upper() for obj in evidence_objects)}
        if observed_target == "OBJECT":
            observed_targets.add("OBJECT")
        if configured_target and configured_target not in {"ANY", *observed_targets}:
            continue
        if not is_timestamp_in_schedule(event_ts, rule.schedule):
            continue
        if not rule_matches_conditions(
            getattr(rule, "conditions", None),
            evidence_objects=evidence_objects,
            evidence_summary=evidence_summary,
            activity_label=activity_label,
            rule_event_type=str(rule.event_type),
        ):
            continue
        return rule
    return None


async def _find_matching_active_rule(
    db: AsyncSession,
    rule_event_type: str,
    camera_id: uuid.UUID | None,
    zone_id: uuid.UUID | None,
    event_ts: datetime,
    evidence_objects: tuple[str, ...] | list[str] = (),
    evidence_summary: str = "",
    target_class: str | None = None,
    activity_label: str = "",
) -> tuple[MonitoringRule | None, bool]:
    """Find matching active rule (exact type first, then catch-all suspicious/custom_action)."""
    candidate_types = candidate_rule_event_types(rule_event_type)
    res = await db.execute(
        select(MonitoringRule).where(
            MonitoringRule.status == "active",
            MonitoringRule.event_type.in_(candidate_types),
        )
    )
    matched = select_matching_active_rule(
        list(res.scalars().all()),
        rule_event_type=rule_event_type,
        camera_id=camera_id,
        zone_id=zone_id,
        event_ts=event_ts,
        evidence_objects=evidence_objects,
        evidence_summary=evidence_summary,
        target_class=target_class,
        activity_label=activity_label,
    )
    return matched, False


async def _is_duplicate_incident(
    db: AsyncSession,
    event_category: str,
    camera_id: uuid.UUID | None,
    video_id: uuid.UUID | None,
    track_label: str | None,
    event_ts: datetime,
    dedup_seconds: int,
) -> bool:
    """Prevent duplicate incident alerts within the cooldown window."""
    window_start = event_ts - timedelta(seconds=dedup_seconds)
    window_end = event_ts + timedelta(seconds=dedup_seconds)
    stmt = select(Event).where(
        Event.event_category == event_category,
        Event.started_at >= window_start,
        Event.started_at <= window_end,
        Event.state != "cancelled",
    )
    if video_id is not None:
        stmt = stmt.where(Event.video_id == video_id)
    elif camera_id is not None:
        stmt = stmt.where(Event.camera_id == camera_id)

    if track_label is not None:
        stmt = stmt.join(Track, Event.track_id == Track.id).where(
            Track.local_track_label == track_label
        )

    res = await db.execute(stmt.limit(1))
    return res.scalar_one_or_none() is not None


async def process_video_for_incidents(
    db: AsyncSession,
    video_id: uuid.UUID,
    sample_count: int = 12,
    run_action_model: bool = False,
    actor: AuthenticatedActor | None = None,
) -> tuple[int, int, int, int, list[Event]]:
    """Run Phase 3-6 pipeline on a video and persist candidate incidents & evidence."""
    import asyncio

    if not detection_manager.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Object detector is not loaded. "
                "Initialize weights via POST /api/v1/models/detector/load first."
            ),
        )

    video: UploadedVideo = await get_video_or_404(db, video_id)
    total = max(video.frame_count or 1, 1)
    count = min(max(sample_count, 2), total, 48)
    indices = (
        [0]
        if total == 1
        else sorted({round(i * ((total - 1) / (count - 1))) for i in range(count)})
    )

    inferred, _ = await asyncio.to_thread(
        run_video_frames_inference,
        video.storage_path,
        indices,
        None,
    )
    return await evaluate_frame_batches_for_incidents(
        db=db,
        video=video,
        inferred=inferred,
        run_action_model=run_action_model,
        actor=actor,
    )


async def evaluate_frame_batches_for_incidents(
    db: AsyncSession,
    video: UploadedVideo,
    inferred: list[tuple[int, float, list]],
    existing_track_rows: dict[str, Track] | None = None,
    run_action_model: bool = False,
    actor: AuthenticatedActor | None = None,
) -> tuple[int, int, int, int, list[Event]]:
    """Evaluate pre-inferred video frames against state machine + active NLP rules and persist incidents."""
    import asyncio

    settings = get_settings()
    if not inferred:
        return 0, len(existing_track_rows or {}), 0, 0, []

    indices = [f_idx for f_idx, _, _ in inferred]

    zone_map: dict[str, CameraZone] = {}
    zones: list[ZoneDef] = []
    if video.camera_id is not None:
        z_res = await db.execute(
            select(CameraZone).where(
                CameraZone.camera_id == video.camera_id,
                CameraZone.is_active.is_(True),
            )
        )
        for z in z_res.scalars().all():
            zone_map[z.zone_key] = z
            zones.append(
                ZoneDef(
                    zone_key=z.zone_key,
                    name=z.name,
                    zone_type=z.zone_type,
                    polygon_points=z.polygon_points,
                    is_restricted=z.is_restricted,
                )
            )

    tracker = create_tracker_instance()
    sm = TemporalActivityStateMachine(
        frame_width=video.width or 640,
        frame_height=video.height or 480,
        action_model_fine_tuned=settings.ACTION_MODEL_FINE_TUNED,
        min_unattended_frames=3,
    )

    base_ts = video.recorded_at or video.uploaded_at or utc_now()
    if base_ts.tzinfo is None:
        base_ts = base_ts.replace(tzinfo=UTC)

    track_last_box: dict[str, tuple[int, tuple[float, float, float, float], list[float]]] = {}
    track_meta: dict[str, dict] = {}
    pose_ready = activity_manager.is_pose_ready()
    action_ready = activity_manager.is_action_ready()
    frames_for_models: list = []
    if (pose_ready or (run_action_model and action_ready)) and video.storage_path:
        frames_for_models = await asyncio.to_thread(
            _extract_bgr_frames, video.storage_path, indices
        )

    for pos_idx, (frame_idx, offset_sec, boxes) in enumerate(inferred):
        frame_ts = base_ts + timedelta(seconds=offset_sec)
        tracked = tracker.update(boxes, frame_timestamp_sec=offset_sec)
        pose_cues = (
            await asyncio.to_thread(
                activity_manager.estimate_pose_cues,
                frames_for_models[pos_idx],
                tracked,
            )
            if pose_ready and pos_idx < len(frames_for_models)
            else {}
        )
        t_inputs = []
        for t in tracked:
            wrist_hip, hand_up = pose_cues.get(t.local_track_label, (False, False))
            t_inputs.append(
                FrameTrackInput(
                    t.local_track_label,
                    t.bbox_xyxy,
                    t.confidence,
                    pose_wrist_near_hip=wrist_hip,
                    pose_hand_raised=hand_up,
                )
            )
            entry = track_meta.setdefault(
                t.local_track_label,
                {
                    "first_seen": frame_ts,
                    "last_seen": frame_ts,
                    "points": [],
                    "confs": [],
                    "interruptions": 0,
                },
            )
            entry["last_seen"] = frame_ts
            entry["points"].append(
                {
                    "frame_index": frame_idx,
                    "timestamp_sec": round(offset_sec, 3),
                    "cx": t.center_xy[0],
                    "cy": t.center_xy[1],
                    "bbox": list(t.bbox_xyxy),
                }
            )
            entry["confs"].append(t.confidence)
            entry["interruptions"] = max(entry["interruptions"], t.interruption_count)
            track_last_box[t.local_track_label] = (
                frame_idx,
                t.bbox_xyxy,
                entry["confs"],
            )

        o_inputs = [
            FrameObjectInput(b.class_name, b.bbox_xyxy, b.confidence)
            for b in boxes
            if b.class_name != "PERSON"
        ]
        sm.process_frame(offset_sec, t_inputs, o_inputs, zones)

    # Persist Track records for incident linking unless supplied by live stream pass
    track_rows: dict[str, Track] = dict(existing_track_rows or {})
    if not track_rows:
        for label, meta in track_meta.items():
            row = Track(
                camera_id=video.camera_id,
                video_id=video.id,
                local_track_label=label,
                first_seen_at=meta["first_seen"],
                last_seen_at=meta["last_seen"],
                trajectory_points=meta["points"],
                confidence_avg=round(sum(meta["confs"]) / len(meta["confs"]), 4),
                interruption_count=meta["interruptions"],
                is_active=False,
            )
            db.add(row)
            track_rows[label] = row
        await db.flush()

    action_preds_dicts: list[dict] = []
    if run_action_model and action_ready and frames_for_models:
        preds = await asyncio.to_thread(
            activity_manager.predict_clip, frames_for_models, 3
        )
        action_preds_dicts = [
            {
                "action_label": p.action_label,
                "raw_label": p.raw_label,
                "confidence": p.confidence,
                "is_experimental": p.is_experimental,
                "note": p.note,
            }
            for p in preds
        ]

    activities: list[ObservableActivityOutput] = sm.summarize(
        action_predictions=action_preds_dicts
    )
    created_events: list[Event] = []
    pending_ws_payloads: list[dict] = []
    deduplicated_count = 0
    detector_version = detection_manager.health().version

    for act in activities:
        rule_event_type, incident_category = resolve_activity_incident_mapping(
            act.activity_label
        )

        matched_zone = zone_map.get(act.zone_key) if act.zone_key else None
        event_start_ts = base_ts + timedelta(seconds=act.start_sec)
        event_end_ts = base_ts + timedelta(seconds=act.end_sec)

        matched_rule, _ = await _find_matching_active_rule(
            db,
            rule_event_type=rule_event_type,
            camera_id=video.camera_id,
            zone_id=matched_zone.id if matched_zone else None,
            event_ts=event_start_ts,
            evidence_objects=act.evidence_objects,
            evidence_summary=act.evidence_summary,
            target_class="PERSON" if act.track_label else "OBJECT",
            activity_label=act.activity_label,
        )
        # Routine movement, holding an object, or setting an object on a table
        # only trigger alerts when explicitly covered by an active Smart Rule.
        if not should_emit_incident(act.is_normal, act.activity_label, matched_rule):
            continue

        trk_row = track_rows.get(act.track_label) if act.track_label else None
        is_dup = await _is_duplicate_incident(
            db,
            event_category=incident_category,
            camera_id=video.camera_id,
            video_id=video.id,
            track_label=act.track_label,
            event_ts=event_start_ts,
            dedup_seconds=settings.EVENT_DEDUP_WINDOW_SECONDS,
        )
        if is_dup:
            deduplicated_count += 1
            continue

        event_id = uuid.uuid4()
        incident_code = f"INC-{event_start_ts.strftime('%Y%m%d')}-{str(event_id)[:6].upper()}"

        conf_breakdown: dict = {}
        if act.track_label and act.track_label in track_last_box:
            _, _, confs = track_last_box[act.track_label]
            conf_breakdown["person_detector_avg"] = round(sum(confs) / len(confs), 4)
        if act.confidence is not None:
            conf_breakdown["action_model_confidence"] = act.confidence
        conf_breakdown["experimental"] = act.is_experimental

        uncertainty = act.uncertainty_notes
        if act.is_experimental:
            uncertainty = (
                f"{uncertainty} (Category '{incident_category}' uses experimental/untrained action cues; "
                "requires authorized human review.)"
            )

        rule_note = (
            f"Triggered by rule '{matched_rule.rule_name}'. "
            if matched_rule is not None
            else ""
        )
        ev = Event(
            id=event_id,
            incident_code=incident_code,
            event_category=incident_category,
            camera_id=video.camera_id,
            video_id=video.id,
            track_id=trk_row.id if trk_row else None,
            rule_id=matched_rule.id if matched_rule else None,
            rule_version=matched_rule.rule_version if matched_rule else 1,
            model_version=detector_version,
            state="candidate",
            review_status="pending_review",
            verification_status="checkout_verification_unavailable",
            uncertainty_notes=uncertainty,
            evidence_summary=f"{rule_note}{act.evidence_summary}",
            confidence_breakdown=conf_breakdown,
            started_at=event_start_ts,
            ended_at=event_end_ts,
        )
        db.add(ev)
        await db.flush()

        for stage in act.supporting_stages:
            db.add(
                EventObservation(
                    event_id=ev.id,
                    observation_type="temporal_state",
                    label=stage,
                    confidence=conf_breakdown.get("person_detector_avg"),
                    observed_at=event_start_ts,
                    payload={"activity": act.activity_label, "zone_key": act.zone_key},
                )
            )

        # Capture visual evidence (face-blurred snapshot + pre/post MP4 clip)
        snap_frame_idx = indices[0]
        snap_bbox = None
        if act.track_label and act.track_label in track_last_box:
            snap_frame_idx, snap_bbox, _ = track_last_box[act.track_label]

        snap_path, face_blurred = await asyncio.to_thread(
            save_event_snapshot_from_video,
            video.storage_path,
            snap_frame_idx,
            ev.id,
            settings,
            snap_bbox,
            act.track_label,
        )
        retention_until = compute_retention_deadline(settings)
        db.add(
            EvidenceAsset(
                event_id=ev.id,
                asset_type="snapshot",
                storage_uri=str(snap_path),
                mime_type="image/jpeg",
                face_blurred=face_blurred,
                retention_until=retention_until,
            )
        )

        clip_path, clip_dur = await asyncio.to_thread(
            extract_event_clip_from_video,
            video.storage_path,
            act.start_sec,
            act.end_sec,
            ev.id,
            settings,
        )
        db.add(
            EvidenceAsset(
                event_id=ev.id,
                asset_type="full_clip",
                storage_uri=str(clip_path),
                mime_type="video/mp4",
                face_blurred=False,
                duration_seconds=clip_dur,
                retention_until=retention_until,
            )
        )

        if snap_bbox is not None:
            face_path, face_meta = await asyncio.to_thread(
                save_person_face_crop_from_video,
                video.storage_path,
                snap_frame_idx,
                ev.id,
                settings,
                snap_bbox,
            )
            ev.confidence_breakdown = {**ev.confidence_breakdown, **face_meta}
            db.add(
                EvidenceAsset(
                    event_id=ev.id,
                    asset_type="person_face",
                    storage_uri=str(face_path),
                    mime_type="image/jpeg",
                    face_blurred=False,
                    retention_until=retention_until,
                )
            )

        if matched_rule is None or matched_rule.notification_enabled:
            notif_title = (
                f"Alert ({matched_rule.rule_name}): {incident_category.replace('_', ' ').title()}"
                if matched_rule is not None
                else f"Review Required: {incident_category.replace('_', ' ').title()}"
            )
            _, ws_payload = await create_notification_record(
                db=db,
                event_id=ev.id,
                title=notif_title,
                message=f"{rule_note}{act.evidence_summary}",
                severity="review_required",
            )
            pending_ws_payloads.append(ws_payload)
        created_events.append(ev)

    audit_actor = (
        audit_actor_fields(actor)
        if actor is not None
        else {"actor_id": None, "actor_label": "event-engine"}
    )
    db.add(
        AuditLog(
            **audit_actor,
            action="video.incidents_evaluated",
            resource_type="video",
            resource_id=str(video.id),
            details={
                "incidents_created": len(created_events),
                "incidents_deduplicated": deduplicated_count,
                "action_model_requested": run_action_model,
            },
        )
    )
    await db.commit()
    for ev in created_events:
        await db.refresh(ev)
    for ws_payload in pending_ws_payloads:
        await ws_notification_manager.broadcast_json(ws_payload)

    return (
        len(inferred),
        len(track_rows),
        len(created_events),
        deduplicated_count,
        created_events,
    )
