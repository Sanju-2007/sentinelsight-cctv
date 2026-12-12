"""Real-time uploaded video playback with live object detection and person movement tracking."""

import asyncio
from dataclasses import dataclass, field
from datetime import timedelta, timezone
import math
from pathlib import Path
import threading
import time
from uuid import UUID

import cv2
import numpy as np
from sqlalchemy import delete

from app.core.config import REPO_ROOT, get_settings
from app.database.base import utc_now
from app.database.session import async_session_factory
from app.models import CameraZone, Detection, MonitoringRule, Track, UploadedVideo
from app.providers.detectors import DetectionBox
from app.providers.trackers import TrackedObject
from app.services.detection_service import (
    detection_manager,
    sync_detector_registry,
)
from app.services.event_engine import (
    ACTIVITY_TO_INCIDENT_CATEGORY,
    evaluate_frame_batches_for_incidents,
    select_matching_active_rule,
)
from app.services.tracking_service import (
    create_tracker_instance,
    draw_tracks_on_frame,
    sync_tracker_registry,
)

import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.event_detection.state_machine import (  # noqa: E402
    FrameObjectInput,
    FrameTrackInput,
    TemporalActivityStateMachine,
    ZoneDef,
)


def describe_movement(trajectory: tuple[tuple[float, float], ...]) -> tuple[str, float]:
    """Compute human-readable movement label and total path length in pixels."""
    if len(trajectory) < 2:
        return "Entered View", 0.0

    total_dist = 0.0
    for i in range(1, len(trajectory)):
        total_dist += math.hypot(
            trajectory[i][0] - trajectory[i - 1][0],
            trajectory[i][1] - trajectory[i - 1][1],
        )

    # Compare recent window for immediate direction
    lookback = trajectory[-min(len(trajectory), 4)]
    dx = trajectory[-1][0] - lookback[0]
    dy = trajectory[-1][1] - lookback[1]
    step_dist = math.hypot(dx, dy)

    if step_dist < 6.0:
        return "Standing", round(total_dist, 1)
    if abs(dx) >= abs(dy):
        direction = "Moving Right" if dx > 0 else "Moving Left"
    else:
        direction = "Moving Forward" if dy > 0 else "Moving Back"
    return direction, round(total_dist, 1)


@dataclass
class LivePersonMovement:
    """Snapshot of a tracked person's current movement during live video playback."""

    track_label: str
    movement: str
    distance_px: float
    confidence: float
    points_count: int
    nearby_objects: list[str] = field(default_factory=list)


@dataclass
class LiveAlertSummary:
    """Real-time alert raised while a video is playing."""

    category: str
    title: str
    rule_name: str | None
    track_label: str | None
    summary: str
    timestamp_sec: float


@dataclass
class VideoLiveTrackingStatus:
    """Real-time status for a playing/tracking uploaded video."""

    video_id: str
    is_playing: bool = False
    completed: bool = False
    current_sec: float = 0.0
    duration_sec: float = 0.0
    progress_pct: float = 0.0
    frames_processed: int = 0
    processing_fps: float = 0.0
    people_count: int = 0
    objects_count: int = 0
    people: list[LivePersonMovement] = field(default_factory=list)
    alerts: list[LiveAlertSummary] = field(default_factory=list)
    incidents_saved: int = 0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "is_playing": self.is_playing,
            "completed": self.completed,
            "current_sec": round(self.current_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
            "progress_pct": round(self.progress_pct, 1),
            "frames_processed": self.frames_processed,
            "processing_fps": round(self.processing_fps, 1),
            "people_count": self.people_count,
            "objects_count": self.objects_count,
            "people": [
                {
                    "track_label": p.track_label,
                    "movement": p.movement,
                    "distance_px": p.distance_px,
                    "confidence": p.confidence,
                    "points_count": p.points_count,
                    "nearby_objects": p.nearby_objects,
                }
                for p in self.people
            ],
            "alerts": [
                {
                    "category": a.category,
                    "title": a.title,
                    "rule_name": a.rule_name,
                    "track_label": a.track_label,
                    "summary": a.summary,
                    "timestamp_sec": round(a.timestamp_sec, 2),
                }
                for a in self.alerts
            ],
            "incidents_saved": self.incidents_saved,
            "error": self.error,
        }


class VideoLiveTrackingRegistry:
    """Stores live per-video tracking telemetry for UI polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._statuses: dict[str, VideoLiveTrackingStatus] = {}

    def update(self, video_id: UUID, st: VideoLiveTrackingStatus) -> None:
        with self._lock:
            self._statuses[str(video_id)] = st

    def get(self, video_id: UUID) -> VideoLiveTrackingStatus:
        with self._lock:
            st = self._statuses.get(str(video_id))
            if st is None:
                return VideoLiveTrackingStatus(video_id=str(video_id))
            return st


live_video_registry = VideoLiveTrackingRegistry()


def _nearby_object_labels(
    person_center: tuple[float, float],
    objects: list[DetectionBox],
    diag_px: float,
) -> list[str]:
    thresh = diag_px * 0.22
    found: list[str] = []
    for obj in objects:
        if obj.class_name == "PERSON":
            continue
        ocx = (obj.bbox_xyxy[0] + obj.bbox_xyxy[2]) * 0.5
        ocy = (obj.bbox_xyxy[1] + obj.bbox_xyxy[3]) * 0.5
        if math.hypot(person_center[0] - ocx, person_center[1] - ocy) <= thresh:
            if obj.class_name not in found:
                found.append(obj.class_name)
    return found


def _annotate_live_frame(
    frame_bgr: np.ndarray,
    tracks: list[TrackedObject],
    detections: list[DetectionBox],
    movements: dict[str, str],
    alert_banner: str | None = None,
) -> np.ndarray:
    """Draw clean White/Blue/Black bounding boxes, movement trails, movement tags, and alert badge."""
    annotated = draw_tracks_on_frame(frame_bgr, tracks, detections)
    h, w = annotated.shape[:2]

    # Add movement tag below each person's box & top-left live tracking HUD
    for trk in tracks:
        mov = movements.get(trk.local_track_label, "")
        if mov:
            x1 = int(round(trk.bbox_xyxy[0]))
            y2 = min(h - 8, int(round(trk.bbox_xyxy[3])) + 18)
            cv2.putText(
                annotated,
                mov,
                (max(4, x1), y2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (216, 78, 29),
                2,
                cv2.LINE_AA,
            )

    # Simple crisp HUD banner
    hud_text = f"Live Tracking | People: {len(tracks)}"
    cv2.rectangle(annotated, (8, 8), (min(w - 8, 260), 34), (10, 10, 10), -1)
    cv2.putText(
        annotated,
        hud_text,
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if alert_banner:
        (tw, _), _ = cv2.getTextSize(alert_banner, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        ax1 = max(8, w - tw - 28)
        cv2.rectangle(annotated, (ax1, 8), (w - 8, 34), (216, 78, 29), -1)
        cv2.putText(
            annotated,
            alert_banner,
            (ax1 + 10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


@dataclass(frozen=True)
class _StreamRuleRef:
    """Detached active rule snapshot safe for real-time MJPEG frame matching."""

    rule_name: str
    event_type: str
    camera_id: UUID | None
    zone_id: UUID | None
    schedule: dict | None


async def _load_stream_zones_and_rules(
    video: UploadedVideo,
) -> tuple[list[ZoneDef], dict[str, UUID], list[_StreamRuleRef]]:
    """Fetch configured camera zones and active monitoring rules for live playback."""
    from sqlalchemy import select

    zones: list[ZoneDef] = []
    zone_ids: dict[str, UUID] = {}
    rules: list[_StreamRuleRef] = []
    try:
        async with async_session_factory() as db:
            if video.camera_id is not None:
                z_res = await db.execute(
                    select(CameraZone).where(
                        CameraZone.camera_id == video.camera_id,
                        CameraZone.is_active.is_(True),
                    )
                )
                for z in z_res.scalars().all():
                    zone_ids[z.zone_key] = z.id
                    zones.append(
                        ZoneDef(
                            zone_key=z.zone_key,
                            name=z.name,
                            zone_type=z.zone_type,
                            polygon_points=z.polygon_points,
                            is_restricted=z.is_restricted,
                        )
                    )
            r_res = await db.execute(
                select(MonitoringRule).where(MonitoringRule.status == "active")
            )
            for r in r_res.scalars().all():
                if r.camera_id is not None and r.camera_id != video.camera_id:
                    continue
                rules.append(
                    _StreamRuleRef(
                        rule_name=r.rule_name,
                        event_type=r.event_type,
                        camera_id=r.camera_id,
                        zone_id=r.zone_id,
                        schedule=r.schedule,
                    )
                )
    except Exception:
        pass
    return zones, zone_ids, rules


def _box_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-6)


def _accumulate_frame_tracks(
    track_accum: dict[str, dict],
    tracked: list[TrackedObject],
    boxes: list[DetectionBox],
    frame_idx: int,
    offset_sec: float,
) -> dict[int, str]:
    """Accumulate track history and link PERSON detection indices by IoU."""
    det_to_label: dict[int, str] = {}
    for trk in tracked:
        pt = {
            "frame_index": frame_idx,
            "timestamp_sec": offset_sec,
            "cx": trk.center_xy[0],
            "cy": trk.center_xy[1],
            "bbox": list(trk.bbox_xyxy),
        }
        acc = track_accum.get(trk.local_track_label)
        if acc is None:
            track_accum[trk.local_track_label] = {
                "first_sec": offset_sec,
                "last_sec": offset_sec,
                "points": [pt],
                "confs": [trk.confidence],
                "interruptions": trk.interruption_count,
            }
        else:
            acc["last_sec"] = offset_sec
            acc["points"].append(pt)
            acc["confs"].append(trk.confidence)
            acc["interruptions"] = max(acc["interruptions"], trk.interruption_count)

        best_i = -1
        best_iou = 0.2
        for d_i, b in enumerate(boxes):
            if b.class_name != "PERSON" or d_i in det_to_label:
                continue
            iou = _box_iou(b.bbox_xyxy, trk.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_i = d_i
        if best_i >= 0:
            det_to_label[best_i] = trk.local_track_label
    return det_to_label


def _evaluate_live_frame_alerts(
    sm: TemporalActivityStateMachine,
    tracked: list[TrackedObject],
    non_person_objs: list[DetectionBox],
    zones: list[ZoneDef],
    zone_ids: dict[str, UUID],
    active_rules: list[_StreamRuleRef],
    camera_id: UUID | None,
    base_ts,
    offset_sec: float,
    w: int,
    h: int,
    diag_px: float,
    seen_alert_keys: set[tuple[str, str | None]],
    live_alerts: list[LiveAlertSummary],
) -> None:
    """Advance temporal state machine for one live frame and append any triggered alerts."""
    sm.frame_width = max(1, w)
    sm.frame_height = max(1, h)
    sm.diag = diag_px
    sm.proximity_px = diag_px * 0.22
    sm.process_frame(
        offset_sec,
        [FrameTrackInput(t.local_track_label, t.bbox_xyxy, t.confidence) for t in tracked],
        [FrameObjectInput(b.class_name, b.bbox_xyxy, b.confidence) for b in non_person_objs],
        zones,
    )
    for act in sm.summarize():
        mapping = ACTIVITY_TO_INCIDENT_CATEGORY.get(act.activity_label)
        if mapping is None:
            continue
        rule_ev_type, inc_cat = mapping
        matched_rule = select_matching_active_rule(
            active_rules,
            rule_event_type=rule_ev_type,
            camera_id=camera_id,
            zone_id=zone_ids.get(act.zone_key) if act.zone_key else None,
            event_ts=base_ts + timedelta(seconds=act.start_sec),
        )
        matched_rule_name = matched_rule.rule_name if matched_rule is not None else None
        if act.is_normal and matched_rule_name is None:
            continue
        key = (inc_cat, act.track_label)
        if key not in seen_alert_keys:
            seen_alert_keys.add(key)
            title_cat = inc_cat.replace("_", " ").title()
            live_alerts.append(
                LiveAlertSummary(
                    category=inc_cat,
                    title=(
                        f"{matched_rule_name}: {title_cat}"
                        if matched_rule_name
                        else title_cat
                    ),
                    rule_name=matched_rule_name,
                    track_label=act.track_label,
                    summary=act.evidence_summary,
                    timestamp_sec=offset_sec,
                )
            )


async def _persist_completed_pass(
    video: UploadedVideo,
    track_accum: dict[str, dict],
    frame_detections: list[tuple[int, float, list[DetectionBox], dict[int, str]]],
) -> int:
    """Persist completed live-tracking pass and auto-create alerts/evidence in PostgreSQL."""
    if not track_accum and not frame_detections:
        return 0

    base_ts = video.recorded_at or video.uploaded_at or utc_now()
    if base_ts.tzinfo is None:
        base_ts = base_ts.replace(tzinfo=timezone.utc)

    created_count = 0
    async with async_session_factory() as db:
        await db.execute(delete(Detection).where(Detection.video_id == video.id))
        await db.execute(delete(Track).where(Track.video_id == video.id))

        track_models: dict[str, Track] = {}
        for label, acc in track_accum.items():
            confs = acc["confs"]
            row = Track(
                camera_id=video.camera_id,
                video_id=video.id,
                local_track_label=label,
                first_seen_at=base_ts + timedelta(seconds=acc["first_sec"]),
                last_seen_at=base_ts + timedelta(seconds=acc["last_sec"]),
                trajectory_points=acc["points"],
                confidence_avg=round(sum(confs) / len(confs), 4) if confs else None,
                interruption_count=acc["interruptions"],
                is_active=False,
            )
            db.add(row)
            track_models[label] = row

        await db.flush()

        inferred_batches: list[tuple[int, float, list[DetectionBox]]] = []
        for frame_idx, offset_sec, boxes, det_to_label in frame_detections:
            frame_ts = base_ts + timedelta(seconds=offset_sec)
            inferred_batches.append((frame_idx, offset_sec, boxes))
            for d_idx, box in enumerate(boxes):
                lbl = det_to_label.get(d_idx)
                trk_uuid = track_models[lbl].id if lbl and lbl in track_models else None
                db.add(
                    Detection(
                        camera_id=video.camera_id,
                        video_id=video.id,
                        track_id=trk_uuid,
                        frame_index=frame_idx,
                        frame_timestamp=frame_ts,
                        class_name=box.class_name,
                        confidence=box.confidence,
                        bbox=list(box.bbox_xyxy),
                        model_version=box.model_version,
                    )
                )

        await db.commit()
        await sync_detector_registry(db)
        await sync_tracker_registry(db)

        # Sample up to 36 inferred frames from this pass to evaluate alerts + active rules automatically
        if inferred_batches:
            if len(inferred_batches) > 36:
                step = len(inferred_batches) / 36.0
                sampled = [inferred_batches[int(i * step)] for i in range(36)]
            else:
                sampled = inferred_batches
            _, _, created_count, _, _ = await evaluate_frame_batches_for_incidents(
                db=db,
                video=video,
                inferred=sampled,
                existing_track_rows=track_models,
                run_action_model=False,
            )
    return created_count


def _render_annotated_jpeg(
    frame_bgr: np.ndarray,
    tracks: list[TrackedObject],
    detections: list[DetectionBox],
    movements: dict[str, str],
    alert_banner: str | None = None,
) -> bytes | None:
    """Annotate frame and encode to JPEG bytes in a worker thread."""
    annotated = _annotate_live_frame(
        frame_bgr, tracks, detections, movements, alert_banner
    )
    ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok_enc else None


async def stream_live_video_tracking(
    video: UploadedVideo,
    request,
    loop: bool = False,
):
    """Async generator yielding live-tracked MJPEG frames for an uploaded video."""
    if not detection_manager.is_ready():
        await asyncio.to_thread(detection_manager.load)

    if not detection_manager.is_ready():
        health = detection_manager.health()
        live_video_registry.update(
            video.id,
            VideoLiveTrackingStatus(
                video_id=str(video.id),
                is_playing=False,
                error=health.detail,
            ),
        )
        return

    settings = get_settings()
    target_fps = max(4, min(settings.TARGET_INFERENCE_FPS, 12))
    video_path = Path(video.storage_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        live_video_registry.update(
            video.id,
            VideoLiveTrackingStatus(
                video_id=str(video.id),
                is_playing=False,
                error="Unable to open video file for live tracking.",
            ),
        )
        return

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
    if src_fps <= 0:
        src_fps = 10.0
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1), 1)
    duration_sec = video.duration_seconds or round(total_frames / src_fps, 2)
    stride = max(1, round(src_fps / target_fps))
    frame_interval_sec = 1.0 / float(target_fps)

    zones, zone_ids, active_rules = await _load_stream_zones_and_rules(video)
    base_ts = video.recorded_at or video.uploaded_at or utc_now()
    if base_ts.tzinfo is None:
        base_ts = base_ts.replace(tzinfo=timezone.utc)

    tracker = create_tracker_instance()
    track_accum: dict[str, dict] = {}
    frame_detections: list[tuple[int, float, list[DetectionBox], dict[int, str]]] = []
    saved_first_pass = False
    processed_count = 0
    incidents_saved_count = 0
    seen_alert_keys: set[tuple[str, str | None]] = set()
    live_alerts: list[LiveAlertSummary] = []

    try:
        while True:
            tracker.reset()
            sm = TemporalActivityStateMachine(
                frame_width=video.width or 640,
                frame_height=video.height or 480,
                action_model_fine_tuned=settings.ACTION_MODEL_FINE_TUNED,
                min_unattended_frames=3,
            )
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            frame_idx = 0

            while frame_idx < total_frames:
                if await request.is_disconnected():
                    return

                loop_t0 = time.perf_counter()
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
                ret, bgr = await asyncio.to_thread(cap.read)
                if not ret or bgr is None:
                    break

                offset_sec = round(frame_idx / src_fps, 3)
                boxes = await asyncio.to_thread(detection_manager.detect, bgr)
                tracked = tracker.update(boxes, frame_timestamp_sec=offset_sec)

                h, w = bgr.shape[:2]
                diag_px = math.hypot(w, h)
                non_person_objs = [b for b in boxes if b.class_name != "PERSON"]

                movements_map: dict[str, str] = {}
                people_snapshot: list[LivePersonMovement] = []

                for trk in tracked:
                    mov_label, dist_px = describe_movement(trk.trajectory)
                    movements_map[trk.local_track_label] = mov_label
                    nearby = _nearby_object_labels(trk.center_xy, non_person_objs, diag_px)
                    people_snapshot.append(
                        LivePersonMovement(
                            track_label=trk.local_track_label,
                            movement=mov_label,
                            distance_px=dist_px,
                            confidence=trk.confidence,
                            points_count=len(trk.trajectory),
                            nearby_objects=nearby,
                        )
                    )

                if not saved_first_pass:
                    det_to_label = _accumulate_frame_tracks(
                        track_accum, tracked, boxes, frame_idx, offset_sec
                    )
                    frame_detections.append((frame_idx, offset_sec, boxes, det_to_label))

                _evaluate_live_frame_alerts(
                    sm=sm,
                    tracked=tracked,
                    non_person_objs=non_person_objs,
                    zones=zones,
                    zone_ids=zone_ids,
                    active_rules=active_rules,
                    camera_id=video.camera_id,
                    base_ts=base_ts,
                    offset_sec=offset_sec,
                    w=w,
                    h=h,
                    diag_px=diag_px,
                    seen_alert_keys=seen_alert_keys,
                    live_alerts=live_alerts,
                )

                alert_hud = (
                    f"ALERT: {live_alerts[-1].title}"[:48]
                    if live_alerts
                    else None
                )
                jpeg_bytes = await asyncio.to_thread(
                    _render_annotated_jpeg, bgr, tracked, boxes, movements_map, alert_hud
                )
                if jpeg_bytes is not None:
                    processed_count += 1
                    elapsed = time.perf_counter() - loop_t0
                    proc_fps = 1.0 / max(elapsed, 1e-3)
                    live_video_registry.update(
                        video.id,
                        VideoLiveTrackingStatus(
                            video_id=str(video.id),
                            is_playing=True,
                            completed=False,
                            current_sec=offset_sec,
                            duration_sec=duration_sec,
                            progress_pct=min(100.0, ((frame_idx + 1) / total_frames) * 100.0),
                            frames_processed=processed_count,
                            processing_fps=proc_fps,
                            people_count=len(tracked),
                            objects_count=len(non_person_objs),
                            people=people_snapshot,
                            alerts=list(live_alerts),
                            incidents_saved=incidents_saved_count,
                        ),
                    )
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpeg_bytes + b"\r\n"

                    sleep_for = frame_interval_sec - (time.perf_counter() - loop_t0)
                    if sleep_for > 0:
                        await asyncio.sleep(sleep_for)

                frame_idx += stride

            if not saved_first_pass:
                saved_first_pass = True
                try:
                    incidents_saved_count = await _persist_completed_pass(
                        video, track_accum, frame_detections
                    )
                    cur_status = live_video_registry.get(video.id)
                    cur_status.incidents_saved = incidents_saved_count
                    live_video_registry.update(video.id, cur_status)
                except Exception:
                    pass

            if not loop:
                live_video_registry.update(
                    video.id,
                    VideoLiveTrackingStatus(
                        video_id=str(video.id),
                        is_playing=False,
                        completed=True,
                        current_sec=duration_sec,
                        duration_sec=duration_sec,
                        progress_pct=100.0,
                        frames_processed=processed_count,
                        processing_fps=0.0,
                        people_count=len(people_snapshot) if processed_count else 0,
                        objects_count=len(non_person_objs) if processed_count else 0,
                        people=people_snapshot if processed_count else [],
                        alerts=list(live_alerts),
                        incidents_saved=incidents_saved_count,
                    ),
                )
                break
    finally:
        cap.release()
