"""Temporal activity & event-candidate state machine (Phase 5).

Separates observable spatio-temporal / model-derived activities from candidate
incident conclusions and explicitly flags experimental predictions.
"""

from dataclasses import dataclass, field
import math


def point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon check for 2D vertices [[x, y], ...]."""
    if len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj != yi) else 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


def _bbox_footpoint(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) * 0.5, bbox[3])


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass(frozen=True)
class ZoneDef:
    """Configured camera ROI polygon."""

    zone_key: str
    name: str
    zone_type: str
    polygon_points: list[list[float]]
    is_restricted: bool


@dataclass(frozen=True)
class FrameTrackInput:
    """Single tracked person in a frame."""

    local_track_label: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class FrameObjectInput:
    """Single detected non-person object in a frame."""

    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class ObservableActivityOutput:
    """Observable activity classified for a track or scene segment."""

    activity_label: str
    track_label: str | None
    zone_key: str | None
    start_sec: float
    end_sec: float
    state: str
    is_normal: bool
    is_experimental: bool
    confidence: float | None
    evidence_summary: str
    uncertainty_notes: str
    supporting_stages: tuple[str, ...]


def _bbox_overlaps(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


@dataclass
class _TrackTemporalState:
    first_sec: float
    last_sec: float
    positions: list[tuple[float, float, float]] = field(default_factory=list)  # (t, cx, cy)
    aspect_ratios: list[float] = field(default_factory=list)
    zones_visited: list[str] = field(default_factory=list)
    restricted_frames: int = 0
    restricted_first_sec: float | None = None
    shelf_frames: int = 0
    near_product_frames: int = 0
    near_bag_frames: int = 0
    item_disappeared_frames: int = 0
    item_in_torso_frames: int = 0
    last_item_class: str | None = None
    last_item_sec: float | None = None
    stages: list[str] = field(default_factory=list)
    concealment_state: str = "IDLE"


class TemporalActivityStateMachine:
    """Evaluates multi-frame tracks, zones, and object proximity over a timeline."""

    def __init__(
        self,
        frame_width: int = 640,
        frame_height: int = 480,
        action_model_fine_tuned: bool = False,
        proximity_ratio: float = 0.22,
        min_unattended_frames: int = 4,
    ) -> None:
        self.frame_width = max(1, frame_width)
        self.frame_height = max(1, frame_height)
        self.diag = math.hypot(self.frame_width, self.frame_height)
        self.action_model_fine_tuned = action_model_fine_tuned
        self.proximity_px = self.diag * proximity_ratio
        self.min_unattended_frames = max(2, min_unattended_frames)

        self._tracks: dict[str, _TrackTemporalState] = {}
        self._unattended_object_streaks: dict[str, int] = {}
        self._unattended_first_sec: dict[str, float] = {}
        self._unattended_last_sec: dict[str, float] = {}

    def _normalize_zone_polygon(self, poly: list[list[float]]) -> list[list[float]]:
        """Support both normalized [0..1] polygons and pixel coordinates."""
        if not poly:
            return []
        all_unit = all(0.0 <= float(x) <= 1.0 and 0.0 <= float(y) <= 1.0 for x, y in poly)
        if all_unit:
            return [[float(x) * self.frame_width, float(y) * self.frame_height] for x, y in poly]
        return [[float(x), float(y)] for x, y in poly]

    def process_frame(
        self,
        timestamp_sec: float,
        tracks: list[FrameTrackInput],
        objects: list[FrameObjectInput],
        zones: list[ZoneDef],
    ) -> None:
        """Advance temporal state machines for one sampled video/stream frame."""
        norm_zones = [
            (z, self._normalize_zone_polygon(z.polygon_points)) for z in zones
        ]

        person_centers: list[tuple[float, float]] = []
        for trk in tracks:
            cx, cy = _bbox_center(trk.bbox_xyxy)
            fx, fy = _bbox_footpoint(trk.bbox_xyxy)
            person_centers.append((cx, cy))
            w = max(1.0, trk.bbox_xyxy[2] - trk.bbox_xyxy[0])
            h = max(1.0, trk.bbox_xyxy[3] - trk.bbox_xyxy[1])
            aspect = w / h

            st = self._tracks.get(trk.local_track_label)
            if st is None:
                st = _TrackTemporalState(
                    first_sec=timestamp_sec,
                    last_sec=timestamp_sec,
                    stages=["STATE_1_PERSON_DETECTED"],
                    concealment_state="PERSON_DETECTED",
                )
                self._tracks[trk.local_track_label] = st

            st.last_sec = timestamp_sec
            st.positions.append((timestamp_sec, cx, cy))
            st.aspect_ratios.append(aspect)

            for z, poly in norm_zones:
                if point_in_polygon(fx, fy, poly) or point_in_polygon(cx, cy, poly):
                    if z.zone_key not in st.zones_visited:
                        st.zones_visited.append(z.zone_key)
                    if z.is_restricted:
                        st.restricted_frames += 1
                        if st.restricted_first_sec is None:
                            st.restricted_first_sec = timestamp_sec
                    if z.zone_type == "shelf":
                        st.shelf_frames += 1
                        if "STATE_2_SHELF_ZONE_ASSOCIATED" not in st.stages:
                            st.stages.append("STATE_2_SHELF_ZONE_ASSOCIATED")
                            if st.concealment_state == "PERSON_DETECTED":
                                st.concealment_state = "IN_SHELF_AREA"

            # Check proximity to products/bottles/boxes and bags/backpacks
            px1, py1, px2, py2 = trk.bbox_xyxy
            ph = max(1.0, py2 - py1)
            pocket_y_min = py1 + 0.38 * ph
            pocket_y_max = py1 + 0.85 * ph

            nearby_items = [
                obj
                for obj in objects
                if obj.class_name in ("PRODUCT", "BOTTLE", "BOX")
                and (
                    _distance((cx, cy), _bbox_center(obj.bbox_xyxy)) <= self.proximity_px
                    or _bbox_overlaps(trk.bbox_xyxy, obj.bbox_xyxy)
                )
            ]
            near_product = len(nearby_items) > 0
            near_bag = any(
                obj.class_name in ("BAG", "BACKPACK")
                and (
                    _distance((cx, cy), _bbox_center(obj.bbox_xyxy)) <= self.proximity_px
                    or _bbox_overlaps(trk.bbox_xyxy, obj.bbox_xyxy)
                )
                for obj in objects
            )

            if near_product:
                st.near_product_frames += 1
                st.item_disappeared_frames = 0
                st.last_item_class = nearby_items[0].class_name
                st.last_item_sec = timestamp_sec
                if "STATE_3_PRODUCT_PROXIMITY" not in st.stages:
                    st.stages.append("STATE_3_PRODUCT_PROXIMITY")
                    st.concealment_state = "PRODUCT_INTERACTION"

                # Check if item overlaps the torso/waist pocket region of the person
                for item in nearby_items:
                    icx, icy = _bbox_center(item.bbox_xyxy)
                    if px1 <= icx <= px2 and pocket_y_min <= icy <= pocket_y_max:
                        st.item_in_torso_frames += 1
                        if "STATE_4_ITEM_AT_POCKET_TORSO" not in st.stages:
                            st.stages.append("STATE_4_ITEM_AT_POCKET_TORSO")
                        break
            elif st.near_product_frames >= 1:
                # Item previously handled/nearby is no longer visible while person remains present
                st.item_disappeared_frames += 1
                if (
                    st.item_disappeared_frames >= 2
                    and "STATE_4_ITEM_OCCLUDED_OR_POCKETED" not in st.stages
                ):
                    st.stages.append("STATE_4_ITEM_OCCLUDED_OR_POCKETED")
                    st.concealment_state = "POTENTIAL_ITEM_MOVEMENT"

            if near_bag:
                st.near_bag_frames += 1
                if st.near_product_frames > 0 and "STATE_4_BAG_PROXIMITY_OBSERVED" not in st.stages:
                    st.stages.append("STATE_4_BAG_PROXIMITY_OBSERVED")
                    st.concealment_state = "POTENTIAL_ITEM_MOVEMENT"

        # Unattended object check: bag/backpack/box with no nearby person across consecutive frames
        for obj in objects:
            if obj.class_name not in ("BAG", "BACKPACK", "BOX"):
                continue
            ocx, ocy = _bbox_center(obj.bbox_xyxy)
            bucket = f"{obj.class_name}_{int(ocx // 40)}_{int(ocy // 40)}"
            person_near = any(
                _distance((ocx, ocy), pc) <= self.proximity_px for pc in person_centers
            )
            if not person_near:
                self._unattended_object_streaks[bucket] = (
                    self._unattended_object_streaks.get(bucket, 0) + 1
                )
                self._unattended_first_sec.setdefault(bucket, timestamp_sec)
                self._unattended_last_sec[bucket] = timestamp_sec
            else:
                self._unattended_object_streaks[bucket] = 0
                self._unattended_first_sec.pop(bucket, None)

    def summarize(
        self, action_predictions: list[dict] | None = None
    ) -> list[ObservableActivityOutput]:
        """Emit observable normal & unusual activity outputs from accumulated temporal states."""
        activities: list[ObservableActivityOutput] = []
        preds = action_predictions or []

        for label, st in self._tracks.items():
            # 1. Restricted zone entry (deterministic spatial-temporal rule)
            if st.restricted_frames >= 1:
                activities.append(
                    ObservableActivityOutput(
                        activity_label="ENTERING_RESTRICTED_ZONE",
                        track_label=label,
                        zone_key=next(iter(st.zones_visited), None),
                        start_sec=st.restricted_first_sec or st.first_sec,
                        end_sec=st.last_sec,
                        state="OBSERVED",
                        is_normal=False,
                        is_experimental=False,
                        confidence=None,
                        evidence_summary=(
                            f"{label} entered a configured restricted zone across "
                            f"{st.restricted_frames} sampled frame(s)."
                        ),
                        uncertainty_notes="Polygon boundary check; verify authorization badge/schedule.",
                        supporting_stages=tuple(st.stages),
                    )
                )

            # 2. Possible fall heuristic (wide aspect ratio sustained -> experimental unless action model trained)
            wide_frames = sum(1 for a in st.aspect_ratios if a >= 1.2)
            if wide_frames >= 2:
                activities.append(
                    ObservableActivityOutput(
                        activity_label="FALLING",
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=st.first_sec,
                        end_sec=st.last_sec,
                        state="CANDIDATE",
                        is_normal=False,
                        is_experimental=not self.action_model_fine_tuned,
                        confidence=None,
                        evidence_summary=(
                            f"{label} bounding box aspect ratio exceeded 1.2 across {wide_frames} frames."
                        ),
                        uncertainty_notes=(
                            "Experimental posture/aspect cue; confirm visually before dispatch."
                        ),
                        supporting_stages=tuple(st.stages),
                    )
                )

            # 3. Multi-stage item interaction + bag OR pocket/disappearance cue (kept separate from theft conclusions!)
            if st.near_product_frames >= 1 and (
                st.near_bag_frames >= 1
                or st.item_disappeared_frames >= 2
                or (st.item_in_torso_frames >= 2 and len(st.positions) >= 3)
            ):
                item_lbl = st.last_item_class or "object"
                if st.near_bag_frames >= 1:
                    ev_summary = (
                        f"{label} showed sequential {item_lbl} proximity ({st.near_product_frames} frame(s)) "
                        f"and bag proximity ({st.near_bag_frames} frame(s))."
                    )
                elif st.item_disappeared_frames >= 2:
                    ev_summary = (
                        f"{label} handled or stood near {item_lbl} ({st.near_product_frames} frame(s)) "
                        f"before the {item_lbl} left camera view while {label} remained present ({st.item_disappeared_frames} frames)."
                    )
                else:
                    ev_summary = (
                        f"{label} moved {item_lbl} close to torso/pocket area across {st.item_in_torso_frames} frame(s)."
                    )
                activities.append(
                    ObservableActivityOutput(
                        activity_label="MOVING_ITEM_TOWARDS_BAG",
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=st.first_sec,
                        end_sec=st.last_sec,
                        state=st.concealment_state,
                        is_normal=False,
                        is_experimental=not self.action_model_fine_tuned,
                        confidence=None,
                        evidence_summary=ev_summary,
                        uncertainty_notes=(
                            "Experimental spatio-temporal observation only; not proof of concealment or nonpayment. "
                            "Checkout verification unavailable."
                        ),
                        supporting_stages=tuple(st.stages),
                    )
                )
            elif st.shelf_frames >= 1 or st.near_product_frames >= 1:
                activities.append(
                    ObservableActivityOutput(
                        activity_label="SHELF_INTERACTION",
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=st.first_sec,
                        end_sec=st.last_sec,
                        state=st.concealment_state,
                        is_normal=True,
                        is_experimental=False,
                        confidence=None,
                        evidence_summary=(
                            f"{label} interacted near shelf/{st.last_item_class or 'product'} area across {max(st.shelf_frames, st.near_product_frames)} frame(s)."
                        ),
                        uncertainty_notes="Routine shelf/product interaction observed (flagged only if covered by an active rule).",
                        supporting_stages=tuple(st.stages),
                    )
                )
            else:
                # Normal walking/presence trajectory or extended dwell
                disp = 0.0
                if len(st.positions) >= 2:
                    _, x0, y0 = st.positions[0]
                    _, x1, y1 = st.positions[-1]
                    disp = round(math.hypot(x1 - x0, y1 - y0), 1)
                dwell_sec = round(max(0.0, st.last_sec - st.first_sec), 1)
                act_lbl = "ZONE_DWELL" if dwell_sec >= 4.0 else "WALKING"
                activities.append(
                    ObservableActivityOutput(
                        activity_label=act_lbl,
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=st.first_sec,
                        end_sec=st.last_sec,
                        state="DWELLING" if act_lbl == "ZONE_DWELL" else "NORMAL_ACTIVITY",
                        is_normal=True,
                        is_experimental=False,
                        confidence=None,
                        evidence_summary=(
                            f"{label} tracked for {dwell_sec}s across {len(st.positions)} frame(s) (net displacement {disp} px)."
                        ),
                        uncertainty_notes="Routine movement observed; flagged only if covered by an active monitoring rule.",
                        supporting_stages=tuple(st.stages),
                    )
                )

        # 4. Unattended object check
        for bucket, streak in self._unattended_object_streaks.items():
            if streak >= self.min_unattended_frames:
                obj_cls = bucket.split("_")[0]
                activities.append(
                    ObservableActivityOutput(
                        activity_label="LEAVING_OBJECT",
                        track_label=None,
                        zone_key=None,
                        start_sec=self._unattended_first_sec.get(bucket, 0.0),
                        end_sec=self._unattended_last_sec.get(bucket, 0.0),
                        state="UNATTENDED_CANDIDATE",
                        is_normal=False,
                        is_experimental=False,
                        confidence=None,
                        evidence_summary=(
                            f"{obj_cls} remained stationary without an adjacent person across {streak} sampled frames."
                        ),
                        uncertainty_notes="Verify whether object belongs to staff or an active nearby customer.",
                        supporting_stages=("OBJECT_STATIONARY_NO_PERSON",),
                    )
                )

        # 5. Append clip-level VideoMAE predictions when available (kept explicitly labelled)
        for p in preds:
            activities.append(
                ObservableActivityOutput(
                    activity_label=str(p["action_label"]),
                    track_label=None,
                    zone_key=None,
                    start_sec=0.0,
                    end_sec=0.0,
                    state="ACTION_MODEL_CLIP",
                    is_normal=str(p["action_label"]) in {
                        "WALKING",
                        "PICKING_UP_ITEM",
                        "PUTTING_ITEM_BACK",
                        "SHELF_INTERACTION",
                    },
                    is_experimental=bool(p.get("is_experimental", True)),
                    confidence=float(p["confidence"]),
                    evidence_summary=f"Clip action prediction '{p['action_label']}' (raw: {p['raw_label']}).",
                    uncertainty_notes=str(p.get("note", "")),
                    supporting_stages=("VIDEOMAE_CLIP_CLASSIFIER",),
                )
            )

        return activities
