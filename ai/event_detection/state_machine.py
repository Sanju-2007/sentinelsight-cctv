"""Temporal activity & event-candidate state machine (Phase 5).

Separates observable spatio-temporal / model-derived activities from candidate
incident conclusions and explicitly flags experimental predictions.
"""

import math
from dataclasses import dataclass, field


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
    pose_wrist_near_hip: bool = False
    pose_hand_raised: bool = False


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
    evidence_objects: tuple[str, ...] = ()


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
    unclipped_wide_frames: int = 0
    severe_wide_frames: int = 0
    zones_visited: list[str] = field(default_factory=list)
    restricted_frames: int = 0
    restricted_first_sec: float | None = None
    restricted_zone_key: str | None = None
    active_zone_dwell: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    best_zone_dwell: dict[str, tuple[float, float, int]] = field(default_factory=dict)
    shelf_frames: int = 0
    near_product_frames: int = 0
    near_bag_frames: int = 0
    item_bag_overlap_frames: int = 0
    item_disappeared_frames: int = 0
    item_in_torso_frames: int = 0
    wrist_pocket_frames: int = 0
    hand_raised_frames: int = 0
    hand_raised_first_sec: float | None = None
    heights: list[float] = field(default_factory=list)
    y_tops: list[tuple[float, float]] = field(default_factory=list)
    fast_move_streak: int = 0
    max_fast_move_streak: int = 0
    fast_move_first_sec: float | None = None
    involved_objects: set[str] = field(default_factory=set)
    last_item_class: str | None = None
    last_item_sec: float | None = None
    stages: list[str] = field(default_factory=list)
    concealment_state: str = "IDLE"


@dataclass
class _UnattendedCluster:
    """Scale-invariant spatial cluster for tracking potential unattended objects."""

    class_name: str
    norm_cx: float
    norm_cy: float
    streak: int
    first_sec: float
    last_sec: float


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
        self._unattended_clusters: list[_UnattendedCluster] = []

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
            st.heights.append(h)
            st.y_tops.append((timestamp_sec, trk.bbox_xyxy[1]))

            if len(st.positions) >= 2:
                prev_t, prev_cx, prev_cy = st.positions[-2]
                dt = timestamp_sec - prev_t
                if 0.05 <= dt <= 2.0:
                    norm_speed = math.hypot(cx - prev_cx, cy - prev_cy) / (dt * max(40.0, h))
                    if norm_speed >= 1.25:
                        st.fast_move_streak += 1
                        if st.fast_move_first_sec is None:
                            st.fast_move_first_sec = prev_t
                        st.max_fast_move_streak = max(
                            st.max_fast_move_streak, st.fast_move_streak
                        )
                    else:
                        st.fast_move_streak = 0

            if trk.pose_hand_raised:
                st.hand_raised_frames += 1
                if st.hand_raised_first_sec is None:
                    st.hand_raised_first_sec = timestamp_sec
                if "POSE_HAND_RAISED" not in st.stages:
                    st.stages.append("POSE_HAND_RAISED")

            inside_zones: set[str] = set()
            for z, poly in norm_zones:
                if point_in_polygon(fx, fy, poly) or point_in_polygon(cx, cy, poly):
                    inside_zones.add(z.zone_key)
                    if z.zone_key not in st.zones_visited:
                        st.zones_visited.append(z.zone_key)
                    if z.is_restricted:
                        st.restricted_frames += 1
                        if st.restricted_first_sec is None:
                            st.restricted_first_sec = timestamp_sec
                            st.restricted_zone_key = z.zone_key
                    if z.zone_type == "shelf":
                        st.shelf_frames += 1
                        if "STATE_2_SHELF_ZONE_ASSOCIATED" not in st.stages:
                            st.stages.append("STATE_2_SHELF_ZONE_ASSOCIATED")
                            if st.concealment_state == "PERSON_DETECTED":
                                st.concealment_state = "IN_SHELF_AREA"

            # Maintain per-zone contiguous dwell windows (gap > 2.5s or exit resets active window)
            for z_key in list(st.active_zone_dwell.keys()):
                if z_key not in inside_zones:
                    st.active_zone_dwell.pop(z_key, None)
            for z_key in inside_zones:
                prev = st.active_zone_dwell.get(z_key)
                if prev is not None and (timestamp_sec - prev[1]) <= 2.5:
                    updated = (prev[0], timestamp_sec, prev[2] + 1)
                else:
                    updated = (timestamp_sec, timestamp_sec, 1)
                st.active_zone_dwell[z_key] = updated
                best = st.best_zone_dwell.get(z_key)
                if best is None or (updated[1] - updated[0]) > (best[1] - best[0]):
                    st.best_zone_dwell[z_key] = updated

            # Check proximity to products/bottles/boxes and bags/backpacks
            px1, py1, px2, py2 = trk.bbox_xyxy
            is_edge_clipped = (
                px1 <= 4.0
                or py1 <= 4.0
                or px2 >= self.frame_width - 4.0
                or py2 >= self.frame_height - 4.0
            )
            if aspect >= 1.35 and not is_edge_clipped:
                st.unclipped_wide_frames += 1
            if aspect >= 1.55:
                st.severe_wide_frames += 1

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
            nearby_bags = [
                obj
                for obj in objects
                if obj.class_name in ("BAG", "BACKPACK")
                and (
                    _distance((cx, cy), _bbox_center(obj.bbox_xyxy)) <= self.proximity_px
                    or _bbox_overlaps(trk.bbox_xyxy, obj.bbox_xyxy)
                )
            ]
            near_bag = len(nearby_bags) > 0

            if trk.pose_wrist_near_hip and st.near_product_frames >= 1:
                st.wrist_pocket_frames += 1
                if "STATE_4_POSE_WRIST_POCKET_PROXIMITY" not in st.stages:
                    st.stages.append("STATE_4_POSE_WRIST_POCKET_PROXIMITY")

            if near_product:
                st.near_product_frames += 1
                st.item_disappeared_frames = 0
                st.last_item_class = nearby_items[0].class_name
                st.last_item_sec = timestamp_sec
                for item in nearby_items:
                    st.involved_objects.add(item.class_name)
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
                # If the handled object class is still visible on a table/floor elsewhere in the scene,
                # the person simply put it down rather than concealing it in a pocket.
                item_still_visible = st.last_item_class is not None and any(
                    obj.class_name == st.last_item_class for obj in objects
                )
                if item_still_visible:
                    st.item_disappeared_frames = 0
                else:
                    # Item previously handled/nearby left camera view; corroborate before flagging concealment
                    st.item_disappeared_frames += 1
                    if (
                        st.item_disappeared_frames >= 2
                        and (st.item_in_torso_frames >= 1 or st.wrist_pocket_frames >= 1)
                        and "STATE_4_ITEM_OCCLUDED_OR_POCKETED" not in st.stages
                    ):
                        st.stages.append("STATE_4_ITEM_OCCLUDED_OR_POCKETED")
                        st.concealment_state = "POTENTIAL_ITEM_MOVEMENT"

            if near_bag:
                st.near_bag_frames += 1
                for bag in nearby_bags:
                    st.involved_objects.add(bag.class_name)
                bag_overlapped = any(
                    _bbox_overlaps(item.bbox_xyxy, bag.bbox_xyxy)
                    or _distance(_bbox_center(item.bbox_xyxy), _bbox_center(bag.bbox_xyxy))
                    <= 0.10 * self.diag
                    for item in nearby_items
                    for bag in nearby_bags
                )
                if bag_overlapped:
                    st.item_bag_overlap_frames += 1
                if (
                    (bag_overlapped or st.item_disappeared_frames >= 2)
                    and st.near_product_frames > 0
                    and "STATE_4_BAG_PROXIMITY_OBSERVED" not in st.stages
                ):
                    st.stages.append("STATE_4_BAG_PROXIMITY_OBSERVED")
                    st.concealment_state = "POTENTIAL_ITEM_MOVEMENT"

        # Unattended object check: scale-invariant normalized clustering (replaces fixed 40px buckets)
        for obj in objects:
            if obj.class_name not in ("BAG", "BACKPACK", "BOX"):
                continue
            ocx, ocy = _bbox_center(obj.bbox_xyxy)
            norm_x = ocx / self.frame_width
            norm_y = ocy / self.frame_height

            matched_cluster: _UnattendedCluster | None = None
            best_dist = 0.06  # max 6% normalized frame displacement to stay in same cluster
            for cl in self._unattended_clusters:
                if cl.class_name != obj.class_name:
                    continue
                d = math.hypot(norm_x - cl.norm_cx, norm_y - cl.norm_cy)
                if d <= best_dist:
                    best_dist = d
                    matched_cluster = cl

            person_near = any(
                _distance((ocx, ocy), pc) <= self.proximity_px for pc in person_centers
            )
            if not person_near:
                if matched_cluster is None:
                    self._unattended_clusters.append(
                        _UnattendedCluster(
                            class_name=obj.class_name,
                            norm_cx=norm_x,
                            norm_cy=norm_y,
                            streak=1,
                            first_sec=timestamp_sec,
                            last_sec=timestamp_sec,
                        )
                    )
                else:
                    matched_cluster.streak += 1
                    matched_cluster.norm_cx = 0.6 * matched_cluster.norm_cx + 0.4 * norm_x
                    matched_cluster.norm_cy = 0.6 * matched_cluster.norm_cy + 0.4 * norm_y
                    matched_cluster.last_sec = timestamp_sec
            elif matched_cluster is not None:
                matched_cluster.streak = 0
                matched_cluster.first_sec = timestamp_sec
                matched_cluster.last_sec = timestamp_sec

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
                        zone_key=st.restricted_zone_key,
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

            # 2. Possible fall heuristic (guard against brief bending & edge-clipped detections)
            y_drop = (
                (st.positions[-1][2] - st.positions[0][2])
                if len(st.positions) >= 2
                else 0.0
            )
            is_fall_candidate = (
                st.unclipped_wide_frames >= 3
                or (st.unclipped_wide_frames >= 2 and y_drop >= 0.08 * self.frame_height)
                or st.severe_wide_frames >= 3
            )
            if is_fall_candidate:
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
                            f"{label} showed sustained horizontal posture "
                            f"({max(st.unclipped_wide_frames, st.severe_wide_frames)} frames, "
                            f"vertical shift {round(y_drop, 1)} px)."
                        ),
                        uncertainty_notes=(
                            "Experimental posture/aspect cue; confirm visually before dispatch."
                        ),
                        supporting_stages=tuple(st.stages),
                    )
                )

            # 2b. Pose raised-hand cue (requires confident upper-body wrist-above-shoulder detections)
            if st.hand_raised_frames >= 2:
                activities.append(
                    ObservableActivityOutput(
                        activity_label="HAND_RAISED",
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=st.hand_raised_first_sec or st.first_sec,
                        end_sec=st.last_sec,
                        state="POSE_CUE_OBSERVED",
                        is_normal=True,
                        is_experimental=False,
                        confidence=None,
                        evidence_summary=(
                            f"{label} raised a hand above shoulder/head level across "
                            f"{st.hand_raised_frames} sampled frame(s)."
                        ),
                        uncertainty_notes=(
                            "Pose keypoint posture cue; flagged only when an active monitoring rule targets raised hands."
                        ),
                        supporting_stages=tuple(st.stages),
                    )
                )

            # 2c. Vertical leap kinematics (upward arc followed by downward landing within 2.5s)
            jump_peak = self._detect_jump_arc(st)
            if jump_peak is not None:
                j_start, j_end, j_lift = jump_peak
                activities.append(
                    ObservableActivityOutput(
                        activity_label="JUMPING",
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=j_start,
                        end_sec=j_end,
                        state="KINEMATIC_CANDIDATE",
                        is_normal=True,
                        is_experimental=not self.action_model_fine_tuned,
                        confidence=None,
                        evidence_summary=(
                            f"{label} showed a vertical upward leap and landing arc "
                            f"({round(j_lift, 1)} px vertical lift)."
                        ),
                        uncertainty_notes=(
                            "Vertical bounding-box displacement cue; flagged only when covered by an active rule."
                        ),
                        supporting_stages=tuple(st.stages) + ("VERTICAL_JUMP_ARC",),
                    )
                )

            # 2d. High-velocity running kinematics
            if st.max_fast_move_streak >= 2:
                activities.append(
                    ObservableActivityOutput(
                        activity_label="RUNNING",
                        track_label=label,
                        zone_key=st.zones_visited[0] if st.zones_visited else None,
                        start_sec=st.fast_move_first_sec or st.first_sec,
                        end_sec=st.last_sec,
                        state="KINEMATIC_CANDIDATE",
                        is_normal=True,
                        is_experimental=not self.action_model_fine_tuned,
                        confidence=None,
                        evidence_summary=(
                            f"{label} moved rapidly across {st.max_fast_move_streak} consecutive frame step(s)."
                        ),
                        uncertainty_notes=(
                            "Sustained high horizontal speed cue; flagged only when covered by an active rule."
                        ),
                        supporting_stages=tuple(st.stages) + ("FAST_DISPLACEMENT",),
                    )
                )

            # 3. Multi-stage item interaction corroborated with bag overlap/entry OR torso/pose pocket vanish
            # (Holding an object or setting it visibly down on a table stays routine unless covered by a rule)
            corroborated_bag_concealment = (
                st.item_bag_overlap_frames >= 2
                or (st.item_bag_overlap_frames >= 1 and st.item_disappeared_frames >= 1)
                or (st.near_bag_frames >= 1 and st.item_disappeared_frames >= 2)
            )
            corroborated_pocket_vanish = (
                st.item_disappeared_frames >= 2
                and (st.item_in_torso_frames >= 1 or st.wrist_pocket_frames >= 1)
            )
            if st.near_product_frames >= 1 and (
                corroborated_bag_concealment or corroborated_pocket_vanish
            ):
                item_lbl = st.last_item_class or "object"
                if corroborated_bag_concealment:
                    ev_summary = (
                        f"{label} showed sequential {item_lbl} proximity ({st.near_product_frames} frame(s)) "
                        f"and bag overlap/proximity ({st.near_bag_frames} frame(s))."
                    )
                else:
                    ev_summary = (
                        f"{label} brought {item_lbl} into torso/pocket zone before it left view "
                        f"across {st.item_disappeared_frames} frames"
                        + (" (pose wrist-hip proximity observed)." if st.wrist_pocket_frames >= 1 else ".")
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
                        evidence_objects=tuple(sorted(st.involved_objects)),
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
                        evidence_objects=tuple(sorted(st.involved_objects)),
                    )
                )
            else:
                # Normal walking trajectory, or genuine contiguous dwell inside a configured zone
                disp = 0.0
                if len(st.positions) >= 2:
                    _, x0, y0 = st.positions[0]
                    _, x1, y1 = st.positions[-1]
                    disp = round(math.hypot(x1 - x0, y1 - y0), 1)
                best_zone_key: str | None = None
                best_zone_win: tuple[float, float, int] | None = None
                for zk, win in st.best_zone_dwell.items():
                    dur = win[1] - win[0]
                    if dur >= 4.0 and win[2] >= 2 and (
                        best_zone_win is None or dur > (best_zone_win[1] - best_zone_win[0])
                    ):
                        best_zone_key = zk
                        best_zone_win = win

                if best_zone_key is not None and best_zone_win is not None:
                    z_start, z_end, z_frames = best_zone_win
                    z_dwell_sec = round(max(0.0, z_end - z_start), 1)
                    activities.append(
                        ObservableActivityOutput(
                            activity_label="ZONE_DWELL",
                            track_label=label,
                            zone_key=best_zone_key,
                            start_sec=z_start,
                            end_sec=z_end,
                            state="DWELLING",
                            is_normal=True,
                            is_experimental=False,
                            confidence=None,
                            evidence_summary=(
                                f"{label} remained inside zone '{best_zone_key}' for {z_dwell_sec}s "
                                f"across {z_frames} sampled frame(s)."
                            ),
                            uncertainty_notes="Zone polygon dwell observed; flagged only if covered by an active monitoring rule.",
                            supporting_stages=tuple(st.stages),
                        )
                    )
                else:
                    track_sec = round(max(0.0, st.last_sec - st.first_sec), 1)
                    activities.append(
                        ObservableActivityOutput(
                            activity_label="WALKING",
                            track_label=label,
                            zone_key=st.zones_visited[0] if st.zones_visited else None,
                            start_sec=st.first_sec,
                            end_sec=st.last_sec,
                            state="NORMAL_ACTIVITY",
                            is_normal=True,
                            is_experimental=False,
                            confidence=None,
                            evidence_summary=(
                                f"{label} tracked for {track_sec}s across {len(st.positions)} frame(s) (net displacement {disp} px)."
                            ),
                            uncertainty_notes="Routine movement observed; flagged only if covered by an active monitoring rule.",
                            supporting_stages=tuple(st.stages),
                        )
                    )

        # 4. Unattended object check (scale-invariant clusters)
        for cl in self._unattended_clusters:
            if cl.streak >= self.min_unattended_frames:
                activities.append(
                    ObservableActivityOutput(
                        activity_label="LEAVING_OBJECT",
                        track_label=None,
                        zone_key=None,
                        start_sec=cl.first_sec,
                        end_sec=cl.last_sec,
                        state="UNATTENDED_CANDIDATE",
                        is_normal=False,
                        is_experimental=False,
                        confidence=None,
                        evidence_summary=(
                            f"{cl.class_name} remained stationary without an adjacent person across {cl.streak} sampled frames."
                        ),
                        uncertainty_notes="Verify whether object belongs to staff or an active nearby customer.",
                        supporting_stages=("OBJECT_STATIONARY_NO_PERSON",),
                        evidence_objects=(cl.class_name,),
                    )
                )

        # 5. Append clip-level VideoMAE predictions when available (kept explicitly labelled)
        for p in preds:
            act_label = str(p["action_label"]).upper()
            is_unprompted_anomaly = act_label in {
                "FALLING",
                "PHYSICAL_ALTERCATION",
                "MOVING_ITEM_TOWARDS_BAG",
            }
            activities.append(
                ObservableActivityOutput(
                    activity_label=act_label,
                    track_label=None,
                    zone_key=None,
                    start_sec=0.0,
                    end_sec=0.0,
                    state="ACTION_MODEL_CLIP",
                    is_normal=not is_unprompted_anomaly,
                    is_experimental=bool(p.get("is_experimental", True)),
                    confidence=float(p["confidence"]),
                    evidence_summary=f"Clip action prediction '{act_label}' (raw: {p['raw_label']}).",
                    uncertainty_notes=str(p.get("note", "")),
                    supporting_stages=("VIDEOMAE_CLIP_CLASSIFIER",),
                )
            )

        return activities

    def _detect_jump_arc(
        self, st: _TrackTemporalState
    ) -> tuple[float, float, float] | None:
        """Detect an upward-then-downward bounding-box leap consistent with jumping."""
        n = min(len(st.positions), len(st.y_tops), len(st.heights))
        if n < 3:
            return None
        sorted_h = sorted(st.heights[:n])
        med_h = sorted_h[len(sorted_h) // 2]
        thresh = max(0.08 * med_h, 0.03 * self.frame_height)

        for peak in range(1, n - 1):
            t_p, _, cy_p = st.positions[peak]
            _, top_p = st.y_tops[peak]
            for i in range(peak - 1, -1, -1):
                t_i, _, cy_i = st.positions[i]
                _, top_i = st.y_tops[i]
                if t_p - t_i > 1.5:
                    break
                rise_cy = cy_i - cy_p
                rise_top = top_i - top_p
                if rise_cy < thresh or rise_top < thresh:
                    continue
                for j in range(peak + 1, n):
                    t_j, _, cy_j = st.positions[j]
                    _, top_j = st.y_tops[j]
                    if t_j - t_i > 2.5:
                        break
                    drop_cy = cy_j - cy_p
                    drop_top = top_j - top_p
                    if drop_cy >= thresh and drop_top >= thresh:
                        return (t_i, t_j, float(min(rise_cy, drop_cy)))
        return None
