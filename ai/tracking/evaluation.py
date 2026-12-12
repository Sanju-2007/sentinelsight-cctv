"""Tracking evaluation utilities for ID-switch and continuity metrics (Phase 4)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingEvaluationReport:
    """Quantitative continuity report across a sequence of labeled frames."""

    frames_evaluated: int
    total_gt_instances: int
    matched_instances: int
    id_switches: int
    fragmentation_events: int
    id_switch_rate: float


def evaluate_id_switches(
    gt_tracks_by_frame: list[dict[str, str]],
) -> TrackingEvaluationReport:
    """Count identity switches given frame-ordered mappings of {gt_person_id: predicted_track_label}.

    For each ground-truth person ID, an ID switch is counted whenever the matched
    predicted track label changes from its previously observed non-empty label.
    """
    last_assigned: dict[str, str] = {}
    seen_before: set[str] = set()
    id_switches = 0
    fragmentations = 0
    total_gt = 0
    matched = 0

    for frame_map in gt_tracks_by_frame:
        present_now = set(frame_map.keys())
        for gt_id, pred_label in frame_map.items():
            total_gt += 1
            if not pred_label:
                if gt_id in seen_before:
                    fragmentations += 1
                continue
            matched += 1
            prev = last_assigned.get(gt_id)
            if prev is not None and prev != pred_label:
                id_switches += 1
            last_assigned[gt_id] = pred_label
            seen_before.add(gt_id)

        for gt_id in list(seen_before):
            if gt_id not in present_now:
                # GT person temporarily absent/occluded in this frame
                pass

    rate = round(id_switches / max(matched, 1), 4)
    return TrackingEvaluationReport(
        frames_evaluated=len(gt_tracks_by_frame),
        total_gt_instances=total_gt,
        matched_instances=matched,
        id_switches=id_switches,
        fragmentation_events=fragmentations,
        id_switch_rate=rate,
    )
