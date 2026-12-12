"""Validate CVAT/clip manifest against dataset_schema.json and emit train/val/test JSON splits."""

import argparse
import csv
import json
from pathlib import Path
import random

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "training" / "configs" / "dataset_schema.json"


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_clip_readable(clip_path: Path) -> tuple[bool, int]:
    """Verify video clip exists and has at least 1 decodable frame."""
    if not clip_path.exists():
        return False, 0
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        cap.release()
        return False, 0
    try:
        ret, _ = cap.read()
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return bool(ret), max(frames, 1 if ret else 0)
    finally:
        cap.release()


def prepare_dataset(
    manifest_path: Path, output_dir: Path, seed: int = 42, verify_video: bool = True
) -> dict:
    """Validate records and write train.json, val.json, test.json, and summary.json."""
    schema = load_schema()
    allowed_labels = set(schema["action_classes"])

    rows: list[dict] = []
    if manifest_path.suffix.lower() == ".json":
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        with manifest_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    valid_records: list[dict] = []
    errors: list[str] = []

    for idx, row in enumerate(rows):
        label = str(row.get("label", "")).strip().upper()
        clip_raw = str(row.get("clip_path", "")).strip()
        consent = str(row.get("consent_verified", "")).strip().lower() in ("true", "1", "yes")
        split = str(row.get("split", "")).strip().lower()

        if label not in allowed_labels:
            errors.append(f"Row {idx}: unsupported label '{label}'.")
            continue
        if not consent:
            errors.append(f"Row {idx}: consent_verified must be true.")
            continue

        clip_path = Path(clip_raw)
        if not clip_path.is_absolute():
            clip_path = REPO_ROOT / clip_path
        if verify_video:
            ok, frame_count = validate_clip_readable(clip_path)
            if not ok:
                errors.append(f"Row {idx}: unreadable clip '{clip_path}'.")
                continue
        else:
            frame_count = int(row.get("frame_count", 0) or 0)

        valid_records.append(
            {
                "clip_path": str(clip_path),
                "label": label,
                "split": split if split in ("train", "val", "test") else "",
                "frame_count": frame_count,
            }
        )

    rng = random.Random(seed)
    unassigned = [r for r in valid_records if not r["split"]]
    rng.shuffle(unassigned)
    n = len(unassigned)
    for i, rec in enumerate(unassigned):
        if i < int(0.7 * n):
            rec["split"] = "train"
        elif i < int(0.85 * n):
            rec["split"] = "val"
        else:
            rec["split"] = "test"

    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        s: [r for r in valid_records if r["split"] == s]
        for s in ("train", "val", "test")
    }
    for split_name, items in splits.items():
        (output_dir / f"{split_name}.json").write_text(
            json.dumps(items, indent=2), encoding="utf-8"
        )

    label_counts: dict[str, int] = {}
    for r in valid_records:
        label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1

    summary = {
        "valid_clips": len(valid_records),
        "rejected_rows": len(errors),
        "errors": errors[:25],
        "split_counts": {k: len(v) for k, v in splits.items()},
        "label_counts": label_counts,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate action dataset splits.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_dataset(args.manifest, args.output_dir, seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
