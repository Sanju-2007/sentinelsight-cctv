"""Evaluate an action recognition checkpoint on labeled test clips (normal vs unusual)."""

import argparse
import json
from pathlib import Path


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    normal_classes: set[str] | None = None,
) -> dict:
    """Compute per-class precision/recall/F1 and normal-activity false-alert rate."""
    labels = sorted(set(y_true) | set(y_pred))
    per_class: dict[str, dict[str, float | int]] = {}
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        prec = round(tp / max(tp + fp, 1), 4)
        rec = round(tp / max(tp + fn, 1), 4)
        f1 = round((2 * prec * rec) / max(prec + rec, 1e-8), 4) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": sum(1 for t in y_true if t == lbl),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    normal_set = normal_classes or {
        "WALKING",
        "PICKING_UP_ITEM",
        "PUTTING_ITEM_BACK",
        "SHELF_INTERACTION",
    }
    normal_total = sum(1 for t in y_true if t in normal_set)
    normal_false_unusual = sum(
        1 for t, p in zip(y_true, y_pred) if t in normal_set and p not in normal_set
    )

    return {
        "samples_evaluated": len(y_true),
        "accuracy": round(correct / max(len(y_true), 1), 4),
        "normal_samples": normal_total,
        "normal_false_unusual_count": normal_false_unusual,
        "normal_false_unusual_rate": round(
            normal_false_unusual / max(normal_total, 1), 4
        ),
        "per_class": per_class,
    }


def evaluate_checkpoint(checkpoint_dir: Path, manifest_path: Path, report_out: Path) -> dict:
    """Run inference over a prepared test manifest using a saved VideoMAE checkpoint."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import VideoMAEForVideoClassification

    try:
        from transformers import VideoMAEImageProcessorPil as ProcessorCls
    except ImportError:
        from transformers import VideoMAEImageProcessor as ProcessorCls

    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    processor = ProcessorCls.from_pretrained(checkpoint_dir, trust_remote_code=False)
    model = VideoMAEForVideoClassification.from_pretrained(
        checkpoint_dir, trust_remote_code=False
    )
    model.eval()
    num_frames = getattr(model.config, "num_frames", 16)

    y_true: list[str] = []
    y_pred: list[str] = []

    for rec in items:
        cap = cv2.VideoCapture(rec["clip_path"])
        frames: list[Image.Image] = []
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            indices = np.linspace(0, max(total - 1, 0), num=num_frames, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
                ret, bgr = cap.read()
                if ret and bgr is not None:
                    frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        finally:
            cap.release()
        if not frames:
            continue
        while len(frames) < num_frames:
            frames.append(frames[-1])

        inputs = processor(frames[:num_frames], return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
            pred_id = int(torch.argmax(logits, dim=-1).item())
        y_true.append(rec["label"])
        y_pred.append(str(model.config.id2label[pred_id]))

    report = compute_classification_metrics(y_true, y_pred)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate action classifier on test clips.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_checkpoint(args.checkpoint, args.manifest, args.report_out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
