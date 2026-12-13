"""Reproducible VideoMAE fine-tuning script with validation loop & best-checkpoint selection."""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import VideoMAEForVideoClassification

try:
    from transformers import VideoMAEImageProcessorPil as ProcessorCls
except ImportError:
    from transformers import VideoMAEImageProcessor as ProcessorCls


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_clip_frames(clip_path: str, num_frames: int) -> list[Image.Image]:
    cap = cv2.VideoCapture(clip_path)
    frames: list[Image.Image] = []
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise RuntimeError(f"Unreadable clip: {clip_path}")
        indices = np.linspace(0, total - 1, num=num_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ret, bgr = cap.read()
            if ret and bgr is not None:
                frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    while len(frames) < num_frames and frames:
        frames.append(frames[-1])
    return frames[:num_frames]


class ActionClipDataset(Dataset):
    """Dataset yielding sampled VideoMAE tensors and integer labels."""

    def __init__(
        self, records: list[dict], label2id: dict[str, int], processor: Any, num_frames: int
    ) -> None:
        self.records = records
        self.label2id = label2id
        self.processor = processor
        self.num_frames = num_frames

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        frames = sample_clip_frames(rec["clip_path"], self.num_frames)
        inputs = self.processor(frames, return_tensors="pt")
        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": torch.tensor(self.label2id[rec["label"]], dtype=torch.long),
        }


def evaluate_split(
    model: torch.nn.Module, val_loader: DataLoader, device: str
) -> tuple[float, float]:
    """Compute average validation cross-entropy loss and top-1 accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(device)
            targets = batch["labels"].to(device)
            out = model(pixel_values=pixel_values, labels=targets)
            total_loss += float(out.loss.item()) * int(targets.size(0))
            preds = torch.argmax(out.logits, dim=-1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def _save_checkpoint(
    model: Any,
    processor: Any,
    out_dir: Path,
    cfg: dict,
    labels: list[str],
    metrics_payload: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    (out_dir / "sentinelsight_meta.json").write_text(
        json.dumps(
            {
                "label_schema": "sentinelsight_custom",
                "experiment_name": cfg["experiment_name"],
                "labels": labels,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "training_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )


def train(config_path: Path, dataset_dir: Path) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))

    train_items = json.loads((dataset_dir / "train.json").read_text(encoding="utf-8"))
    val_items = json.loads((dataset_dir / "val.json").read_text(encoding="utf-8"))
    if not train_items:
        raise RuntimeError("No training clips found in train.json.")

    labels = sorted({item["label"] for item in train_items})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    if val_items:
        unseen_val_labels = sorted({item["label"] for item in val_items} - set(label2id))
        if unseen_val_labels:
            raise RuntimeError(
                f"Validation split contains unseen labels absent from train.json: {unseen_val_labels}"
            )

    hub_kwargs: dict[str, Any] = {"trust_remote_code": False}
    if cfg.get("model_revision"):
        hub_kwargs["revision"] = str(cfg["model_revision"]).strip()

    processor = ProcessorCls.from_pretrained(cfg["base_model_id"], **hub_kwargs)
    model = VideoMAEForVideoClassification.from_pretrained(
        cfg["base_model_id"],
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
        **hub_kwargs,
    )

    device = cfg.get("device", "cpu")
    model.to(device)

    batch_size = int(cfg["batch_size"])
    num_frames = int(cfg["num_frames"])
    train_ds = ActionClipDataset(train_items, label2id, processor, num_frames)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = (
        DataLoader(
            ActionClipDataset(val_items, label2id, processor, num_frames),
            batch_size=batch_size,
            shuffle=False,
        )
        if val_items
        else None
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    out_dir = Path(cfg["output_dir"])
    epochs = int(cfg["epochs"])
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    history: list[dict[str, float | int | None]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            pixel_values = batch["pixel_values"].to(device)
            targets = batch["labels"].to(device)
            out = model(pixel_values=pixel_values, labels=targets)
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())
        avg_train_loss = total_loss / max(len(train_loader), 1)

        val_loss: float | None = None
        val_acc: float | None = None
        if val_loader is not None:
            val_loss, val_acc = evaluate_split(model, val_loader, device)
            print(
                f"Epoch {epoch}/{epochs} - train_loss: {avg_train_loss:.4f} "
                f"- val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}"
            )
        else:
            print(f"Epoch {epoch}/{epochs} - train_loss: {avg_train_loss:.4f}")

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(val_loss, 6) if val_loss is not None else None,
                "val_accuracy": round(val_acc, 4) if val_acc is not None else None,
            }
        )

        is_best = (
            val_loss < best_val_loss
            if val_loss is not None
            else (epoch == epochs)
        )
        if is_best:
            if val_loss is not None:
                best_val_loss = val_loss
                best_val_acc = val_acc or 0.0
            best_epoch = epoch
            _save_checkpoint(
                model,
                processor,
                out_dir,
                cfg,
                labels,
                {
                    "experiment_name": cfg["experiment_name"],
                    "seed": int(cfg["seed"]),
                    "best_epoch": best_epoch,
                    "best_val_loss": (
                        round(best_val_loss, 6) if val_loader is not None else None
                    ),
                    "best_val_accuracy": (
                        round(best_val_acc, 4) if val_loader is not None else None
                    ),
                    "history": history,
                },
            )

    if val_loader is not None and (out_dir / "training_metrics.json").exists():
        # Update metrics history through final epoch while preserving saved best weights
        meta = json.loads((out_dir / "training_metrics.json").read_text(encoding="utf-8"))
        meta["history"] = history
        (out_dir / "training_metrics.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
    print(f"Saved best checkpoint (epoch {best_epoch}) to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune VideoMAE on store action clips.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()
    train(args.config, args.dataset_dir)


if __name__ == "__main__":
    main()
