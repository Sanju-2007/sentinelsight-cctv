"""Reproducible VideoMAE fine-tuning script for authorized store action datasets."""

import argparse
import json
import os
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
import torch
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

    def __init__(self, records: list[dict], label2id: dict[str, int], processor, num_frames: int) -> None:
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


def train(config_path: Path, dataset_dir: Path) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))

    train_items = json.loads((dataset_dir / "train.json").read_text(encoding="utf-8"))
    val_items = json.loads((dataset_dir / "val.json").read_text(encoding="utf-8"))
    if not train_items:
        raise RuntimeError("No training clips found in train.json.")

    labels = sorted({item["label"] for item in train_items + val_items})
    label2id = {lbl: idx for idx, lbl in enumerate(labels)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    processor = ProcessorCls.from_pretrained(cfg["base_model_id"])
    model = VideoMAEForVideoClassification.from_pretrained(
        cfg["base_model_id"],
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )

    device = cfg.get("device", "cpu")
    model.to(device)

    train_ds = ActionClipDataset(train_items, label2id, processor, int(cfg["num_frames"]))
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    model.train()
    for epoch in range(1, int(cfg["epochs"]) + 1):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            pixel_values = batch["pixel_values"].to(device)
            targets = batch["labels"].to(device)
            out = model(pixel_values=pixel_values, labels=targets)
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())
        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}/{cfg['epochs']} - train_loss: {avg_loss:.4f}")

    out_dir = Path(cfg["output_dir"])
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
    print(f"Saved fine-tuned checkpoint to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune VideoMAE on store action clips.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()
    train(args.config, args.dataset_dir)


if __name__ == "__main__":
    main()
