# SentinelSight Training & Evaluation Infrastructure

> **Important Honesty Note:** No real CCTV recordings or store-specific datasets are included in this repository. Generic pretrained models (e.g., Kinetics-400 VideoMAE) are marked `is_experimental: true` in the backend until fine-tuned and evaluated on representative, authorized, consented, or staged footage.

## 1. Collecting & Annotating Footage (CVAT)

1. Record **only authorized, consented, or staged footage** covering normal shopping/warehouse activities (`WALKING`, `PICKING_UP_ITEM`, `PUTTING_ITEM_BACK`, `SHELF_INTERACTION`) alongside unusual events (`MOVING_ITEM_TOWARDS_BAG`, `ENTERING_RESTRICTED_ZONE`, `LEAVING_OBJECT`, `FALLING`, `PHYSICAL_ALTERCATION`).
2. Maintain at least a **3:1 ratio of normal-to-unusual clips** to measure and reduce false alerts per camera-hour.
3. Annotate bounding boxes and temporal action segments in **CVAT** using the canonical classes in [dataset_schema.json](configs/dataset_schema.json). Never label a clip as "theft" — annotate observable physical actions only.
4. Export temporal clip metadata as a JSON/CSV manifest with columns: `clip_path`, `label`, `split` (`train`/`val`/`test`), `consent_verified` (`true`).

## 2. Dataset Validation & Split Preparation

```bash
cd /Users/sanju/Desktop/CCTV
backend/.venv/bin/python training/scripts/prepare_dataset.py \
  --manifest training/annotations/manifest.csv \
  --output-dir training/datasets/prepared
```

## 3. Fine-Tuning VideoMAE

```bash
backend/.venv/bin/python training/scripts/train_action_classifier.py \
  --config training/configs/videomae_experiment.json \
  --dataset-dir training/datasets/prepared
```

## 4. Evaluation & False-Alert Reporting

```bash
backend/.venv/bin/python training/scripts/evaluate_action_model.py \
  --checkpoint training/checkpoints/videomae_store_v1 \
  --manifest training/datasets/prepared/test.json \
  --report-out training/checkpoints/videomae_store_v1/eval_report.json
```
