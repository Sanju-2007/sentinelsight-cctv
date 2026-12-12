# System Architecture

## 1. High-Level Pipeline

```text
CAMERA INPUT (Authorized RTSP / Recorded MP4 Upload)
    │
    ▼
VIDEO INGESTION SERVICE (Reconnection, Metadata, Timestamp Sync)
    │
    ▼
FRAME PROCESSING SERVICE (Bounded Queue, Sampling Rate, Backpressure)
    │
    ▼
AI INFERENCE SERVICE (Pluggable Providers)
    ├── Object Detection (RT-DETRv2 / YOLO26 / Configurable)
    ├── Person Tracking (ByteTrack, camera-local temporary IDs)
    ├── Pose Estimation (RTMPose via MMPose - optional)
    └── Action Recognition (MMAction2 - experimental until fine-tuned)
    │
    ▼
TEMPORAL EVENT ENGINE (State Machines, Timeouts, Deduplication, Uncertainty)
    │
    ▼
EVIDENCE COLLECTION (Snapshot, Pre/Post Clips, Supporting Observations)
    │
    ▼
INCIDENT MANAGEMENT SERVICE (PostgreSQL Metadata + Object Storage + Audit Logs)
    │
    ▼
FASTAPI BACKEND (REST v1 + WebSockets + Auth/RBAC + NLP Service)
    │
    ▼
REACT DASHBOARD (White / Blue / Black Commercial Surveillance UI)
```

## 2. Architectural Decisions

### Modular Monolith First (No Premature Microservices)
In Phase 1–6, video ingestion, AI providers, the temporal event engine, and the FastAPI API run cleanly separated by Python service interfaces inside `backend/app/services/` and `ai/`, avoiding network serialization overhead between frame processing stages while remaining extractable into independent worker processes (via Redis queues) when scaling to multiple cameras.

### Bounded Frame Queues & Backpressure
Video ingestion never buffers unbounded frames in memory. Frame queues enforce `FRAME_QUEUE_MAX_SIZE` and sample frames to `TARGET_INFERENCE_FPS` while preserving original source timestamps (UTC) for accurate pre/post-event clip slicing.

### Separation of LLM from Real-Time Video Loop
Natural-language rule interpretation and incident search (`nlp_service.py`) are strictly decoupled from frame-by-frame inference. An LLM never executes raw SQL, shell commands, or arbitrary camera operations; it outputs schema-validated JSON rules that require explicit administrator approval before activation. Existing rules execute deterministically even if the LLM provider is offline.

### Relational + Object Storage Split
PostgreSQL stores all structured metadata (cameras, zones, rules, tracks, detections, events, observations, reviews, audit logs) using UUID primary keys and UTC timestamps. Binary media (snapshots, pre/post clips, uploaded MP4s) lives in local storage during development (`./storage/`) or MinIO/S3-compatible object storage in production, referenced by URI in `evidence_assets`.

### Privacy & Neutral Incident Language
- No facial recognition, demographic inference, or permanent customer biometric profiles.
- Tracking IDs are temporary and camera-local (`Person #101`, etc.).
- Events use non-accusatory candidate classifications (`possible_item_concealment`, `restricted_zone_entry`, `unattended_object`) and preserve uncertainty explanations when evidence or POS checkout context is unavailable.

## 3. Phased Delivery Plan

1. **Phase 1 (Implemented):** Foundation — Project layout, PostgreSQL schema + Alembic migrations, FastAPI core + health/system/camera/overview APIs, Docker Compose, white/blue/black React dashboard, and test suites.
2. **Phase 2 (Implemented):** CCTV Ingestion — MP4/MOV/AVI/MKV/WEBM upload, OpenCV decoding, thumbnail & timestamped frame extraction, bounded frame-queue worker, RTSP exponential-backoff reconnection, MJPEG live stream, and integrated Live Monitor UI.
3. **Phase 3 (Implemented):** Object Detection — Pluggable `ObjectDetectorProvider` interface, Apache-2.0 `RTDetrV2Detector` (`PekingU/rtdetr_v2_r18vd`) on CPU/MPS/CUDA, configurable surveillance class mapping, PostgreSQL `detections` & `model_registry` sync, and White/Blue/Black bounding-box overlays.
4. **Phase 4 (Implemented):** Person Tracking — Pluggable `ObjectTrackerProvider` + `ByteTrackProvider` (Kalman motion prediction + 2-stage association), camera-local temporary IDs (`Person #101+`), occlusion recovery, trajectory overlays, and ID-switch evaluation.
5. **Phase 5 (Implemented):** Activity Recognition — `RTMPoseOnnxProvider`, experimental `VideoMAEActionProvider`, camera ROI zone geometry, `TemporalActivityStateMachine` (normal vs. unusual separation), and `training/` dataset + fine-tuning scripts.
6. **Phase 6 (Implemented):** Event & Evidence Management — Temporal rule evaluation, deduplication, face-blurred snapshots, H.264 evidence clips, retention cleanup, WebSocket notifications, and human review workflow.
7. **Phase 7 (Implemented):** NLP Integration — Pluggable Qwen3/OpenAI-compatible LLM + deterministic fallback, schema-validated rule drafting, explicit admin approval, and parameterized PostgreSQL search.
8. **Phase 8 (Implemented):** Complete Dashboard & Security — JWT/PBKDF2 auth + RBAC enforcement (`admin`, `reviewer`, `operator`, `viewer`), notification drawer, threshold/retention settings, and full 7-page UI.
9. **Phase 9 (Implemented):** Testing & Optimization — Detector/tracker benchmark utility (`ai/evaluation/benchmark.py`), Pytest integration suite, Vitest component tests, and Playwright E2E browser suite.
