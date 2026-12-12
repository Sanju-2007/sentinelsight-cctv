# SentinelSight — AI-Powered Intelligent CCTV Surveillance Platform

A modular, privacy-first intelligent CCTV monitoring, temporal incident-detection, and human-review platform built with FastAPI, PostgreSQL, React, TypeScript, and pluggable AI inference providers.

> **Current Implementation Status: Prototype phases 1–9 implemented; production readiness and detection coverage are not established.**
> - **Phase 1**: Project layout, PostgreSQL 15-table schema + Alembic migrations, FastAPI core API, Docker Compose, and White/Blue/Black dashboard.
> - **Phase 2**: MP4/MOV/AVI/MKV/WEBM uploads, OpenCV decoding & frame extraction, bounded-queue ingestion workers, RTSP reconnection, MJPEG live streaming, and integrated Live Monitor UI.
> - **Phase 3**: Pluggable `ObjectDetectorProvider` interface + `RTDetrV2Detector` (`PekingU/rtdetr_v2_r18vd`, Apache-2.0), custom class mapping (`ai/detection/class_mapping.json`), PostgreSQL `detections` & `model_registry` persistence, and bounding-box visualization.
> - **Phase 4**: Pluggable `ObjectTrackerProvider` + `ByteTrackProvider` (Kalman filter + 2-stage association, MIT), camera-local anonymous IDs (`Person #101+`), occlusion recovery, trajectory overlays, and ID-switch evaluation (`ai/tracking/evaluation.py`).
> - **Phase 5**: Optional `RTMPoseOnnxProvider` + experimental `VideoMAEActionProvider`, camera ROI zone CRUD, `TemporalActivityStateMachine` (`ai/event_detection/state_machine.py`), and CVAT dataset/training/evaluation scripts (`training/`).
> - **Phase 6**: Temporal event engine (`event_engine.py`), deduplication, face-blurred snapshots, H.264 MP4 evidence clips, retention purge, WebSocket alerts, and human review/dismissal workflow.
> - **Phase 7**: Pluggable OpenAI-compatible LLM (`Qwen3`) + offline deterministic fallback parser, strict Pydantic rule/search validation, explicit admin approval workflow, and parameterized PostgreSQL incident search.
> - **Phase 8**: PBKDF2 + HS256 JWT authentication & RBAC enforcement (`admin`, `reviewer`, `operator`, `viewer`), notification drawer, threshold/retention settings API & UI, and complete 7-page dashboard.
> - **Phase 9**: Detector + tracker benchmarking (`ai/evaluation/benchmark.py`, `/api/v1/models/benchmark`), full Pytest suite, Vitest suite, and Playwright end-to-end browser verification.

## Core Design Principles

- **Never conclude criminal guilt automatically**: Events use calibrated candidate labels such as `possible_item_concealment` or `restricted_zone_entry` and always require authorized human review.
- **Privacy by design**: Temporary camera-local anonymous tracking IDs (`Person #101`), no facial recognition or biometric databases, masked RTSP credentials, and full audit logging.
- **Modular & replaceable AI**: Pluggable interfaces for object detectors, trackers, pose estimators, action recognition models, and LLM/VLM providers.
- **Honest system reporting**: Unavailable hardware (e.g., CUDA GPU) or unconfigured AI models are reported explicitly rather than simulated.

## Repository Structure

```text
├── backend/       # FastAPI application, SQLAlchemy models, Alembic migrations, tests
├── frontend/      # React + TypeScript + Vite + Tailwind CSS dashboard (White/Blue/Black)
├── ai/            # Pluggable AI modules (detection, tracking, pose, action, event engine)
├── training/      # Dataset guidelines, configs, scripts, checkpoints (weights gitignored)
├── storage/       # Local dev storage for snapshots, clips, and uploaded videos
├── deployment/    # Dockerfiles and deployment configurations
├── docs/          # Architecture, setup, API, model selection, and privacy docs
└── docker-compose.yml
```

## Quick Start (Local Development)

See [docs/setup.md](docs/setup.md) for detailed instructions.

See [docs/smart_rules.md](docs/smart_rules.md) for the currently supported
Smart Rule events and the limits of natural-language rule drafting.

1. Copy `.env.example` to `.env` and verify PostgreSQL connection settings.
2. Backend:
   ```bash
   cd backend
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   alembic upgrade head
   uvicorn app.main:app --reload --port 8000
   ```
3. Frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
4. Open `http://localhost:5173` in your browser.
