# SentinelSight — AI-Powered Intelligent CCTV Surveillance Platform

SentinelSight is a modular, privacy-first CCTV surveillance, temporal incident-detection, and human-review platform built with **FastAPI**, **PostgreSQL**, **React**, **TypeScript**, and pluggable computer-vision models.

It monitors uploaded surveillance recordings and authorized IP camera streams, tracks individuals using temporary camera-local anonymous IDs (`Person #101+`), evaluates spatial zones and temporal activity rules, captures visual evidence (face-blurred snapshots, H.264 clips, and optional detection-only portrait crops), and routes candidate alerts to human reviewers.

> **Important Operational Notice:** SentinelSight is a decision-support prototype and does not automatically establish theft, non-payment, or criminal intent. Every flagged event is presented as an unconfirmed candidate requiring authorized human review.

---

## Key Capabilities

- **Video Ingestion & Camera Management**: Supports MP4/MOV/AVI/MKV/WEBM video uploads, OpenCV frame extraction, encrypted RTSP credential storage, URL/SSRF validation, bounded-queue RTSP workers with automatic reconnection, and browser-ready MJPEG streaming.
- **Pluggable AI Detection & Anonymous Tracking**: Runs **RT-DETRv2** (`PekingU/rtdetr_v2_r18vd`, Apache-2.0) for people and objects alongside **ByteTrack** Kalman tracking with camera-local anonymous IDs and trajectory overlays—without facial recognition or biometric databases.
- **Temporal Event Engine & Visual Evidence**: Evaluates polygon camera zones, object-proximity cues, dwell durations, optional **RTMPose** keypoints, and optional **VideoMAE** action scores to emit deduplicated candidate alerts with face-blurred thumbnails, pre/post MP4 clips, and detection-only **InsightFace SCRFD** person face crops.
- **Natural-Language Smart Rules & Incident Search**: Converts plain-English monitoring requests and search queries into strict Pydantic-validated rules and parameterized PostgreSQL queries via a configurable LLM (`OpenAI`-compatible / `Qwen3`) or offline deterministic parser, requiring administrator approval before activation.
- **Security, RBAC & Auditability**: PBKDF2 password hashing, HS256 JWT authentication with JTI revocation and brute-force rate limiting, role-based access control (`admin`, `reviewer`, `operator`, `viewer`), configurable retention cleanup, MinIO/S3 or local object storage, and an immutable Security Audit Trail.

---

## Technology Stack

| Layer | Technologies & Models |
| :--- | :--- |
| **Backend API & DB** | Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2 (async), Alembic, PostgreSQL 16, Redis (optional) |
| **Object Storage** | Local filesystem (default) or MinIO / S3 (`boto3`) with HTTP Range streaming |
| **Frontend Dashboard** | React 19, TypeScript, Vite, Tailwind CSS v4, Lucide Icons |
| **Video & Vision** | OpenCV, FFmpeg, PyTorch, Hugging Face Transformers, ONNX Runtime (CPU / CUDA / CoreML) |
| **AI Models** | **RT-DETRv2** (object detection), **ByteTrack** (tracking), **InsightFace SCRFD-10GF** (detection-only face crop), **RTMPose ONNX** (optional pose), **VideoMAE** (optional experimental action model) |
| **Deployment & QA** | Docker, Docker Compose, Nginx, Pytest, Vitest, React Testing Library, Playwright |

---

## Prerequisites

- **Python 3.11+**
- **Node.js 20+** and **npm 10+**
- **PostgreSQL 16** running on port `5432`
- **FFmpeg** installed on `PATH`
- *(Optional)* **Docker Desktop / Docker Compose** for containerized deployment

---

## Setup Instructions

### Option A: Local Development Setup

#### 1. Configure Environment Variables

```bash
cp .env.example .env
```

Review `.env` and update values for your machine:

- `DATABASE_URL`, `DATABASE_SYNC_URL`, `TEST_DATABASE_URL`: PostgreSQL connection strings matching your local Postgres user/password.
- `SECRET_KEY`: Set a unique random key (`openssl rand -hex 32`) outside development.
- `AUTH_REQUIRED`: Set `true` to enforce sign-in and RBAC across all dashboard routes and APIs (`false` enables passwordless local dev mode).
- `COMPUTE_DEVICE`: `cpu`, `cuda`, `mps`, or `auto`.
- `STORAGE_BACKEND`: `local` (default) or `minio` (`MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`).
- `ALLOW_NON_COMMERCIAL_MODELS`: Required (`true`) if loading default non-commercial research weights (InsightFace `buffalo_l`, Kinetics VideoMAE) in `staging`/`production`, or provide custom commercial weights via `FACE_DETECTOR_MODEL_PATH` / fine-tuned checkpoints.
- `LLM_PROVIDER`: `none` (uses offline deterministic parser) or `openai_compatible` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL_NAME`).

#### 2. Create PostgreSQL Databases

```bash
createdb -h 127.0.0.1 -p 5432 cctv_surveillance
createdb -h 127.0.0.1 -p 5432 cctv_surveillance_test
```

#### 3. Install Backend Dependencies & Run Migrations

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
cd ..
```

#### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

#### 5. Start the Platform

**Quick launcher (starts Postgres migration + FastAPI + Vite):**
```bash
./start.sh
```

**Or run backend and frontend in separate terminals:**
```bash
# Terminal 1 — Backend (http://127.0.0.1:8000)
cd backend
./.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — Frontend (http://127.0.0.1:5173)
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

### Option B: Docker Compose Setup

Start PostgreSQL 16, Redis, MinIO, the FastAPI backend (with `alembic upgrade head`), and the production Nginx/React frontend:

```bash
docker compose up --build
```

Services exposed locally:
- **Dashboard**: `http://localhost:5173`
- **Backend API & OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/api/v1/health`
- **MinIO Console**: `http://localhost:9001` (when using `STORAGE_BACKEND=minio`)

---

## How to Use SentinelSight

Open `http://127.0.0.1:5173` (or `http://localhost:5173`) in your browser.

### 1. Sign In (When `AUTH_REQUIRED=true`)
- On first launch with an empty user table, click **Sign In** and create the initial **Administrator** account.
- Additional `operator`, `reviewer`, or `viewer` accounts can be provisioned by an admin via `POST /api/v1/auth/users` (or managed via `PATCH /api/v1/auth/users/{user_id}`).

### 2. Initialize AI Models & Configure Settings (**Settings**)
1. Navigate to **Settings**.
2. Click **Enable Detection** to load the RT-DETRv2 object detector (unless `DETECTOR_AUTO_LOAD=true` in `.env`).
3. Optionally click **Enable Face Capture** to load **InsightFace SCRFD** so every raised alert captures the detected face of the person associated with the alert, or **Enable** for the optional VideoMAE action classifier.
4. Adjust **Detection Sensitivity**, **Playback Tracking FPS**, **Alert Cooldown**, **Keep Clips For (days)**, and **Blur Faces** thumbnails, then click **Save**.
5. Run **Run Speed Check** to benchmark detector/tracker FPS on your hardware if desired.

### 3. Define & Approve Monitoring Rules (**Smart Rules**)
Set your monitoring rules right after initial settings are ready:

1. Navigate to **Smart Rules**.
2. Describe what you want flagged in ordinary language (examples):
   - *"Alert me if someone takes an object and puts it in their pocket."*
   - *"Alert me when a bag or box is left unattended."*
   - *"Alert me if someone enters the restricted storage room after 10 PM."*
   - *"Alert me if there is something suspicious."*
3. Click **Preview Rule** to inspect the schema-validated rule, schedule, target class, and validation notes. Rules remain disabled drafts until an administrator clicks **Approve & Turn On Rule**.
   - *Tip:* If a rule references a specific camera (`Camera #1`, `CAM-AISLE-01`) or ROI zone (`restricted_storage`), register that camera and zone first or add them in Step 4A before drafting camera-specific rules.

> See [docs/smart_rules.md](docs/smart_rules.md) for supported event types and parser scope.

### 4. Configure Live CCTV Cameras OR Upload Offline Video

Once your settings and active Smart Rules are ready, choose how to feed video into SentinelSight:

#### Option A: Configure & Monitor Live CCTV Streams (RTSP / IP Cameras)
1. **Register a Live Camera (**Cameras**)**
   - Click **Register Camera** and fill in **Camera Code** (e.g. `CAM-AISLE-01`), **Camera Name**, **Physical Location**, and **Target Inference FPS** (`1`–`30`).
   - Set **Source Type** to **Authorized RTSP Stream** (`rtsp`)—or **Local Staging File** (`file`) for a staged video inside `STORAGE_ROOT`.
   - Enter **Stream URL** (e.g. `rtsp://operator:password@192.168.1.50:554/stream1`). Credentials are encrypted at rest (`SECRET_KEY`) and redacted in responses/logs.
   - Click **Save Camera**, then click **Test** on the camera row to verify resolution, FPS, and connectivity (`connected`).
   - Click **Zones** on the camera row to draw/save polygon regions (`restricted_area`, `shelf`, `checkout`, `entrance`).
2. **Start Live Ingestion & Watch Real-Time Tracking (**Watch & Track** → **Live Cameras**)**
   - Open **Watch & Track** and select **Live Cameras**.
   - Pick **Single** or **Grid** view, select your camera, and click **Start Live Feed** to start the bounded-queue RTSP worker (with live object detection, ByteTrack tracking, automatic reconnection, and browser MJPEG streaming).
   - Click **Stop** to halt live ingestion when finished.

#### Option B: Upload & Analyze Offline Recorded Video
1. *(Optional)* **Link a Camera & Zones**: In **Cameras**, register a **Recorded MP4 Upload** (`upload`) camera and configure polygon **Zones** if evaluating spatial zone rules on recorded footage.
2. **Upload Video (**Watch & Track** → **Uploaded Videos**)**
   - Open **Watch & Track** -> **Uploaded Videos**.
   - Select your `.mp4`, `.mov`, `.avi`, `.mkv`, or `.webm` file under **Upload a CCTV Video (MP4, MOV, AVI)**, optionally select a **Camera Location (Optional)**, and click **Upload & Track Live**.
3. **Watch Tracking or Replay & Trigger Alert Evaluation**
   - **Live Tracking**: Plays frames through detection + ByteTrack (`Play Live Tracking`, `Stop`, `Restart`), displaying bounding boxes, temporary anonymous IDs (`Person #101+`), trajectories, and live movement/alert updates. On completion of a pass, tracks and candidate incidents are automatically persisted.
   - **Video Replay**: Plays the original recording with HTTP Range seeking and sampled annotated timeline frames.
   - Click **Check for Alerts** at any time to evaluate sampled frames immediately against the temporal state machine and active Smart Rules.

### 5. Review Alerts, Face Captures & Evidence Clips (**Alerts**)
1. Navigate to **Alerts** (or click a live WebSocket notification toast when an alert arrives).
2. Filter by **Event Category**, **Review Status**, **Camera**, or **From / To Date & Time**, and page through results.
3. Inspect the face-blurred **Evidence Snapshot**, **Associated Evidence Clip**, AI observations, confidence breakdown, and uncertainty notes.
4. Click **Reveal Face Capture** (available to `admin`, `reviewer`, and `operator` roles; audit-logged) to view the cropped face of the tracked person associated with the alert.
5. Add **Reviewer Notes** and choose **Mark Reviewed**, **Needs Investigation**, **Escalate**, or **Dismiss False Alert**.
6. You can also search past alerts anytime from **Smart Rules** → **Search Past Alerts** (e.g., *"Show all possible concealment events today"*).

---

## Additional Features

- **Alert Person Face Capture (InsightFace SCRFD-10GF, Detection-Only)**: Whenever an alert is generated for a tracked person, SentinelSight captures a portrait crop of that person's face (`person_face`) using **InsightFace SCRFD** (with automatic upper-head fallback if no clear face is detected). Hidden behind **Reveal Face Capture** for authorized reviewers/operators/admins, with full audit logging and zero face recognition or biometric databases.
- **Privacy-First Face-Blurred Snapshots**: Overview evidence thumbnails automatically blur detected faces by default (`Blur Faces` toggle in **Settings**).
- **Live WebSocket Alert Push**: Newly committed incidents trigger instant browser toast alerts and unread counter updates without manual refresh.
- **Natural-Language Incident Search**: Query past events using plain English via **Smart Rules → Search Past Alerts**, compiled safely into parameterized PostgreSQL queries.
- **Pre/Post-Event H.264 Evidence Clips & Automated Retention Cleanup**: Slices contextual `.mp4` video clips around flagged windows with configurable expiration (`Keep Clips For (days)`) and one-click purge (**Clean Up Expired Clips**).
- **MinIO / S3 or Local Storage with HTTP Range Streaming**: Supports both local development disk and S3-compatible MinIO buckets with byte-range seeking for browser playback.
- **Immutable Security Audit Trail & Pipeline Benchmarking**: Inspect every login, camera update, rule change, and evidence/face access in **Settings → Security Audit Trail**, and measure end-to-end FPS via **Run Speed Check**.

---

## Running Tests & Quality Checks

### Backend (`pytest`, `ruff`, `mypy`)
```bash
# Full integration & unit test suite (requires cctv_surveillance_test PostgreSQL DB)
backend/.venv/bin/pytest backend/tests -q

# Linting & static type checks
backend/.venv/bin/ruff check backend/app backend/tests ai/ training/
backend/.venv/bin/mypy --ignore-missing-imports backend/app
```

### Frontend (`vitest`, `tsc`, `eslint`, `vite build`, `playwright`)
```bash
cd frontend
npm run typecheck
npm run lint
npm test
npm run build

# End-to-end browser tests (requires backend on :8000 and frontend on :5173)
npm run test:e2e
```

---

## Model Training & Evaluation

Custom activity datasets and reproducible VideoMAE fine-tuning scripts live in [training/](training):

1. Annotate authorized/consented clips in CVAT format following [docs/dataset_guide.md](docs/dataset_guide.md).
2. Validate manifests and generate train/val/test splits: `training/scripts/prepare_dataset.py`.
3. Fine-tune with per-epoch validation loss/accuracy and best-checkpoint selection: `training/scripts/train_action_classifier.py`.
4. Evaluate false-alert rate on normal vs. unusual clips: `training/scripts/evaluate_action_model.py`.

---

## Privacy, Licensing & Limitations

- **No Biometric Identification**: Face detection (`SCRFD-10GF`) extracts portrait crops solely for audit-logged human review; no recognition embeddings or face databases are generated or stored.
- **Weight Licenses**: `RT-DETRv2` (`PekingU/rtdetr_v2_r18vd`) and `ByteTrack` use permissive licenses (Apache-2.0 / MIT). Default pretrained `InsightFace buffalo_l` (`det_10g.onnx`) and `VideoMAE Kinetics` checkpoints carry non-commercial research weight licenses and are blocked in `staging`/`production` unless replaced with custom commercial weights or explicitly permitted via `ALLOW_NON_COMMERCIAL_MODELS=true`.
- **Legal Review**: Review [docs/privacy_security.md](docs/privacy_security.md) (including India DPDP Act considerations) and consult qualified legal counsel before operational deployment.

---

## Project Structure & Documentation

```text
├── backend/       # FastAPI application, SQLAlchemy models, Alembic migrations, pytest suite
├── frontend/      # React + TypeScript + Vite + Tailwind CSS dashboard and tests
├── ai/            # Object class mappings, tracking evaluation, temporal state machine, benchmarks
├── training/      # Dataset schema, annotation docs, training/validation/evaluation scripts
├── deployment/    # Backend & frontend Dockerfiles, Nginx reverse-proxy configuration
├── docs/          # Detailed technical documentation
├── storage/       # Local storage for uploads, snapshots, face crops, and MP4 clips
├── docker-compose.yml
├── start.sh
└── .env.example
```

Further reading:
- [docs/architecture.md](docs/architecture.md) — Service layout, inference pipeline, and data flows
- [docs/api.md](docs/api.md) — REST & WebSocket API reference
- [docs/setup.md](docs/setup.md) — Environment and PostgreSQL setup details
- [docs/smart_rules.md](docs/smart_rules.md) — Supported Smart Rule capabilities and limits
- [docs/model_selection.md](docs/model_selection.md) — Model choices, trade-offs, and licenses
- [docs/dataset_guide.md](docs/dataset_guide.md) — Dataset organization and CVAT annotation guide
- [docs/privacy_security.md](docs/privacy_security.md) — Privacy controls, RBAC, and deployment checklist
