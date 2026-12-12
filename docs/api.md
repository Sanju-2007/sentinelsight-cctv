# REST API Reference (Phase 1 & Phase 2)

Base prefix: `/api/v1`

Interactive OpenAPI docs are available at `GET /docs` when the FastAPI server is running.

## System & Health

- `GET /api/v1/health`: Verifies live PostgreSQL connectivity (`SELECT 1`) and storage writability.
- `GET /api/v1/system/status`: Reports host runtime (`python_version`, `compute_device`, `cuda_available`, `ffmpeg_available`, `opencv_available`, `torch_available`), subsystem statuses, and Phase 1–7 readiness.
- `GET /api/v1/overview`: Aggregates live camera counts, uploaded videos, active tracks, pending incidents, unread notifications, active rules, and recent audit log entries from PostgreSQL.

## Cameras & Live Ingestion

- `GET /api/v1/cameras`: Lists configured cameras with credentials masked (`stream_url_masked`).
- `POST /api/v1/cameras`: Registers a camera (`camera_code`, `name`, `location`, `stream_type`, optional `stream_url`, `fps_target`). Redacts embedded RTSP passwords before storing `stream_url_masked` or writing `audit_logs`.
- `GET /api/v1/cameras/{camera_id}`: Returns a single camera record or `404`.
- `PATCH /api/v1/cameras/{camera_id}`: Updates camera metadata, stream URL (re-masked), or enabled state.
- `DELETE /api/v1/cameras/{camera_id}`: Stops any active ingestion worker, deletes the camera, and logs the action in `audit_logs`.
- `POST /api/v1/cameras/{camera_id}/test-connection`: Probes camera stream connectivity via OpenCV and persists resolution/heartbeat/sanitized errors.
- `POST /api/v1/cameras/{camera_id}/ingestion/start`: Starts bounded frame-queue ingestion for RTSP, local file, or an attached uploaded video.
- `POST /api/v1/cameras/{camera_id}/ingestion/stop`: Stops the active ingestion worker.
- `GET /api/v1/cameras/{camera_id}/ingestion/status`: Returns live queue depth, FPS, dropped frames, and reconnection attempts.
- `GET /api/v1/cameras/{camera_id}/snapshot.jpg`: Returns the latest ingested JPEG frame with UTC timestamp header.
- `GET /api/v1/cameras/{camera_id}/stream`: Browser-compatible MJPEG stream (`multipart/x-mixed-replace`).

## Videos & Frame Extraction

- `POST /api/v1/videos/upload`: Uploads MP4/MOV/AVI/MKV/WEBM video, probes codec/FPS/resolution/duration via OpenCV, generates a thumbnail JPEG, and persists metadata in PostgreSQL.
- `GET /api/v1/videos`: Lists uploaded recordings (optional `camera_id` filter).
- `GET /api/v1/videos/{video_id}`: Returns video metadata.
- `GET /api/v1/videos/{video_id}/stream`: Range-capable video stream for HTML5 `<video>` playback.
- `GET /api/v1/videos/{video_id}/thumbnail`: Returns extracted JPEG thumbnail.
- `GET /api/v1/videos/{video_id}/frames`: Returns sampled frame indices and timestamps across the recording.
- `GET /api/v1/videos/{video_id}/frames/{frame_index}`: Extracts and returns a single JPEG frame with `X-Frame-Timestamp-Sec` (`?annotate=true` overlays persisted bounding boxes).
- `POST /api/v1/videos/{video_id}/detect`: Runs the active object detector across sampled video frames and persists results to `detections`.
- `DELETE /api/v1/videos/{video_id}`: Deletes recording, thumbnail, and PostgreSQL record.

## Object Detection & Model Registry (Phase 3)

- `GET /api/v1/models`: Syncs and returns registered AI models from `model_registry`.
- `GET /api/v1/models/health`: Returns live detector status (`ready` / `not_loaded` / `unavailable`), license, device, average latency, and supported classes.
- `POST /api/v1/models/detector/load`: Loads configured detector weights (`DETECTOR_MODEL_ID`) and logs the action in `audit_logs`.
- `GET /api/v1/detections`: Queries persisted detections filtered by `camera_id`, `video_id`, `class_name`, and `min_confidence`.
- `POST /api/v1/cameras/{camera_id}/detect-snapshot`: Runs object detection on the latest live camera frame and saves detections.

## Person Tracking (Phase 4)

- `POST /api/v1/videos/{video_id}/track`: Runs object detection + ByteTrack across sampled frames, persists `tracks` (`Person #101+`), and links `detections.track_id`.
- `GET /api/v1/tracks`: Queries persisted anonymous tracks filtered by `camera_id`, `video_id`, and `is_active`.
- `GET /api/v1/tracks/{track_id}`: Returns a single track and its timestamped movement trajectory.
- `GET /api/v1/cameras/{camera_id}/tracks/live`: Returns active camera-local tracks from a running ingestion worker.

## Activity Recognition, Zones & Pose/Action Models (Phase 5)

- `GET/POST/DELETE /api/v1/cameras/{camera_id}/zones`: Manage polygon ROI zones (`shelf`, `restricted_area`, `checkout`, `entrance`, `general`).
- `POST /api/v1/videos/{video_id}/analyze-activities`: Evaluates temporal state transitions across tracks, zones, and objects (plus optional experimental VideoMAE clip classification).
- `GET /api/v1/models/pose/health` & `POST /api/v1/models/pose/load`: Inspect and load optional RTMPose ONNX model.
- `GET /api/v1/models/action/health` & `POST /api/v1/models/action/load`: Inspect and load VideoMAE action model (flagged `is_experimental: true` until fine-tuned).

## Incidents, Evidence & Notifications (Phase 6)

- `POST /api/v1/videos/{video_id}/detect-incidents`: Runs Phases 3–6 pipeline, evaluates rules & deduplication, and captures snapshots + MP4 clips.
- `GET /api/v1/incidents` & `GET /api/v1/incidents/{incident_id}`: Query candidate incidents and inspect evidence assets, observations, confidence breakdown, and uncertainty notes.
- `POST /api/v1/incidents/{incident_id}/review` & `/dismiss`: Record authorized human review decisions or dismiss false alerts.
- `POST /api/v1/incidents/retention/purge`: Delete expired evidence assets past `retention_until`.
- `GET /api/v1/evidence/{asset_id}`: Serve snapshot JPEG or evidence MP4 clip with `evidence.accessed` audit logging.
- `GET /api/v1/notifications`, `POST /api/v1/notifications/{id}/read`, & `WS /api/v1/ws/notifications`: Dashboard alerts and real-time WebSocket push.

## Monitoring Rules & NLP Assistant (Phase 7)

- `GET /api/v1/rules`, `POST /api/v1/rules/draft`, `POST /api/v1/rules/{rule_id}/activate`, `PATCH /api/v1/rules/{rule_id}`, `DELETE /api/v1/rules/{rule_id}`: Manage monitoring rules with mandatory approval before activation.
- `POST /api/v1/nlp/interpret`: Parse natural-language rule requests into Pydantic-validated drafts.
- `POST /api/v1/nlp/search`: Parse natural-language incident queries and run parameterized PostgreSQL searches.

## Authentication, RBAC, Settings & Benchmarking (Phases 8 & 9)

- `GET /api/v1/auth/status` & `GET /api/v1/auth/me`: Inspect active auth mode (`AUTH_REQUIRED`) and current identity/role.
- `POST /api/v1/auth/bootstrap` & `POST /api/v1/auth/login`: Bootstrap initial admin (when empty) and authenticate for bearer JWTs.
- `POST /api/v1/auth/users`: Admin-only creation of `reviewer`, `operator`, `viewer`, or `admin` users.
- `GET/PATCH /api/v1/system/settings`: Read and update runtime thresholds, retention policy, and face-blur preferences.
- `POST /api/v1/models/benchmark`: Measure real detector + ByteTrack latency and throughput on recorded or synthetic frames.
