# Model Selection & Licensing Guide

> **Phase 7 Status:** `RTDetrV2Detector` (Apache-2.0), `ByteTrackProvider` (MIT), optional `RTMPoseOnnxProvider` (Apache-2.0), experimental `VideoMAEActionProvider` (CC-BY-NC-4.0 weights), and `OpenAICompatibleLLMProvider` + deterministic fallback parser are implemented in `backend/app/providers/`. All LLM outputs undergo strict Pydantic validation and never execute SQL or shell commands.

## Planned Architecture by Module

| Task | Primary Candidate | Alternative / Experimental | Licensing Note |
| :--- | :--- | :--- | :--- |
| Object Detection (Phase 3) | RT-DETRv2 (small) | RT-DETRv4 (experimental), YOLO26 | Verify code + checkpoint license (Apache-2.0 preferred; check AGPL/commercial terms before redistribution). |
| Object Tracking (Phase 4) | ByteTrack | BoT-SORT, OC-SORT | Camera-local temporary anonymous IDs only; cross-camera matching disabled by default. |
| Pose Estimation (Phase 5) | RTMPose (MMPose) | — | Body keypoints/motion cues only; never used alone to infer item possession. |
| Action Recognition (Phase 5) | MMAction2 (VideoMAE / SlowFast / X3D) | TimeSformer | Store-specific activities (e.g., possible concealment) remain **experimental** until fine-tuned and validated on representative authorized footage. |
| NLP / VLM (Phase 7) | Qwen3 (schema-validated rules/search) | Qwen3-VL (optional clip summaries) | Runs outside the real-time frame loop; outputs strictly validated against Pydantic schemas. |
