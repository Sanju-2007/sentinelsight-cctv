"""Tests for Phase 5 activity recognition, pose/action health, camera zones, and training scripts."""

import csv
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from httpx import AsyncClient

from app.core.config import REPO_ROOT
from app.providers.action_models import (
    ActionModelHealth,
    ActionPrediction,
    VideoMAEActionProvider,
)
from app.providers.detectors import DetectionBox, DetectorHealth
from app.services.activity_service import activity_manager
from app.services.detection_service import detection_manager

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.event_detection.state_machine import (  # noqa: E402
    FrameObjectInput,
    FrameTrackInput,
    TemporalActivityStateMachine,
    ZoneDef,
)
from training.scripts.evaluate_action_model import compute_classification_metrics  # noqa: E402
from training.scripts.prepare_dataset import prepare_dataset  # noqa: E402


class ShelfAndBagDetector:
    """Deterministic detector yielding a person, product, and bag inside a frame."""

    name = "Activity Fixture Detector"
    provider = "test_fixture"
    version = "activity-fixture-v1"
    license_name = "MIT"

    def load(self) -> DetectorHealth:
        return self.health()

    def is_ready(self) -> bool:
        return True

    def health(self) -> DetectorHealth:
        return DetectorHealth(
            name=self.name,
            provider=self.provider,
            version=self.version,
            license_name=self.license_name,
            device="cpu",
            status="ready",
            avg_latency_ms=2.0,
            detail="Deterministic activity fixture detector.",
            supported_classes=["PERSON", "PRODUCT", "BAG"],
        )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        return [
            DetectionBox("PERSON", "person", 0.93, (80, 40, 160, 210), self.version),
            DetectionBox("PRODUCT", "bottle", 0.84, (130, 110, 155, 160), self.version),
            DetectionBox("BAG", "handbag", 0.81, (100, 130, 145, 195), self.version),
        ]


class FixtureActionModel:
    """Test-fixture ActionRecognitionProvider."""

    name = "Fixture VideoMAE"
    provider = "test_fixture"
    version = "fixture-action-v1"
    license_name = "CC-BY-NC-4.0"
    is_experimental = True

    def load(self) -> ActionModelHealth:
        return self.health()

    def is_ready(self) -> bool:
        return True

    def health(self) -> ActionModelHealth:
        return ActionModelHealth(
            name=self.name,
            provider=self.provider,
            version=self.version,
            license_name=self.license_name,
            device="cpu",
            status="ready",
            is_experimental=True,
            avg_latency_ms=12.0,
            detail="Fixture action model.",
            supported_actions=["WALKING", "MOVING_ITEM_TOWARDS_BAG"],
        )

    def predict_clip(
        self, frames_bgr: list[np.ndarray], top_k: int = 3
    ) -> list[ActionPrediction]:
        return [
            ActionPrediction(
                action_label="WALKING",
                raw_label="walking",
                confidence=0.62,
                is_experimental=True,
                model_version=self.version,
                note="Experimental generic pretrained action prediction.",
            )
        ]


def _create_sample_mp4(path: Path, frames: int = 6) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (320, 240)
    )
    assert writer.isOpened()
    try:
        for _ in range(frames):
            img = np.full((240, 320, 3), 255, dtype=np.uint8)
            cv2.rectangle(img, (80, 40), (160, 210), (216, 78, 29), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


def test_temporal_state_machine_distinguishes_normal_vs_unusual() -> None:
    """State machine separates normal walking from restricted entry, unattended object, and experimental bag interaction."""
    sm = TemporalActivityStateMachine(
        frame_width=320,
        frame_height=240,
        action_model_fine_tuned=False,
        min_unattended_frames=3,
    )
    zones = [
        ZoneDef(
            zone_key="restricted_vault",
            name="Restricted Storage",
            zone_type="restricted_area",
            polygon_points=[[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
            is_restricted=True,
        )
    ]

    for t in (0.0, 0.5, 1.0):
        sm.process_frame(
            timestamp_sec=t,
            tracks=[FrameTrackInput("Person #101", (30, 40, 90, 200), 0.9)],
            objects=[
                FrameObjectInput("PRODUCT", (60, 90, 85, 130), 0.85),
                FrameObjectInput("BAG", (45, 110, 80, 160), 0.80),
                FrameObjectInput("BACKPACK", (250, 150, 300, 210), 0.88),
            ],
            zones=zones,
        )

    outputs = sm.summarize()
    labels = {o.activity_label: o for o in outputs}
    assert "ENTERING_RESTRICTED_ZONE" in labels
    assert labels["ENTERING_RESTRICTED_ZONE"].is_normal is False
    assert "LEAVING_OBJECT" in labels
    assert "MOVING_ITEM_TOWARDS_BAG" in labels
    assert labels["MOVING_ITEM_TOWARDS_BAG"].is_experimental is True
    assert "not proof of concealment" in labels["MOVING_ITEM_TOWARDS_BAG"].uncertainty_notes


@pytest.mark.asyncio
async def test_pose_and_action_health_report_experimental_and_refuse_unloaded(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Pose and action endpoints must honestly report not_loaded/experimental and refuse unloaded inference."""
    unloaded_action = VideoMAEActionProvider()
    activity_manager.set_action_provider(unloaded_action)

    pose_resp = await client.get("/api/v1/models/pose/health")
    assert pose_resp.status_code == 200
    assert pose_resp.json()["status"] == "not_loaded"

    action_resp = await client.get("/api/v1/models/action/health")
    assert action_resp.status_code == 200
    assert action_resp.json()["status"] == "not_loaded"
    assert action_resp.json()["is_experimental"] is True

    original_det = detection_manager.get_provider()
    detection_manager.set_provider(ShelfAndBagDetector())
    try:
        mp4 = _create_sample_mp4(tmp_path / "act_503.mp4")
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("act_503.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        resp = await client.post(
            f"/api/v1/videos/{vid_id}/analyze-activities",
            json={"sample_count": 4, "run_action_model": True},
        )
        assert resp.status_code == 503
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_det)


@pytest.mark.asyncio
async def test_camera_zones_crud_and_video_activity_analysis(
    client: AsyncClient, tmp_path: Path
) -> None:
    """Create camera zones, run integrated activity analysis on a video, and verify experimental flags."""
    original_det = detection_manager.get_provider()
    detection_manager.set_provider(ShelfAndBagDetector())
    activity_manager.set_action_provider(FixtureActionModel())

    try:
        cam_resp = await client.post(
            "/api/v1/cameras",
            json={
                "camera_code": "CAM-ZONE-01",
                "name": "Shelf & Storage Cam",
                "location": "Aisle 4",
                "stream_type": "upload",
            },
        )
        cam_id = cam_resp.json()["id"]

        zone_resp = await client.post(
            f"/api/v1/cameras/{cam_id}/zones",
            json={
                "zone_key": "restricted_storage",
                "name": "Restricted Storage",
                "zone_type": "restricted_area",
                "polygon_points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
                "is_restricted": True,
            },
        )
        assert zone_resp.status_code == 201
        zone_id = zone_resp.json()["id"]

        dup_zone = await client.post(
            f"/api/v1/cameras/{cam_id}/zones",
            json={
                "zone_key": "restricted_storage",
                "name": "Duplicate",
                "zone_type": "restricted_area",
                "polygon_points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]],
                "is_restricted": True,
            },
        )
        assert dup_zone.status_code == 409

        mp4 = _create_sample_mp4(tmp_path / "zone_act.mp4", frames=6)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                data={"camera_id": cam_id},
                files={"file": ("zone_act.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]

        act_resp = await client.post(
            f"/api/v1/videos/{vid_id}/analyze-activities",
            json={"sample_count": 4, "run_action_model": True},
        )
        assert act_resp.status_code == 200
        body = act_resp.json()
        assert body["zones_evaluated"] == 1
        assert body["tracks_analyzed"] == 1
        assert body["action_model_used"] is True
        labels = {a["activity_label"] for a in body["activities"]}
        assert "ENTERING_RESTRICTED_ZONE" in labels
        assert "MOVING_ITEM_TOWARDS_BAG" in labels
        assert "WALKING" in labels

        del_zone = await client.delete(f"/api/v1/cameras/{cam_id}/zones/{zone_id}")
        assert del_zone.status_code == 204
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(original_det)
        activity_manager.set_action_provider(VideoMAEActionProvider())


def test_training_prepare_dataset_and_metrics(tmp_path: Path) -> None:
    """Verify training dataset validation rejects unconsented/invalid rows and computes false-alert rate."""
    clip = _create_sample_mp4(tmp_path / "normal_walk.mp4", frames=4)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["clip_path", "label", "split", "consent_verified"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "clip_path": str(clip),
                "label": "WALKING",
                "split": "train",
                "consent_verified": "true",
            }
        )
        writer.writerow(
            {
                "clip_path": str(clip),
                "label": "WALKING",
                "split": "test",
                "consent_verified": "false",  # must be rejected
            }
        )
        writer.writerow(
            {
                "clip_path": str(clip),
                "label": "THEFT",  # unsupported label must be rejected
                "split": "test",
                "consent_verified": "true",
            }
        )

    out_dir = tmp_path / "prepared"
    summary = prepare_dataset(manifest, out_dir)
    assert summary["valid_clips"] == 1
    assert summary["rejected_rows"] == 2

    metrics = compute_classification_metrics(
        y_true=["WALKING", "SHELF_INTERACTION", "MOVING_ITEM_TOWARDS_BAG"],
        y_pred=["WALKING", "MOVING_ITEM_TOWARDS_BAG", "MOVING_ITEM_TOWARDS_BAG"],
    )
    assert metrics["normal_samples"] == 2
    assert metrics["normal_false_unusual_count"] == 1
    assert metrics["normal_false_unusual_rate"] == 0.5


def test_state_machine_rejects_brief_occlusion_edge_fall_and_tracks_4k_grid_boundary() -> None:
    """Fix #11 & #14: shelf occlusion / clipped edges don't false-fire and 40px seams merge in 4K."""
    # 1. Bottle on adjacent shelf (outside torso box) occluded after frame 1 -> routine SHELF_INTERACTION
    sm_occ = TemporalActivityStateMachine(frame_width=640, frame_height=480)
    sm_occ.process_frame(
        0.0,
        [FrameTrackInput("Person #101", (100, 100, 180, 340), 0.9)],
        [FrameObjectInput("BOTTLE", (215, 200, 240, 250), 0.85)],
        [],
    )
    for t in (0.5, 1.0, 1.5):
        sm_occ.process_frame(
            t,
            [FrameTrackInput("Person #101", (102, 100, 182, 340), 0.9)],
            [],
            [],
        )
    occ_labels = {a.activity_label for a in sm_occ.summarize()}
    assert "MOVING_ITEM_TOWARDS_BAG" not in occ_labels
    assert "SHELF_INTERACTION" in occ_labels

    # 2. Edge-clipped person bbox with aspect ~1.25 should NOT false-fire FALLING
    sm_edge = TemporalActivityStateMachine(frame_width=640, frame_height=480)
    for t in (0.0, 0.5, 1.0):
        sm_edge.process_frame(
            t,
            [FrameTrackInput("Person #102", (200, 380, 325, 480), 0.9)],
            [],
            [],
        )
    assert "FALLING" not in {a.activity_label for a in sm_edge.summarize()}

    # 3. High-res 4K unattended object crossing x=399 -> x=403 merges via normalized clustering
    sm_4k = TemporalActivityStateMachine(
        frame_width=3840, frame_height=2160, min_unattended_frames=3
    )
    for t, cx in ((0.0, 399), (1.0, 401), (2.0, 403)):
        sm_4k.process_frame(
            t,
            [],
            [FrameObjectInput("BACKPACK", (cx - 30, 500, cx + 30, 580), 0.88)],
            [],
        )
    unattended = [a for a in sm_4k.summarize() if a.activity_label == "LEAVING_OBJECT"]
    assert len(unattended) == 1
    assert unattended[0].evidence_objects == ("BACKPACK",)


@pytest.mark.asyncio
async def test_live_playback_invokes_pose_and_action_providers_when_loaded(
    client: AsyncClient, db_session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix #13: live MJPEG tracking invokes ready pose & action providers off the event loop."""
    from contextlib import asynccontextmanager
    from sqlalchemy import select
    from app.models import EvidenceAsset
    from app.providers.pose import PoseHealth, PoseKeypoints, RTMPoseOnnxProvider
    from app.services import video_tracking_stream

    class FixturePoseProvider:
        name = "Fixture RTMPose"
        provider = "test_fixture"
        version = "fixture-pose-v1"
        license_name = "Apache-2.0"

        def __init__(self) -> None:
            self.calls = 0

        def load(self) -> PoseHealth:
            return self.health()

        def is_ready(self) -> bool:
            return True

        def health(self) -> PoseHealth:
            return PoseHealth(
                name=self.name,
                provider=self.provider,
                version=self.version,
                license_name=self.license_name,
                device="cpu",
                status="ready",
                detail="Fixture pose provider.",
            )

        def estimate(self, frame_bgr, person_bbox_xyxy) -> PoseKeypoints:
            self.calls += 1
            return PoseKeypoints(
                keypoints_xyc=(),
                left_wrist_xy=(120.0, 145.0),
                right_wrist_xy=None,
                left_hip_xy=(122.0, 148.0),
                right_hip_xy=None,
                torso_aspect_ratio=0.45,
                model_version=self.version,
            )

    class CountingActionModel(FixtureActionModel):
        def __init__(self) -> None:
            self.calls = 0

        def predict_clip(self, frames_bgr, top_k: int = 3):
            self.calls += 1
            return super().predict_clip(frames_bgr, top_k=top_k)

    class CountingDetector(ShelfAndBagDetector):
        def __init__(self) -> None:
            self._n = 0

        def detect(self, frame_bgr, confidence_threshold=None):
            self._n += 1
            boxes = [DetectionBox("PERSON", "person", 0.94, (80, 40, 160, 210), self.version)]
            if self._n <= 2:
                boxes.append(DetectionBox("BOTTLE", "bottle", 0.85, (100, 120, 130, 160), self.version))
            return boxes

    orig_det = detection_manager.get_provider()
    pose_fix = FixturePoseProvider()
    action_fix = CountingActionModel()
    detection_manager.set_provider(CountingDetector())
    activity_manager.set_pose_provider(pose_fix)
    activity_manager.set_action_provider(action_fix)

    @asynccontextmanager
    async def test_session_ctx():
        yield db_session

    monkeypatch.setattr(video_tracking_stream, "async_session_factory", test_session_ctx)

    try:
        mp4 = _create_sample_mp4(tmp_path / "pose_action_live.mp4", frames=10)
        with mp4.open("rb") as f:
            up = await client.post(
                "/api/v1/videos/upload",
                files={"file": ("pose_action_live.mp4", f, "video/mp4")},
            )
        vid_id = up.json()["id"]
        resp = await client.get(f"/api/v1/videos/{vid_id}/live-tracking-stream?loop=false")
        assert resp.status_code == 200
        assert pose_fix.calls >= 1
        assert action_fix.calls >= 1

        for a in (await db_session.execute(select(EvidenceAsset))).scalars().all():
            Path(a.storage_uri).unlink(missing_ok=True)
        await client.delete(f"/api/v1/videos/{vid_id}")
    finally:
        detection_manager.set_provider(orig_det)
        activity_manager.set_pose_provider(RTMPoseOnnxProvider())
        activity_manager.set_action_provider(VideoMAEActionProvider())


def test_zone_dwell_and_restricted_zone_attribution() -> None:
    """Zone dwell requires staying inside a zone >=4s, and restricted entry attributes exact restricted zone."""
    zones = [
        ZoneDef(
            zone_key="zone_aisle",
            name="Main Aisle",
            zone_type="general",
            polygon_points=[[0.0, 0.0], [0.4, 0.0], [0.4, 1.0], [0.0, 1.0]],
            is_restricted=False,
        ),
        ZoneDef(
            zone_key="zone_vault",
            name="Restricted Vault",
            zone_type="restricted_area",
            polygon_points=[[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]],
            is_restricted=True,
        ),
    ]

    # 1. Track outside ALL zones for 6s must stay WALKING, NOT ZONE_DWELL
    sm_outside = TemporalActivityStateMachine(frame_width=100, frame_height=100)
    for t in (0.0, 3.0, 6.0):
        sm_outside.process_frame(
            t,
            [FrameTrackInput("Person #101", (41, 10, 49, 90), 0.9)],
            [],
            zones,
        )
    out_acts = {a.activity_label: a for a in sm_outside.summarize()}
    assert "ZONE_DWELL" not in out_acts
    assert "WALKING" in out_acts

    # 2. Track lingering inside zone_aisle for 5s emits ZONE_DWELL with zone_key='zone_aisle'
    sm_dwell = TemporalActivityStateMachine(frame_width=100, frame_height=100)
    for t in (0.0, 2.5, 5.0):
        sm_dwell.process_frame(
            t,
            [FrameTrackInput("Person #102", (10, 10, 30, 80), 0.9)],
            [],
            zones,
        )
    dwell_acts = {a.activity_label: a for a in sm_dwell.summarize()}
    assert "ZONE_DWELL" in dwell_acts
    assert dwell_acts["ZONE_DWELL"].zone_key == "zone_aisle"

    # 3. Visiting normal zone_aisle first, then restricted zone_vault -> attributes zone_vault
    sm_res = TemporalActivityStateMachine(frame_width=100, frame_height=100)
    sm_res.process_frame(0.0, [FrameTrackInput("Person #103", (10, 10, 30, 80), 0.9)], [], zones)
    sm_res.process_frame(1.0, [FrameTrackInput("Person #103", (60, 10, 80, 80), 0.9)], [], zones)
    res_acts = {a.activity_label: a for a in sm_res.summarize()}
    assert "ENTERING_RESTRICTED_ZONE" in res_acts
    assert res_acts["ENTERING_RESTRICTED_ZONE"].zone_key == "zone_vault"


def test_non_commercial_license_guard_ort_providers_and_sha256(tmp_path: Path) -> None:
    """Verify commercial-license enforcement, ONNX provider resolution, and SHA-256 verification."""
    from app.providers.face_detectors import RetinaFaceSCRFDDetector
    from app.providers.onnx_utils import (
        resolve_ort_execution_providers,
        verify_file_sha256,
    )

    assert resolve_ort_execution_providers(
        "auto", ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == (["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda")
    assert resolve_ort_execution_providers(
        "mps", ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    ) == (["CoreMLExecutionProvider", "CPUExecutionProvider"], "coreml")
    assert resolve_ort_execution_providers("cuda", ["CPUExecutionProvider"]) == (
        ["CPUExecutionProvider"],
        "cpu",
    )

    sample = tmp_path / "dummy.onnx"
    sample.write_bytes(b"onnx-payload")
    actual = verify_file_sha256(sample)
    assert len(actual) == 64
    assert verify_file_sha256(sample, actual) == actual
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_file_sha256(sample, "0" * 64)

    # Non-commercial default SCRFD blocked when allow_non_commercial=False
    blocked_face = RetinaFaceSCRFDDetector(allow_non_commercial=False)
    h_face = blocked_face.load()
    assert h_face.status == "unavailable"
    assert "non-commercial" in h_face.detail.lower()

    # Non-commercial generic Kinetics VideoMAE blocked when allow_non_commercial=False
    blocked_action = VideoMAEActionProvider(
        model_id="MCG-NJU/videomae-base-finetuned-kinetics",
        is_fine_tuned=False,
        allow_non_commercial=False,
    )
    h_act = blocked_action.load()
    assert h_act.status == "unavailable"
    assert "non-commercial" in h_act.detail.lower()

    # Custom checkpoint triggers SHA-256 verification and neutral custom license label
    custom_face = RetinaFaceSCRFDDetector(
        model_path=str(sample),
        expected_sha256="deadbeef" * 8,
        allow_non_commercial=False,
    )
    h_custom = custom_face.load()
    assert h_custom.status == "unavailable"
    assert "sha-256 checksum mismatch" in h_custom.detail.lower()
    assert "custom" in h_custom.license_name.lower()


def test_training_validation_split_helper_and_unseen_label_guard(tmp_path: Path) -> None:
    """Training script must compute validation metrics and reject unseen validation labels."""
    import json
    import sys
    from types import SimpleNamespace
    import torch
    from torch.utils.data import DataLoader

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from training.scripts.train_action_classifier import evaluate_split, train

    class ToyActionClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(4, 2)

        def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor):
            logits = self.fc(pixel_values)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            return SimpleNamespace(logits=logits, loss=loss)

    model = ToyActionClassifier()
    val_loader = DataLoader(
        [
            {"pixel_values": torch.tensor([1.0, 0.0, 0.0, 0.0]), "labels": torch.tensor(0)},
            {"pixel_values": torch.tensor([0.0, 1.0, 0.0, 0.0]), "labels": torch.tensor(1)},
        ],
        batch_size=2,
    )
    val_loss, val_acc = evaluate_split(model, val_loader, "cpu")
    assert val_loss >= 0.0
    assert 0.0 <= val_acc <= 1.0

    # Unseen class in val.json must raise RuntimeError before downloading or training
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    (ds_dir / "train.json").write_text(
        json.dumps([{"clip_path": "a.mp4", "label": "WALKING"}]), encoding="utf-8"
    )
    (ds_dir / "val.json").write_text(
        json.dumps([{"clip_path": "b.mp4", "label": "UNSEEN_CLASS"}]), encoding="utf-8"
    )
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "experiment_name": "test",
                "seed": 42,
                "base_model_id": "MCG-NJU/videomae-base-finetuned-kinetics",
                "num_frames": 8,
                "batch_size": 1,
                "epochs": 1,
                "learning_rate": 1e-4,
                "weight_decay": 0.01,
                "output_dir": str(tmp_path / "out"),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="unseen labels"):
        train(cfg_path, ds_dir)


def test_pose_hand_raise_and_jump_run_kinematics() -> None:
    """Pose hand-raise helper and temporal kinematics emit HAND_RAISED, JUMPING, and RUNNING cleanly."""
    from app.providers.pose import PoseKeypoints, hand_raised_above_shoulder

    pose_up = PoseKeypoints(
        keypoints_xyc=(),
        left_wrist_xy=(120.0, 40.0),
        right_wrist_xy=None,
        torso_aspect_ratio=0.45,
        model_version="fixture-v1",
        left_shoulder_xy=(125.0, 90.0),
        right_shoulder_xy=(155.0, 90.0),
        nose_xy=(140.0, 65.0),
    )
    assert hand_raised_above_shoulder(pose_up, (100.0, 50.0, 180.0, 230.0)) is True

    pose_down = PoseKeypoints(
        keypoints_xyc=(),
        left_wrist_xy=(120.0, 150.0),
        right_wrist_xy=None,
        torso_aspect_ratio=0.45,
        model_version="fixture-v1",
        left_shoulder_xy=(125.0, 90.0),
        right_shoulder_xy=(155.0, 90.0),
        nose_xy=(140.0, 65.0),
    )
    assert hand_raised_above_shoulder(pose_down, (100.0, 50.0, 180.0, 230.0)) is False

    sm = TemporalActivityStateMachine(frame_width=640, frame_height=480)
    # Person #101 lifts hand across 2 frames and performs a vertical jump arc across frames
    sm.process_frame(
        0.0,
        [FrameTrackInput("Person #101", (100, 180, 180, 340), 0.9, pose_hand_raised=True)],
        [],
        [],
    )
    sm.process_frame(
        0.4,
        [FrameTrackInput("Person #101", (100, 120, 180, 280), 0.9, pose_hand_raised=True)],
        [],
        [],
    )
    sm.process_frame(
        0.8,
        [FrameTrackInput("Person #101", (100, 185, 180, 345), 0.9, pose_hand_raised=False)],
        [],
        [],
    )
    # Person #102 sprints horizontally (> 1.25 body heights per second across >= 2 transitions)
    sm.process_frame(
        1.0,
        [FrameTrackInput("Person #102", (40, 180, 110, 320), 0.9)],
        [],
        [],
    )
    sm.process_frame(
        1.5,
        [FrameTrackInput("Person #102", (180, 180, 250, 320), 0.9)],
        [],
        [],
    )
    sm.process_frame(
        2.0,
        [FrameTrackInput("Person #102", (330, 180, 400, 320), 0.9)],
        [],
        [],
    )

    by_key = {(o.track_label, o.activity_label): o for o in sm.summarize()}
    assert ("Person #101", "HAND_RAISED") in by_key
    assert by_key[("Person #101", "HAND_RAISED")].is_normal is True
    assert ("Person #101", "JUMPING") in by_key
    assert by_key[("Person #101", "JUMPING")].is_normal is True
    assert ("Person #102", "RUNNING") in by_key
    assert by_key[("Person #102", "RUNNING")].is_normal is True

