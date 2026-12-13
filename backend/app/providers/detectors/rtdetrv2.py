"""RT-DETRv2 object detector provider via Hugging Face Transformers (Apache-2.0)."""

import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.config import REPO_ROOT
from app.providers.detectors.base import (
    DetectionBox,
    DetectorHealth,
    DetectorUnavailableError,
)

DEFAULT_MAPPING_PATH = REPO_ROOT / "ai" / "detection" / "class_mapping.json"


def load_class_mapping(custom_path: str | None = None) -> tuple[dict[str, str], set[str]]:
    """Load canonical surveillance class mapping from JSON config."""
    path = Path(custom_path) if custom_path else DEFAULT_MAPPING_PATH
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        return {"person": "PERSON"}, {"PERSON", "BAG", "BACKPACK", "BOTTLE", "PRODUCT"}

    data = json.loads(path.read_text(encoding="utf-8"))
    mappings = {str(k).lower(): str(v).upper() for k, v in data.get("mappings", {}).items()}
    enabled = {str(c).upper() for c in data.get("enabled_classes", [])}
    return mappings, enabled


class RTDetrV2Detector:
    """Apache-2.0 RT-DETRv2 detector supporting CPU, Apple MPS, and CUDA."""

    name = "RT-DETRv2 ResNet-18"
    provider = "huggingface_transformers"
    license_name = "Apache-2.0"

    def __init__(
        self,
        model_id: str = "PekingU/rtdetr_v2_r18vd",
        device: str = "cpu",
        confidence_threshold: float = 0.45,
        custom_classes_path: str = "",
        model_revision: str = "",
    ) -> None:
        self.version = model_id
        self.model_revision = model_revision.strip()
        self.requested_device = device
        self.active_device = "cpu"
        self.confidence_threshold = confidence_threshold
        self.custom_classes_path = custom_classes_path

        self._lock = threading.RLock()
        self._class_map, self._enabled_classes = load_class_mapping(
            custom_classes_path or None
        )
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._status: str = "not_loaded"
        self._detail: str = (
            "Weights not loaded yet. Call POST /api/v1/models/detector/load to initialize."
        )
        self._avg_latency_ms: float | None = None

    def _resolve_device(self, torch_mod) -> str:
        req = self.requested_device.lower()
        if req == "auto":
            if torch_mod.cuda.is_available():
                return "cuda"
            if getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
                return "mps"
            return "cpu"
        if req == "cuda" and torch_mod.cuda.is_available():
            return "cuda"
        if req == "mps" and getattr(torch_mod.backends, "mps", None) and torch_mod.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load(self) -> DetectorHealth:
        """Load RT-DETRv2 image processor and weights without fabricating availability."""
        # Avoid hf_xet stalls on networks/proxies where XET chunk endpoints are blocked.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        try:
            import torch
            from transformers import RTDetrV2ForObjectDetection

            ImageProcessorCls: Any
            try:
                from transformers import RTDetrImageProcessorPil as ImageProcessorCls
            except ImportError:
                from transformers import RTDetrImageProcessor as ImageProcessorCls
        except Exception as exc:
            self._status = "unavailable"
            self._detail = f"Missing ML runtime dependency: {exc}"
            return self.health()

        with self._lock:
            try:
                self._torch = torch
                self.active_device = self._resolve_device(torch)
                hub_kwargs: dict[str, Any] = {"trust_remote_code": False}
                if self.model_revision:
                    hub_kwargs["revision"] = self.model_revision
                processor = ImageProcessorCls.from_pretrained(self.version, **hub_kwargs)
                model: Any = RTDetrV2ForObjectDetection.from_pretrained(
                    self.version, **hub_kwargs
                )
                model.to(self.active_device)
                model.eval()
                self._processor = processor
                self._model = model
                self._status = "ready"
                rev_note = f"@{self.model_revision[:8]}" if self.model_revision else ""
                self._detail = (
                    f"Loaded {self.version}{rev_note} on {self.active_device}."
                )
            except Exception as exc:
                self._processor = None
                self._model = None
                self._status = "unavailable"
                self._detail = f"Failed to load detector weights '{self.version}': {exc}"

            return self.health()

    def is_ready(self) -> bool:
        with self._lock:
            return self._status == "ready" and self._model is not None and self._processor is not None

    def health(self) -> DetectorHealth:
        with self._lock:
            return DetectorHealth(
                name=self.name,
                provider=self.provider,
                version=self.version,
                license_name=self.license_name,
                device=self.active_device,
                status=self._status,  # type: ignore[arg-type]
                avg_latency_ms=(
                    round(self._avg_latency_ms, 2)
                    if self._avg_latency_ms is not None
                    else None
                ),
                detail=self._detail,
                supported_classes=sorted(self._enabled_classes),
            )

    def detect(
        self, frame_bgr: np.ndarray, confidence_threshold: float | None = None
    ) -> list[DetectionBox]:
        """Run object detection on a BGR OpenCV frame."""
        threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else self.confidence_threshold
        )

        started = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        with self._lock:
            if not self.is_ready():
                raise DetectorUnavailableError(self._detail)
            assert self._processor is not None and self._model is not None and self._torch is not None

            inputs = self._processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self.active_device) for k, v in inputs.items()}

            with self._torch.no_grad():
                outputs = self._model(**inputs)

            target_sizes = self._torch.tensor([pil_img.size[::-1]], device=self.active_device)
            results = self._processor.post_process_object_detection(
                outputs, target_sizes=target_sizes, threshold=threshold
            )[0]

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._avg_latency_ms = (
                elapsed_ms
                if self._avg_latency_ms is None
                else (0.8 * self._avg_latency_ms + 0.2 * elapsed_ms)
            )
            id2label = self._model.config.id2label
        boxes: list[DetectionBox] = []
        for score, label_id, box in zip(
            results["scores"], results["labels"], results["boxes"], strict=True
        ):
            raw_label = str(id2label.get(int(label_id), str(int(label_id)))).lower()
            canonical = self._class_map.get(raw_label, raw_label.upper())
            if self._enabled_classes and canonical not in self._enabled_classes:
                continue
            coords = [round(float(v), 2) for v in box.tolist()]
            boxes.append(
                DetectionBox(
                    class_name=canonical,
                    raw_label=raw_label,
                    confidence=round(float(score), 4),
                    bbox_xyxy=(coords[0], coords[1], coords[2], coords[3]),
                    model_version=self.version,
                )
            )
        return boxes
