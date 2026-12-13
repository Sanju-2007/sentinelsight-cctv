"""VideoMAE temporal video action recognition provider via Hugging Face Transformers."""

import json
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.config import REPO_ROOT
from app.providers.action_models.base import (
    ActionModelHealth,
    ActionModelUnavailableError,
    ActionPrediction,
)

ACTION_MAPPING_PATH = REPO_ROOT / "ai" / "action_recognition" / "action_mapping.json"


def load_action_mapping() -> tuple[list[str], dict[str, str]]:
    """Load canonical observable action taxonomy and generic label mappings."""
    if not ACTION_MAPPING_PATH.exists():
        return ["WALKING", "FALLING"], {}
    data = json.loads(ACTION_MAPPING_PATH.read_text(encoding="utf-8"))
    actions = [str(a).upper() for a in data.get("observable_actions", [])]
    mapping = {
        str(k).lower(): str(v).upper()
        for k, v in data.get("generic_label_map", {}).items()
    }
    return actions, mapping


class VideoMAEActionProvider:
    """Temporal clip classification using VideoMAE (16-frame spatio-temporal tokens).

    Pretrained Kinetics checkpoints are explicitly marked `is_experimental=True`
    until fine-tuned and validated on authorized store-specific footage.
    """

    name = "VideoMAE Base"
    provider = "huggingface_transformers"
    license_name = "CC-BY-NC-4.0 (Kinetics weights) / Apache-2.0 (Code)"

    def __init__(
        self,
        model_id: str = "MCG-NJU/videomae-base-finetuned-kinetics",
        device: str = "cpu",
        is_fine_tuned: bool = False,
        clip_frames: int = 16,
        confidence_threshold: float = 0.25,
        model_revision: str = "",
        allow_non_commercial: bool = True,
    ) -> None:
        self.version = model_id
        self.model_revision = model_revision.strip()
        self.requested_device = device
        self.active_device = "cpu"
        self.is_experimental = not is_fine_tuned
        self.allow_non_commercial = allow_non_commercial
        self.clip_frames = max(4, clip_frames)
        self.confidence_threshold = confidence_threshold

        self._lock = threading.RLock()
        self._observable_actions, self._generic_map = load_action_mapping()
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._status: str = "not_loaded"
        self._avg_latency_ms: float | None = None
        self._detail: str = (
            "Weights not loaded yet. Call POST /api/v1/models/action/load to initialize. "
            "Store-specific actions (e.g., concealment) remain experimental until fine-tuned."
        )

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

    def load(self) -> ActionModelHealth:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        with self._lock:
            if (
                self.is_experimental
                and not self.allow_non_commercial
                and "kinetics" in self.version.lower()
            ):
                self._processor = None
                self._model = None
                self._status = "unavailable"
                self._detail = (
                    "Blocked in non-development mode: generic Kinetics VideoMAE weights are CC-BY-NC-4.0 "
                    "(non-commercial). Train a custom commercial checkpoint or set ALLOW_NON_COMMERCIAL_MODELS=true after legal review."
                )
                return self.health()

            try:
                import torch
                from transformers import VideoMAEForVideoClassification

                ProcessorCls: Any
                try:
                    from transformers import VideoMAEImageProcessorPil as ProcessorCls
                except ImportError:
                    from transformers import VideoMAEImageProcessor as ProcessorCls
            except Exception as exc:
                self._status = "unavailable"
                self._detail = f"Missing VideoMAE runtime dependency: {exc}"
                return self.health()

            try:
                self._torch = torch
                self.active_device = self._resolve_device(torch)
                hub_kwargs: dict[str, Any] = {"trust_remote_code": False}
                if self.model_revision:
                    hub_kwargs["revision"] = self.model_revision
                processor = ProcessorCls.from_pretrained(self.version, **hub_kwargs)
                model: Any = VideoMAEForVideoClassification.from_pretrained(
                    self.version, **hub_kwargs
                )
                model.to(self.active_device)
                model.eval()
                self._processor = processor
                self._model = model
                self._status = "ready"
                self._detail = (
                    f"Loaded {self.version} on {self.active_device}. "
                    + (
                        "Experimental: generic pretrained model not yet fine-tuned on store footage."
                        if self.is_experimental
                        else "Custom fine-tuned store checkpoint active."
                    )
                )
            except Exception as exc:
                self._processor = None
                self._model = None
                self._status = "unavailable"
                self._detail = f"Failed to load action weights '{self.version}': {exc}"

            return self.health()

    def is_ready(self) -> bool:
        with self._lock:
            return self._status == "ready" and self._model is not None and self._processor is not None

    def health(self) -> ActionModelHealth:
        with self._lock:
            return ActionModelHealth(
                name=self.name,
                provider=self.provider,
                version=self.version,
                license_name=self.license_name,
                device=self.active_device,
                status=self._status,  # type: ignore[arg-type]
                is_experimental=self.is_experimental,
                avg_latency_ms=(
                    round(self._avg_latency_ms, 2)
                    if self._avg_latency_ms is not None
                    else None
                ),
                detail=self._detail,
                supported_actions=self._observable_actions,
            )

    def _map_label(self, raw_label: str) -> str:
        low = raw_label.lower()
        if low.upper() in self._observable_actions:
            return low.upper()
        for key, canonical in self._generic_map.items():
            if key in low:
                return canonical
        return raw_label.upper().replace(" ", "_")

    def predict_clip(
        self, frames_bgr: list[np.ndarray], top_k: int = 3
    ) -> list[ActionPrediction]:
        """Classify a temporal sequence of frames (resampling to model's required frame count)."""
        if not frames_bgr:
            return []

        started = time.perf_counter()
        with self._lock:
            if not self.is_ready():
                raise ActionModelUnavailableError(self._detail)
            assert self._processor is not None and self._model is not None and self._torch is not None
            required = getattr(self._model.config, "num_frames", self.clip_frames) or self.clip_frames
            indices = np.linspace(0, len(frames_bgr) - 1, num=required, dtype=int)
            pil_frames = [
                Image.fromarray(cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB))
                for i in indices
            ]

            inputs = self._processor(pil_frames, return_tensors="pt")
            inputs = {k: v.to(self.active_device) for k, v in inputs.items()}

            with self._torch.no_grad():
                logits = self._model(**inputs).logits
                probs = self._torch.softmax(logits, dim=-1)[0]

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self._avg_latency_ms = (
                elapsed_ms
                if self._avg_latency_ms is None
                else (0.8 * self._avg_latency_ms + 0.2 * elapsed_ms)
            )

            k = min(max(top_k, 1), probs.shape[0])
            top_scores, top_indices = self._torch.topk(probs, k=k)
            id2label = self._model.config.id2label
        note = (
            "Experimental generic pretrained action prediction; validate on store-specific data."
            if self.is_experimental
            else "Custom fine-tuned action classifier prediction."
        )

        predictions: list[ActionPrediction] = []
        for score_t, idx_t in zip(top_scores, top_indices, strict=True):
            score = float(score_t)
            if score < self.confidence_threshold:
                continue
            raw_label = str(id2label.get(int(idx_t), str(int(idx_t))))
            predictions.append(
                ActionPrediction(
                    action_label=self._map_label(raw_label),
                    raw_label=raw_label,
                    confidence=round(score, 4),
                    is_experimental=self.is_experimental,
                    model_version=self.version,
                    note=note,
                )
            )
        return predictions
