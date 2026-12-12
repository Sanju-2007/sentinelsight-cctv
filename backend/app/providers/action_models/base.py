"""Pluggable temporal action recognition interfaces (Phase 5)."""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np


class ActionModelUnavailableError(RuntimeError):
    """Raised when action classification is requested without loaded weights."""


@dataclass(frozen=True)
class ActionPrediction:
    """Temporal clip classification result with explicit experimental flag."""

    action_label: str
    raw_label: str
    confidence: float
    is_experimental: bool
    model_version: str
    note: str


@dataclass(frozen=True)
class ActionModelHealth:
    """Honest runtime health and capability metadata for the action model."""

    name: str
    provider: str
    version: str
    license_name: str
    device: str
    status: Literal["ready", "not_loaded", "unavailable"]
    is_experimental: bool
    avg_latency_ms: float | None
    detail: str
    supported_actions: list[str]


class ActionRecognitionProvider(Protocol):
    """Protocol for VideoMAE / MMAction2 / SlowFast / TimeSformer action models."""

    name: str
    provider: str
    version: str
    license_name: str
    is_experimental: bool

    def load(self) -> ActionModelHealth: ...

    def is_ready(self) -> bool: ...

    def health(self) -> ActionModelHealth: ...

    def predict_clip(
        self, frames_bgr: list[np.ndarray], top_k: int = 3
    ) -> list[ActionPrediction]: ...
