from __future__ import annotations

from dataclasses import dataclass, field
from time import time_ns
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CanonicalObservation:
    """Time-synced observation snapshot from ingress adapters."""

    robot_id: str
    timestamp_ns: int
    images: dict[str, np.ndarray]
    state: np.ndarray
    image_masks: dict[str, np.ndarray | bool] = field(default_factory=dict)
    tokenized_prompt: np.ndarray | None = None
    tokenized_prompt_mask: np.ndarray | None = None
    token_ar_mask: np.ndarray | None = None
    token_loss_mask: np.ndarray | None = None
    episode_id: str | None = None
    task_id: str | None = None


@dataclass(frozen=True)
class PrefixFeatures:
    """Versioned immutable feature snapshot produced by VLM stage."""

    robot_id: str
    version: int
    created_at_ns: int
    payload: Any


@dataclass(frozen=True)
class ActionRequest:
    robot_id: str
    state: np.ndarray
    num_steps: int = 10
    max_feature_age_ms: int = 250
    timeout_ms: int = 150


@dataclass(frozen=True)
class ActionChunk:
    robot_id: str
    action: np.ndarray
    feature_version: int
    feature_age_ms: float
    generated_at_ns: int = field(default_factory=time_ns)
    metadata: dict[str, Any] = field(default_factory=dict)
