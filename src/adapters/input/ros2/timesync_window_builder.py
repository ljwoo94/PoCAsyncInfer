from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Callable

import numpy as np

from src.domain.entities import CanonicalObservation


@dataclass(frozen=True)
class ImageFrame:
    camera_key: str
    timestamp_ns: int
    image: np.ndarray
    valid: bool = True


@dataclass(frozen=True)
class StateFrame:
    timestamp_ns: int
    state: np.ndarray


class TimeSyncWindowBuilder:
    """Builds synchronized observation windows from multi-camera ROS ingress."""

    def __init__(
        self,
        *,
        robot_id: str,
        required_camera_keys: tuple[str, ...],
        max_skew_ns: int,
        on_window_ready: Callable[[CanonicalObservation], None],
    ) -> None:
        self._robot_id = robot_id
        self._required_camera_keys = required_camera_keys
        self._max_skew_ns = max_skew_ns
        self._on_window_ready = on_window_ready

        self._lock = Lock()
        self._latest_images: dict[str, ImageFrame] = {}
        self._latest_state: StateFrame | None = None

    def on_image(self, frame: ImageFrame) -> None:
        with self._lock:
            self._latest_images[frame.camera_key] = frame
            observation = self._try_build_window_locked()
        if observation is not None:
            self._on_window_ready(observation)

    def on_state(self, frame: StateFrame) -> None:
        with self._lock:
            self._latest_state = frame

    def _try_build_window_locked(self) -> CanonicalObservation | None:
        if self._latest_state is None:
            return None

        if any(k not in self._latest_images for k in self._required_camera_keys):
            return None

        selected = [self._latest_images[k] for k in self._required_camera_keys]
        timestamps = [f.timestamp_ns for f in selected]
        skew_ns = max(timestamps) - min(timestamps)
        if skew_ns > self._max_skew_ns:
            return None

        state = self._latest_state.state
        if not isinstance(state, np.ndarray):
            state = np.asarray(state, dtype=np.float32)

        images = {f.camera_key: f.image for f in selected}
        masks = {f.camera_key: np.asarray(f.valid, dtype=np.bool_) for f in selected}
        return CanonicalObservation(
            robot_id=self._robot_id,
            timestamp_ns=max(timestamps),
            images=images,
            image_masks=masks,
            state=state.astype(np.float32),
        )
