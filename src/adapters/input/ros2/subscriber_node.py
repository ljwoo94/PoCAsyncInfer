from __future__ import annotations

import logging
import queue
from typing import Any

import numpy as np

from src.adapters.input.ros2.timesync_window_builder import ImageFrame, StateFrame, TimeSyncWindowBuilder
from src.domain.entities import CanonicalObservation

logger = logging.getLogger(__name__)


class ObservationIngressController:
    """Imperative shell for image/state ingress independent of ROS runtime."""

    def __init__(self, builder: TimeSyncWindowBuilder, output_queue: Any) -> None:
        self._builder = builder
        self._output_queue = output_queue

    def on_image(self, camera_key: str, image: np.ndarray, timestamp_ns: int, valid: bool = True) -> None:
        frame = ImageFrame(camera_key=camera_key, timestamp_ns=timestamp_ns, image=image, valid=valid)
        self._builder.on_image(frame)

    def on_state(self, state: np.ndarray, timestamp_ns: int) -> None:
        frame = StateFrame(timestamp_ns=timestamp_ns, state=np.asarray(state, dtype=np.float32))
        self._builder.on_state(frame)

    def push_window(self, observation: CanonicalObservation) -> None:
        if hasattr(self._output_queue, "put_latest"):
            self._output_queue.put_latest(observation)
            return
        try:
            self._output_queue.put_nowait(observation)
        except queue.Full:
            try:
                self._output_queue.get_nowait()
            except queue.Empty:
                pass
            self._output_queue.put_nowait(observation)


try:
    import rclpy
    from rclpy.node import Node

    class ROS2ObservationSubscriberNode(Node):
        """ROS2 subscriber wrapper. Wire concrete msg types in deployment code."""

        def __init__(self, node_name: str, controller: ObservationIngressController) -> None:
            super().__init__(node_name)
            self._controller = controller

        def handle_image_message(
            self,
            *,
            camera_key: str,
            image: np.ndarray,
            timestamp_ns: int,
            valid: bool = True,
        ) -> None:
            self._controller.on_image(camera_key, image, timestamp_ns, valid)

        def handle_state_message(self, *, state: np.ndarray, timestamp_ns: int) -> None:
            self._controller.on_state(state, timestamp_ns)

except Exception:  # pragma: no cover - optional dependency

    class ROS2ObservationSubscriberNode:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("rclpy is not available. Install ROS2 Python runtime to use this adapter.")
