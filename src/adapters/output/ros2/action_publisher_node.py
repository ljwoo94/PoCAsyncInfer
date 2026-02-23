from __future__ import annotations

import json
import logging
from typing import Any

from src.domain.entities import ActionChunk

logger = logging.getLogger(__name__)


class NoopActionPublisher:
    def publish(self, chunk: ActionChunk) -> None:
        return


class LoggingActionPublisher:
    def publish(self, chunk: ActionChunk) -> None:
        logger.info(
            "Published action chunk robot_id=%s version=%s age_ms=%.2f",
            chunk.robot_id,
            chunk.feature_version,
            chunk.feature_age_ms,
        )


try:
    import rclpy
    from std_msgs.msg import String

    class ROS2ActionPublisher:
        """Simple ROS2 publisher adapter using std_msgs/String JSON payload for PoC."""

        def __init__(self, node: Any, topic: str) -> None:
            self._publisher = node.create_publisher(String, topic, 10)

        def publish(self, chunk: ActionChunk) -> None:
            message = String()
            message.data = json.dumps(
                {
                    "robot_id": chunk.robot_id,
                    "action": chunk.action.tolist(),
                    "feature_version": chunk.feature_version,
                    "feature_age_ms": chunk.feature_age_ms,
                    "generated_at_ns": chunk.generated_at_ns,
                    "metadata": chunk.metadata,
                }
            )
            self._publisher.publish(message)

except Exception:  # pragma: no cover - optional dependency

    class ROS2ActionPublisher:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any) -> None:
            raise RuntimeError("ROS2 runtime (rclpy/std_msgs) not available")
