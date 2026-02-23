from __future__ import annotations

from typing import Protocol

from src.domain.entities import ActionChunk


class ROS2ActionPublishPort(Protocol):
    def publish(self, chunk: ActionChunk) -> None: ...
