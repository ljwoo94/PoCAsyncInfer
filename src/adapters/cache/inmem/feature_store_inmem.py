from __future__ import annotations

from threading import Lock

from src.domain.entities import PrefixFeatures


class InMemoryFeatureStore:
    """Thread-safe latest-only feature store with monotonic version per robot."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._latest: dict[str, PrefixFeatures] = {}
        self._versions: dict[str, int] = {}

    def next_version(self, robot_id: str) -> int:
        with self._lock:
            next_value = self._versions.get(robot_id, 0) + 1
            self._versions[robot_id] = next_value
            return next_value

    def put(self, item: PrefixFeatures) -> None:
        with self._lock:
            self._latest[item.robot_id] = item

    def get_latest(self, robot_id: str) -> PrefixFeatures | None:
        with self._lock:
            return self._latest.get(robot_id)
