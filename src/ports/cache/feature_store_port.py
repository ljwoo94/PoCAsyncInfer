from __future__ import annotations

from typing import Protocol

from src.domain.entities import PrefixFeatures


class FeatureStorePort(Protocol):
    def next_version(self, robot_id: str) -> int: ...

    def put(self, item: PrefixFeatures) -> None: ...

    def get_latest(self, robot_id: str) -> PrefixFeatures | None: ...
