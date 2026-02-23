from __future__ import annotations

from typing import Protocol

from src.domain.entities import CanonicalObservation


class ROS2ObservationPort(Protocol):
    def push_observation(self, observation: CanonicalObservation) -> None: ...
