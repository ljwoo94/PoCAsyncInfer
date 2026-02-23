from __future__ import annotations

import time
from typing import Any

from src.domain.entities import CanonicalObservation, PrefixFeatures


class OnObservationWindowUseCase:
    """Functional core orchestration for low-frequency VLM stage."""

    def __init__(
        self,
        *,
        observation_adapter: Any,
        vlm_encoder: Any,
        feature_store: Any,
    ) -> None:
        self._observation_adapter = observation_adapter
        self._vlm_encoder = vlm_encoder
        self._feature_store = feature_store

    def execute(self, observation: CanonicalObservation) -> PrefixFeatures:
        openpi_obs = self._observation_adapter.to_openpi_dict(observation)
        encoded = self._vlm_encoder.encode_prefix(openpi_obs)
        version = self._feature_store.next_version(observation.robot_id)
        item = PrefixFeatures(
            robot_id=observation.robot_id,
            version=version,
            created_at_ns=time.time_ns(),
            payload=encoded,
        )
        self._feature_store.put(item)
        return item
