from __future__ import annotations

import time
from typing import Any

from src.domain.entities import ActionChunk, ActionRequest
from src.domain.errors import FeatureUnavailableError, StaleFeatureError


class RequestActionChunkUseCase:
    """Functional core orchestration for high-frequency action stage."""

    def __init__(
        self,
        *,
        feature_store: Any,
        action_expert: Any,
        action_publishers: list[Any] | None = None,
    ) -> None:
        self._feature_store = feature_store
        self._action_expert = action_expert
        self._action_publishers = action_publishers or []

    def execute(self, request: ActionRequest) -> ActionChunk:
        latest = self._feature_store.get_latest(request.robot_id)
        if latest is None:
            raise FeatureUnavailableError(f"No prefix features found for robot_id={request.robot_id}")

        now_ns = time.time_ns()
        feature_age_ms = (now_ns - latest.created_at_ns) / 1_000_000.0
        if feature_age_ms > request.max_feature_age_ms:
            raise StaleFeatureError(
                f"Feature age {feature_age_ms:.2f} ms exceeds limit {request.max_feature_age_ms} ms"
            )

        action, metadata = self._action_expert.sample_actions_with_prefix(latest.payload, request)

        chunk = ActionChunk(
            robot_id=request.robot_id,
            action=action,
            feature_version=latest.version,
            feature_age_ms=feature_age_ms,
            metadata=metadata,
        )
        for publisher in self._action_publishers:
            publisher.publish(chunk)
        return chunk
