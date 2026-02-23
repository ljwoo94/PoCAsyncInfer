from __future__ import annotations

from src.domain.entities import ActionChunk


class ActionResponseMapper:
    def to_response(self, chunk: ActionChunk) -> dict:
        return {
            "robot_id": chunk.robot_id,
            "action": chunk.action.tolist(),
            "feature_version": chunk.feature_version,
            "feature_age_ms": chunk.feature_age_ms,
            "generated_at_ns": chunk.generated_at_ns,
            "metadata": chunk.metadata,
        }
