from __future__ import annotations

from typing import Any, Protocol

from src.domain.entities import ActionRequest


class ActionExpertPort(Protocol):
    def sample_actions_with_prefix(self, prefix_payload: Any, request: ActionRequest) -> tuple[Any, dict[str, Any]]: ...
