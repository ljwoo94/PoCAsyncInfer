from __future__ import annotations

from typing import Protocol

from src.domain.entities import ActionChunk, ActionRequest


class FastAPIActionRequestPort(Protocol):
    def infer(self, request: ActionRequest) -> ActionChunk: ...
